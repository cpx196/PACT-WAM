"""Faster-WAM (joint / joint_stall / one_pass_stall) + Compiled ARPredictor16 (strict FP32) v6.1 PACT evaluator."""
import ctypes, glob, hashlib, json, math, os, random, re, sys, time
from pathlib import Path

os.environ["MAGICK_HOME"] = "/data/pxchen/envs/jepa-wam"
for p in sorted(glob.glob("/data/pxchen/envs/jepa-wam/lib/libMagickWand*.so*")):
    try:
        ctypes.CDLL(p)
        break
    except OSError:
        pass
import wand.api  # noqa: F401

import argparse
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

_orig_torch_load = torch.load
def _compat_torch_load(*a, **kw):
    kw.setdefault("weights_only", False)
    return _orig_torch_load(*a, **kw)
torch.load = _compat_torch_load

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

FW_REPO = Path("/data/pxchen/gate0_repos/FasterWAM")
PACT_ROOT = Path("/data/pxchen/PACT-WAM")
EVAL16_DIR = PACT_ROOT / "evaluate_results/eval16_v61_20261204"
SANDBOX = Path("/data/pxchen/fasterwam_sandbox")
ALIGN = PACT_ROOT / "evaluate_results/replan_sweep_20261209"
CKPT = str(SANDBOX / "checkpoints/libero/step_021700.pt")
STATS = str(SANDBOX / "checkpoints/libero/dataset_stats.json")

sys.path.insert(0, str(FW_REPO / "src"))
sys.path.insert(0, str(FW_REPO))
sys.path.insert(0, str(FW_REPO / "experiments/libero"))
sys.path.insert(0, str(EVAL16_DIR))

from fasterwam.utils.pytorch_utils import set_global_seed
from fasterwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fasterwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fasterwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from experiments.libero import eval_libero_single as native
from experiments.libero.libero_utils import get_libero_dummy_action, get_libero_env, quat2axisangle
from libero.libero import benchmark
from fastwam_ar16_eval import ARRanker16

SEED = 7
WAIT = 30
STOP = 700
EXEC_STEPS = 16


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_global_seed(seed, get_worker_init_fn=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def mem_stats():
    mib = 2 ** 20
    return dict(
        alloc_mib=round(torch.cuda.memory_allocated() / mib, 1),
        peak_alloc_mib=round(torch.cuda.max_memory_allocated() / mib, 1),
        peak_res_mib=round(torch.cuda.max_memory_reserved() / mib, 1),
    )


def state8_from_obs(obs):
    return np.concatenate((
        obs["robot0_eef_pos"],
        quat2axisangle(obs["robot0_eef_quat"].copy()),
        obs["robot0_gripper_qpos"],
    )).astype(np.float32)


def quat_angle_deg(q1, q2):
    d = float(np.clip(abs(np.dot(q1, q2)), 0.0, 1.0))
    return float(2.0 * math.acos(d) * 180.0 / math.pi)


def denorm_to_env_action(norm_a: torch.Tensor, processor: FastWAMProcessor) -> np.ndarray:
    action = native._denormalize_action(norm_a, processor)
    if action.ndim == 2:
        action = action[None]
    action = action.copy()
    action[..., -1] = action[..., -1] * 2 - 1
    action = native.invert_gripper_action(action)
    action[..., -1] = np.sign(action[..., -1])
    return action


def build_model():
    with initialize_config_dir(version_base="1.3", config_dir=str(FW_REPO / "configs")):
        cfg = compose(
            config_name="sim_libero_plus",
            overrides=[
                "task=libero_fasterwam_2cam224_1e-4",
                f"ckpt={CKPT}",
                f"EVALUATION.dataset_stats_path={STATS}",
                "model.load_text_encoder=true",
                "model.skip_dit_load_from_pretrain=true",
                "model.action_dit_pretrained_path=null",
                "model.redirect_common_files=false",
            ],
        )
    model = instantiate(cfg.model, model_dtype=torch.bfloat16, device="cpu")
    model.load_checkpoint(CKPT)
    model = model.to(dtype=torch.bfloat16).eval()
    stats = load_dataset_stats_from_json(STATS)
    processor: FastWAMProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(stats)
    print("MODEL_READY", json.dumps(mem_stats()), flush=True)
    return cfg, model, processor


def preencode_prompts(model, suite, cases):
    descs = sorted({
        re.sub(r"\s+(?:light|table|tb)\s+\d+\s*$", "", suite.get_task(int(c["task"])).language.strip(), flags=re.I)
        for c in cases
    })
    print(f"PREENCODE_PROMPTS n={len(descs)}", flush=True)
    cache = {}
    if hasattr(model, "text_encoder") and model.text_encoder is not None:
        model.text_encoder.to("cuda")
    model.device = "cuda"
    with torch.no_grad():
        for d in descs:
            ctx, mask = model.encode_prompt(DEFAULT_PROMPT.format(task=d))
            cache[d] = (ctx.detach().cpu(), mask.detach().cpu())
    if hasattr(model, "text_encoder") and model.text_encoder is not None:
        model.text_encoder.to("cpu")
        model.text_encoder = None
    torch.cuda.empty_cache()
    for name, mod in model.named_children():
        if name != "text_encoder":
            mod.to("cuda")
    torch.cuda.empty_cache()
    print("PREENCODE_DONE", json.dumps(mem_stats()), flush=True)
    return cache


def build_ar16(ckpt_path=None, device="cuda"):
    ac_ranker = ARRanker16(
        checkpoint_path=ckpt_path,
        device=device,
        dtype=torch.float32,
        compile_predictor=False,
    )
    ac_ranker.encoder.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    pred_fn = torch.compile(ac_ranker.predictor, mode="default", dynamic=True)
    zw = torch.zeros(1, 576, 1024, device=device, dtype=torch.float32)
    aw = torch.zeros(1, 8, 7, device=device, dtype=torch.float32)
    sw = torch.zeros(1, 8, device=device, dtype=torch.float32)
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        p1 = pred_fn(zw, aw, sw, 0)
        _ = pred_fn(p1, aw, sw, 1)
    aw2 = torch.zeros(6, 8, 7, device=device, dtype=torch.float32)
    zw2 = torch.zeros(6, 576, 1024, device=device, dtype=torch.float32)
    sw2 = torch.zeros(6, 8, device=device, dtype=torch.float32)
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        p1 = pred_fn(zw2, aw2, sw2, 0)
        _ = pred_fn(p1, aw2, sw2, 1)
    torch.cuda.synchronize()
    print("AR16_READY", json.dumps(mem_stats()), flush=True)
    return ac_ranker, pred_fn


@torch.no_grad()
def predict_ar16(pred_fn, stats, curr_rep, state8, actions_np, device):
    am, ast = stats["action"]
    sm, sst = stats["state"]
    a_t = (torch.as_tensor(actions_np, device=device, dtype=torch.float32) - am) / ast
    s_t = (torch.as_tensor(state8, device=device, dtype=torch.float32)[None].expand(len(actions_np), -1) - sm) / sst
    z0 = curr_rep.expand(len(actions_np), -1, -1).float()
    with torch.autocast("cuda", enabled=False):
        p1 = pred_fn(z0, a_t[:, :8], s_t, 0)
        p2 = pred_fn(p1, a_t[:, 8:16], s_t, 1)
    return torch.stack([p1, p2], dim=1).float()


@torch.no_grad()
def compute_cf_mask_top20(pred_fn, stats, curr_rep, state8, act0_env, device):
    probes = []
    for ax in range(3):
        for sgn in (+1.0, -1.0):
            p = act0_env.copy()
            p[:, ax] = np.clip(p[:, ax] + sgn * 0.35, -1.0, 1.0)
            probes.append(p)
    preds = predict_ar16(pred_fn, stats, curr_rep, state8, np.stack(probes, axis=0), device)
    var_tok = preds.var(dim=0, unbiased=False).mean(dim=-1)
    q80 = torch.quantile(var_tok, 0.80, dim=-1, keepdim=True)
    w_top = torch.where(var_tok >= q80, var_tok, torch.zeros_like(var_tok))
    return (w_top / w_top.mean(dim=-1, keepdim=True).clamp_min(1e-8)).detach()


def pact_postopt_16(ac_ranker, pred_fn, curr_rep, state8, norm_a0_16, c0_16, pz, dwam, cos_t16, norm_scale, norm_offset, processor, is_stalled, args, device):
    w_top20 = compute_cf_mask_top20(pred_fn, ac_ranker.stats, curr_rep, state8, c0_16, device)
    am, ast = ac_ranker.stats["action"]
    sm, sst = ac_ranker.stats["state"]
    sn_t = (torch.as_tensor(state8, device=device, dtype=torch.float32)[None] - sm) / sst
    z0_const = curr_rep.to(device=device, dtype=torch.float32).detach()
    pz_const = pz.detach()
    dwam_const = dwam.detach()
    g_t = torch.as_tensor(c0_16[None, :, 6:7], device=device, dtype=torch.float32)

    def energy_m5(clean_na):
        denorm = (clean_na[:, :16] - norm_offset) / norm_scale
        exec_a = torch.cat((denorm[..., :6], g_t), dim=-1)
        an = (exec_a - am) / ast
        with torch.autocast("cuda", enabled=False):
            p1 = pred_fn(z0_const, an[:, :8], sn_t, 0)
            p2 = pred_fn(p1, an[:, 8:16], sn_t, 1)
            p = torch.stack([p1, p2], dim=1)[0].float()
            dp = p - pz_const
            err = (dp - dwam_const).square().mean(dim=-1) * w_top20
            return err.mean()

    base_na = norm_a0_16.to(device=device, dtype=torch.float32).clone()
    cur_na = base_na.clone()
    with torch.no_grad():
        base_loss = float(energy_m5(base_na).item())
        cur_loss = base_loss
    cur_lr = args.post_lr
    post_radius = args.radius_stall if is_stalled else args.radius_mov
    steps_acc = 0

    for _ in range(args.post_k):
        x = cur_na.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            lv = energy_m5(x)
            g = torch.autograd.grad(lv, x, only_inputs=True)[0]
        g_sub = g[:, :16, :6]
        g_rms = g_sub.square().mean().sqrt().clamp_min(1e-8)
        accepted = False
        for _bt in range(3):
            cand = cur_na.clone()
            cand[:, :16, :6] = cur_na[:, :16, :6] - cur_lr * (g_sub / g_rms)
            delta = cand[:, :16, :6] - base_na[:, :16, :6]
            d_rms = delta.square().mean().sqrt()
            if float(d_rms) > post_radius:
                cand[:, :16, :6] = base_na[:, :16, :6] + delta * (post_radius / d_rms)
            cand[:, :16, :6] = cand[:, :16, :6].clamp(-1.0, 1.0)
            with torch.no_grad():
                cl = float(energy_m5(cand).item())
            if cl < cur_loss:
                cur_na = cand
                cur_loss = cl
                steps_acc += 1
                accepted = True
                break
            else:
                cur_lr *= 0.5
        if not accepted:
            break

    with torch.no_grad():
        denorm_opt = (cur_na[:, :16] - norm_offset) / norm_scale
        opt_env = c0_16.copy()
        opt_env[:, :6] = denorm_opt[0, :, :6].cpu().numpy().astype(np.float32)
        p_opt = predict_ar16(pred_fn, ac_ranker.stats, curr_rep, state8, opt_env[None], device)[0]
        dp_opt = p_opt - pz_const
        opt_loss = float((((dp_opt - dwam_const) ** 2).mean(dim=-1) * w_top20).mean().item())
        opt_cos_t16 = float(F.cosine_similarity(dp_opt[1].flatten(0), dwam_const[1].flatten(0), dim=0).item())

    rel_drop = (base_loss - opt_loss) / max(base_loss, 1e-12)
    cos_delta = opt_cos_t16 - cos_t16
    if rel_drop >= args.margin_drop and cos_delta > args.dcos_min:
        return opt_env, True, rel_drop, cos_delta, steps_acc
    return c0_16, False, rel_drop, cos_delta, steps_acc


def run_episode(cfg, model, processor, ac_ranker, pred_fn, prompt_cache, suite, case, args, online_buf_e, online_buf_c, base_row=None):
    tid = int(case["task"])
    task = suite.get_task(tid)
    desc = re.sub(r"\s+(?:light|table|tb)\s+\d+\s*$", "", task.language.strip(), flags=re.I)
    assert task.name.startswith(case["base_task"]), (tid, task.name, case["base_task"])

    device = torch.device("cuda")
    norm_obj = processor.normalizer.normalizers["action"]["default"]
    norm_scale = norm_obj.scale.to(device=device, dtype=torch.float32)
    norm_offset = norm_obj.offset.to(device=device, dtype=torch.float32)
    if norm_scale.ndim == 1:
        norm_scale = norm_scale[None, None, :]
        norm_offset = norm_offset[None, None, :]
    elif norm_scale.ndim == 2:
        norm_scale = norm_scale[None, :16, :]
        norm_offset = norm_offset[None, :16, :]

    seed_all(SEED)
    t_ep = time.perf_counter()
    env, _ = get_libero_env(task, 256, SEED)
    ctx_cpu, mask_cpu = prompt_cache[desc]
    ctx_gpu = ctx_cpu.to(device, dtype=torch.bfloat16)
    mask_gpu = mask_cpu.to(device, dtype=torch.bool)

    try:
        env.seed(SEED)
        env.reset()
        obs = env.set_init_state(suite.get_task_init_states(tid)[0])
        for _ in range(WAIT):
            obs, _, _, _ = env.step(get_libero_dummy_action())

        steps = replans = trig_n = stall_trig_n = mov_trig_n = acc_n = rb_n = 0
        b_streak = 0
        eef_hist, quat_hist, grip_hist = [], [], []
        e_vals, c_vals, trig_trace = [], [], []
        done = False
        action_digest = hashlib.sha256()

        while steps < STOP and not done:
            eef_now = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            quat_now = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
            grip_now = float(np.mean(np.abs(obs["robot0_gripper_qpos"])))
            eef_hist.append(eef_now.copy())
            quat_hist.append(quat_now.copy())
            grip_hist.append(grip_now)
            srp = args.stall_rp
            if len(eef_hist) >= srp + 1:
                tr_mm = float(np.linalg.norm(eef_now - eef_hist[-(srp + 1)]) * 1000.0)
                rot_deg = quat_angle_deg(quat_now, quat_hist[-(srp + 1)])
                grip_chg = abs(grip_now - grip_hist[-(srp + 1)]) >= 0.015
            else:
                tr_mm, rot_deg, grip_chg = 999.0, 999.0, True
            is_stalled = (not grip_chg) and (tr_mm < 10.0) and (rot_deg < 5.0)

            input_image, proprio, imgs = native._obs_to_model_input(
                obs, cfg=cfg, processor=processor, width=448, height=224, device="cuda", dtype=model.torch_dtype
            )
            kw = dict(
                prompt=None, context=ctx_gpu, context_mask=mask_gpu,
                input_image=input_image, action_horizon=32, num_video_frames=9,
                proprio=proprio, num_inference_steps=10, seed=SEED, rand_device="cpu", tiled=False,
            )

            with torch.no_grad():
                if args.mode in ("joint", "joint_stall"):
                    pred = model.infer_joint(**kw)
                    pfs = pred["video"][:5]  # t=0, 4, 8, 12, 16
                else:
                    pred = model.infer_action_one_pass_future_cache(**kw)
                    pfs = None

            norm_a0 = pred["action"].detach().cpu().float()
            if norm_a0.ndim == 2:
                norm_a0 = norm_a0[None]
            c0_16 = denorm_to_env_action(norm_a0, processor)[0][:16].astype(np.float32)
            exec_a = c0_16

            need_pact = (args.mode == "joint") or (args.mode in ("joint_stall", "one_pass_stall") and is_stalled)
            if need_pact:
                if pfs is None:
                    with torch.no_grad():
                        pred_v = model.infer_joint(**kw)
                        pfs = pred_v["video"][:5]

                curr_img = Image.fromarray(native._center_crop_resize(imgs["image"], width=224, height=224))
                pfs_left = [f.crop((0, 0, 224, 224)) if hasattr(f, "crop") else Image.fromarray(np.asarray(f)).crop((0, 0, 224, 224)) for f in pfs]
                state8 = state8_from_obs(obs)

                if replans == 0:
                    mad0 = float(np.abs(np.asarray(curr_img, dtype=np.float32) - np.asarray(pfs_left[0], dtype=np.float32)).mean())
                    print(f"  ALIGN16_CHECK tid={tid} curr={curr_img.size} pfs0={pfs_left[0].size} mad(curr,pfs0)={mad0:.2f}", flush=True)

                with torch.no_grad(), torch.autocast("cuda", enabled=False):
                    curr_rep = ac_ranker.encoder(ac_ranker.pixels(curr_img)[None].to(device, torch.bfloat16)).float()
                    pairs = [[pfs_left[0], pfs_left[2]], [pfs_left[2], pfs_left[4]], [pfs_left[0], pfs_left[0]]]
                    pb = torch.stack([torch.stack([ac_ranker.pixels(f) for f in pr]) for pr in pairs]).to(device, torch.bfloat16)
                    preps = ac_ranker.encoder.encode_pair(pb).reshape(3, 576, 1024).float()
                z_wam, z_wam0 = preps[:2], preps[2]
                dwam = z_wam - z_wam0.unsqueeze(0)

                a_zero = np.zeros((1, 16, 7), dtype=np.float32)
                a_zero[0, :, 6] = c0_16[:, 6]
                p_base = predict_ar16(pred_fn, ac_ranker.stats, curr_rep, state8, np.concatenate([c0_16[None], a_zero], axis=0), device)
                p0, pz = p_base[0], p_base[1]
                dp0 = p0 - pz

                m_wam = dwam.flatten(1).norm(dim=-1)
                e_rel = float(((dp0 - dwam).flatten(1).norm(dim=-1) / m_wam.clamp_min(1e-6)).mean().item())
                cos_t16 = float(F.cosine_similarity(dp0[1].flatten(0), dwam[1].flatten(0), dim=0).item())
                e_vals.append(e_rel); c_vals.append(cos_t16)

                thr_e = thr_c = None
                if args.mode in ("joint_stall", "one_pass_stall"):
                    triggered = (e_rel > 0.90) or (cos_t16 < 0.35)
                else:
                    if len(online_buf_e) >= args.online_min:
                        q_hi = args.stall_q_hi if is_stalled else args.mov_q_hi
                        q_lo = args.stall_q_lo if is_stalled else args.mov_q_lo
                        thr_e = float(np.quantile(online_buf_e[-args.online_win:], q_hi))
                        thr_c = float(np.quantile(online_buf_c[-args.online_win:], q_lo))
                        gate_b_raw = (e_rel > thr_e) and (cos_t16 < thr_c)
                        thr_em = float(np.quantile(online_buf_e[-args.online_win:], args.mov_q_hi))
                        thr_cm = float(np.quantile(online_buf_c[-args.online_win:], args.mov_q_lo))
                        mov_hit = (e_rel > thr_em) and (cos_t16 < thr_cm)
                    else:
                        gate_b_raw = mov_hit = False
                    if 20.0 <= tr_mm < 900.0 and e_rel < 1.0 and cos_t16 > 0.0:
                        online_buf_e.append(round(e_rel, 5))
                        online_buf_c.append(round(cos_t16, 5))
                        if len(online_buf_e) > args.online_win * 2:
                            del online_buf_e[:-args.online_win]
                            del online_buf_c[:-args.online_win]
                    b_streak = (b_streak + 1) if mov_hit else 0
                    triggered = gate_b_raw if is_stalled else (b_streak >= 2)

                if triggered:
                    trig_n += 1
                    if is_stalled:
                        stall_trig_n += 1
                    else:
                        mov_trig_n += 1
                    exec_a, ok_acc, rel_drop, cos_delta, k_acc = pact_postopt_16(
                        ac_ranker, pred_fn, curr_rep, state8, norm_a0[:, :16], c0_16, pz, dwam, cos_t16,
                        norm_scale, norm_offset, processor, is_stalled, args, device
                    )
                    if ok_acc:
                        acc_n += 1
                    else:
                        rb_n += 1
                    trig_trace.append(dict(
                        rp=replans, st=int(is_stalled), tr_mm=round(tr_mm, 1), rot=round(rot_deg, 1),
                        e=round(e_rel, 4), c=round(cos_t16, 4),
                        te=(None if thr_e is None else round(thr_e, 4)),
                        tc=(None if thr_c is None else round(thr_c, 4)),
                        drop=round(rel_drop, 4), dcos=round(cos_delta, 4), acc=int(ok_acc), k=k_acc,
                    ))

            exec_slice = exec_a[:args.exec_steps]
            action_digest.update(exec_slice.tobytes())
            for a_step in exec_slice[:STOP - steps]:
                obs, _, d, _ = env.step(a_step.tolist())
                steps += 1
                if d:
                    done = True
                    break
            replans += 1
    finally:
        env.close()

    sha = action_digest.hexdigest()
    sha_eq = (sha == base_row.get("action_sha256")) if (base_row is not None and trig_n == 0) else None
    return dict(
        task=tid, base_task=case["base_task"], language=desc, seed=SEED, mode=args.mode,
        replan_steps=args.exec_steps, success=bool(done), steps=steps, replans=replans,
        trigger_count=trig_n, stall_trig_count=stall_trig_n, mov_trig_count=mov_trig_n,
        accepted_count=acc_n, rollback_count=rb_n,
        mean_e_rel=round(float(np.mean(e_vals)), 4) if e_vals else None,
        mean_cos_t16=round(float(np.mean(c_vals)), 4) if c_vals else None,
        wall_s=round(time.perf_counter() - t_ep, 2),
        action_sha256=sha, trig0_sha_eq=sha_eq, trig_trace=trig_trace,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["smoke", "light45", "bg45"])
    ap.add_argument("--mode", choices=["joint", "joint_stall", "one_pass_stall"], default="joint")
    ap.add_argument("--base-dir", default=None)
    ap.add_argument("--ar16-ckpt", default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--exec-steps", type=int, default=16)
    ap.add_argument("--stall-rp", type=int, default=2)
    ap.add_argument("--online-min", type=int, default=25)
    ap.add_argument("--online-win", type=int, default=200)
    ap.add_argument("--stall-q-hi", type=float, default=0.85)
    ap.add_argument("--stall-q-lo", type=float, default=0.15)
    ap.add_argument("--mov-q-hi", type=float, default=0.90)
    ap.add_argument("--mov-q-lo", type=float, default=0.10)
    ap.add_argument("--post-k", type=int, default=8)
    ap.add_argument("--post-lr", type=float, default=0.08)
    ap.add_argument("--radius-stall", type=float, default=0.35)
    ap.add_argument("--radius-mov", type=float, default=0.18)
    ap.add_argument("--margin-drop", type=float, default=0.05)
    ap.add_argument("--dcos-min", type=float, default=0.0)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    if args.group == "smoke":
        cases = [{"task": 0, "base_task": suite.get_task(0).name}, {"task": 1, "base_task": suite.get_task(1).name}]
    elif args.group == "light45":
        cases = json.loads((ALIGN / "manifest_strat_light45.json").read_text())["cases"]
    else:
        cases = json.loads((ALIGN / "manifest_strat_bg45.json").read_text())["cases"]

    out_dir = SANDBOX / "results" / args.tag
    pt_dir = out_dir / "per_task"
    pt_dir.mkdir(parents=True, exist_ok=True)

    cfg, model, processor = build_model()
    prompt_cache = preencode_prompts(model, suite, cases)
    ac_ranker, pred_fn = build_ar16(args.ar16_ckpt, device="cuda")

    online_buf_e, online_buf_c = [], []
    rows = []
    for idx, case in enumerate(cases, 1):
        tid = int(case["task"])
        base_row = None
        if args.base_dir:
            bp = Path(args.base_dir) / "per_task" / f"task{tid}_seed{SEED}.json"
            if bp.exists():
                base_row = json.loads(bp.read_text())
        row = run_episode(cfg, model, processor, ac_ranker, pred_fn, prompt_cache, suite, case, args, online_buf_e, online_buf_c, base_row)
        (pt_dir / f"task_{tid:04d}.json").write_text(json.dumps(row, indent=2))
        rows.append(row)

        # Refresh base_map dynamically so live pairing works even while base finishes in parallel
        base_map = {}
        if args.base_dir:
            for p in Path(args.base_dir).glob("per_task/*.json"):
                d = json.loads(p.read_text())
                base_map[int(d["task"])] = d

        n_done = len(rows)
        pact_ok = sum(1 for r in rows if r["success"])
        paired = [r for r in rows if r["task"] in base_map]
        base_ok = sum(1 for r in paired if base_map[r["task"]]["success"])
        pact_ok_p = sum(1 for r in paired if r["success"])
        gains = sum(1 for r in paired if (not base_map[r["task"]]["success"]) and r["success"])
        losses = sum(1 for r in paired if base_map[r["task"]]["success"] and (not r["success"]))
        tot_rp = sum(r["replans"] for r in rows)
        tot_tr = sum(r["trigger_count"] for r in rows)
        tot_acc = sum(r["accepted_count"] for r in rows)
        tot_rb = sum(r["rollback_count"] for r in rows)
        parity_rows = [r for r in rows if r["trig0_sha_eq"] is not None]
        parity_ok = sum(1 for r in parity_rows if r["trig0_sha_eq"])
        b_ok_i = base_map.get(tid, {}).get("success")
        tag_gl = "GAIN" if (b_ok_i is False and row["success"]) else ("LOSS" if (b_ok_i is True and not row["success"]) else "SAME")
        print(
            f"[{idx:02d}/{len(cases)}] tid={tid} base={b_ok_i} pact={row['success']} ({tag_gl}) "
            f"st={row['steps']} rp={row['replans']} tr={row['trigger_count']}(s={row['stall_trig_count']},m={row['mov_trig_count']}) "
            f"acc={row['accepted_count']} rb={row['rollback_count']} e={row['mean_e_rel']} c={row['mean_cos_t16']} wall={row['wall_s']}s | "
            f"CUM {base_ok}->{pact_ok_p}/{len(paired)} (+{gains}/-{losses})",
            flush=True,
        )
        ms = mem_stats()
        summary = dict(
            tag=args.tag, group=args.group, mode=args.mode, replan_steps=args.exec_steps,
            completed=n_done, total=len(cases), paired=len(paired),
            base_successes=base_ok, pact_successes=pact_ok, pact_sr=round(pact_ok / n_done, 4),
            gain=gains, loss=losses, net=gains - losses,
            delta_pp=round(100.0 * (gains - losses) / max(1, len(paired)), 2),
            trigger_rate=round(tot_tr / max(1, tot_rp), 4),
            accepted_total=tot_acc, rollback_total=tot_rb,
            trig0_sha_parity=f"{parity_ok}/{len(parity_rows)}",
            avg_wall_s=round(float(np.mean([r["wall_s"] for r in rows])), 2),
            online_buf_n=len(online_buf_e),
            thr_e=(round(float(np.quantile(online_buf_e[-args.online_win:], args.stall_q_hi)), 4) if len(online_buf_e) >= args.online_min else None),
            thr_c=(round(float(np.quantile(online_buf_c[-args.online_win:], args.stall_q_lo)), 4) if len(online_buf_e) >= args.online_min else None),
            peak_allocated_mib=ms["peak_alloc_mib"], peak_reserved_mib=ms["peak_res_mib"],
        )
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
