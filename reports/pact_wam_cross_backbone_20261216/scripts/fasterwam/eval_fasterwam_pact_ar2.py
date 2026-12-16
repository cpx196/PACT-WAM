import os
os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
from wand.api import library as _wand_library  # noqa: F401

import sys, json, re, time, random, hashlib, argparse, functools, types
from pathlib import Path

FW_REPO = Path("/data/pxchen/gate0_repos/FasterWAM")
PACT_ROOT = Path("/data/pxchen/PACT-WAM")
sys.path.insert(0, str(FW_REPO / "src"))
sys.path.insert(0, str(FW_REPO))
sys.path.insert(0, str(FW_REPO / "experiments/libero"))
sys.path.insert(0, str(PACT_ROOT / "evaluate_results/clean_eager_v5_q90_20261202"))
sys.path.insert(0, str(PACT_ROOT))
sys.path.insert(0, str(PACT_ROOT / "artifacts/predictor2.1ac1009"))
sys.path.insert(0, "/data/pxchen/vjepa2")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from fasterwam.utils.pytorch_utils import set_global_seed
from fasterwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fasterwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fasterwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from experiments.libero import eval_libero_single as native
from experiments.libero.libero_utils import get_libero_dummy_action, get_libero_env, quat2axisangle
from libero.libero import benchmark

from fastwam_ar2_eval import ARRanker
from vectorized_ac_attention import enable_vectorized

SEED = 7
WAIT = 30
STOP = 700
CKPT = "/data/pxchen/fasterwam_sandbox/checkpoints/libero/step_021700.pt"
STATS = "/data/pxchen/fasterwam_sandbox/checkpoints/libero/dataset_stats.json"
ALIGN = Path("/data/pxchen/PACT-WAM/evaluate_results/replan_sweep_20261209")
FILES = {
    "smoke": ALIGN / "manifest_id10.json",
    "id10": ALIGN / "manifest_id10.json",
    "light45": ALIGN / "manifest_strat_light45.json",
    "bg45": ALIGN / "manifest_strat_bg45.json",
    "bg289": Path("/data/pxchen/PACT-WAM/evaluate_results/bg289_clean_eager_20261130/manifest_bg289.json"),
    "light274": Path("/data/pxchen/PACT-WAM/evaluate_results/light274_plana_v2_eager_20261130/manifest_light274.json"),
}
OUT_ROOT = Path("/data/pxchen/fasterwam_sandbox/results")

if os.environ.get("FW_ASSETS") == "id":
    benchmark.torch = type("InitLoader", (), {
        "load": staticmethod(functools.partial(torch.load, weights_only=False))
    })


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_global_seed(seed, get_worker_init_fn=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def mem_stats():
    return {
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 1048576.0, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 1048576.0, 1),
    }


def load_cases(group):
    raw = json.loads(FILES[group].read_text())
    cases = raw if isinstance(raw, list) else raw["cases"]
    return cases[:2] if group == "smoke" else cases


def state8_from_obs(obs):
    return np.concatenate((
        obs["robot0_eef_pos"],
        quat2axisangle(obs["robot0_eef_quat"].copy()),
        obs["robot0_gripper_qpos"],
    )).astype(np.float32)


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
    torch.cuda.empty_cache()
    for name, mod in model.named_children():
        if name != "text_encoder":
            mod.to("cuda")
    torch.cuda.empty_cache()
    print("PREENCODE_DONE", json.dumps(mem_stats()), flush=True)
    return cache


def build_ar2(ar2_ckpt=None, device="cuda"):
    ac_ranker = ARRanker(
        ar2_ckpt or str(PACT_ROOT / "artifacts/ar2_counterfactual_20261123/ar2_cf_best.pt"),
        device=device,
        dtype=torch.float32,
    )
    ac_ranker.encoder.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    pred_fn = torch.compile(ac_ranker.predictor, mode="default", dynamic=True)
    # Warmup compiled ARPredictor8
    zw = torch.zeros(1, 576, 1024, device=device, dtype=torch.float32)
    sw = torch.zeros(1, 8, device=device, dtype=torch.float32)
    aw = torch.zeros(1, 8, 7, device=device, dtype=torch.float32)
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        for b in (1, 2, 6):
            p1 = pred_fn(zw.expand(b, -1, -1), aw[:, :4].expand(b, -1, -1), sw.expand(b, -1), 0)
            _ = pred_fn(p1, aw[:, 4:8].expand(b, -1, -1), sw.expand(b, -1), 1)
    aw_g = aw.clone().requires_grad_(True)
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        p1 = pred_fn(zw, aw_g[:, :4], sw, 0)
        p2 = pred_fn(p1, aw_g[:, 4:8], sw, 1)
        _ = torch.autograd.grad(p1.square().mean() + p2.square().mean(), aw_g, only_inputs=True)[0]
    torch.cuda.synchronize()
    print("AR2_READY", json.dumps(mem_stats()), flush=True)
    return ac_ranker, pred_fn


@torch.no_grad()
def predict_ar2(pred_fn, stats, curr_rep, state8, actions_np, device):
    am, ast = stats["action"]
    sm, sst = stats["state"]
    a_t = (torch.as_tensor(actions_np, device=device, dtype=torch.float32) - am) / ast
    s_t = (torch.as_tensor(state8, device=device, dtype=torch.float32)[None].expand(len(actions_np), -1) - sm) / sst
    z0 = curr_rep.expand(len(actions_np), -1, -1).float()
    with torch.autocast("cuda", enabled=False):
        p1 = pred_fn(z0, a_t[:, :4], s_t, 0)
        p2 = pred_fn(p1, a_t[:, 4:8], s_t, 1)
    return torch.stack([p1, p2], dim=1).float()


@torch.no_grad()
def compute_cf_mask_top20(pred_fn, stats, curr_rep, state8, act0_env, device):
    probes = []
    for ax in range(3):
        for sgn in (+1.0, -1.0):
            p = act0_env.copy()
            p[:, ax] = np.clip(p[:, ax] + sgn * 0.35, -1.0, 1.0)
            probes.append(p)
    preds = predict_ar2(pred_fn, stats, curr_rep, state8, np.stack(probes, axis=0), device)
    var_tok = preds.var(dim=0, unbiased=False).mean(dim=-1)
    q80 = torch.quantile(var_tok, 0.80, dim=-1, keepdim=True)
    w_top = torch.where(var_tok >= q80, var_tok, torch.zeros_like(var_tok))
    return (w_top / w_top.mean(dim=-1, keepdim=True).clamp_min(1e-8)).detach()


def pact_postopt(ac_ranker, pred_fn, curr_rep, state8, norm_a0_8, c0_8, p0, pz, dwam, cos_t8, norm_scale, norm_offset, args, device, radius=None):
    w_top20 = compute_cf_mask_top20(pred_fn, ac_ranker.stats, curr_rep, state8, c0_8, device)
    am, ast = ac_ranker.stats["action"]
    sm, sst = ac_ranker.stats["state"]
    sn_t = (torch.as_tensor(state8, device=device, dtype=torch.float32)[None] - sm) / sst
    z0_const = curr_rep.to(device=device, dtype=torch.float32).detach()
    pz_const = pz.detach()
    dwam_const = dwam.detach()
    g_t = torch.as_tensor(c0_8[None, :, 6:7], device=device, dtype=torch.float32)

    def energy_m5(clean_na):
        denorm = (clean_na[:, :8] - norm_offset) / norm_scale
        exec_a = torch.cat((denorm[..., :6], g_t), dim=-1)
        an = (exec_a - am) / ast
        with torch.autocast("cuda", enabled=False):
            p1 = pred_fn(z0_const, an[:, :4], sn_t, 0)
            p2 = pred_fn(p1, an[:, 4:8], sn_t, 1)
            p = torch.stack([p1, p2], dim=1)[0].float()
            dp = p - pz_const
            err = (dp - dwam_const).square().mean(dim=-1) * w_top20
            return err.mean()

    base_na = norm_a0_8.to(device=device, dtype=torch.float32).clone()
    cur_na = base_na.clone()
    with torch.no_grad():
        base_loss = float(energy_m5(base_na).item())
        cur_loss = base_loss
    cur_lr = args.post_lr
    steps_acc = 0

    for _ in range(args.post_k):
        x = cur_na.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            lv = energy_m5(x)
            g = torch.autograd.grad(lv, x, only_inputs=True)[0]
        g_sub = g[:, :8, :6]
        g_rms = g_sub.square().mean().sqrt().clamp_min(1e-8)
        accepted = False
        for _bt in range(3):
            cand = cur_na.clone()
            cand[:, :8, :6] = cur_na[:, :8, :6] - cur_lr * (g_sub / g_rms)
            delta = cand[:, :8, :6] - base_na[:, :8, :6]
            d_rms = delta.square().mean().sqrt()
            eff_r = args.radius if radius is None else radius
            if float(d_rms) > eff_r:
                cand[:, :8, :6] = base_na[:, :8, :6] + delta * (eff_r / d_rms)
            cand[:, :8, :6] = cand[:, :8, :6].clamp(-1.0, 1.0)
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
        denorm_opt = (cur_na[:, :8] - norm_offset) / norm_scale
        opt_env = c0_8.copy()
        opt_env[:, :6] = denorm_opt[0, :, :6].cpu().numpy().astype(np.float32)
        p_opt = predict_ar2(pred_fn, ac_ranker.stats, curr_rep, state8, opt_env[None], device)[0]
        dp_opt = p_opt - pz_const
        opt_loss = float((((dp_opt - dwam_const) ** 2).mean(dim=-1) * w_top20).mean().item())
        opt_cos_t8 = float(F.cosine_similarity(dp_opt[1].flatten(0), dwam_const[1].flatten(0), dim=0).item())

    rel_drop = (base_loss - opt_loss) / max(base_loss, 1e-12)
    cos_delta = opt_cos_t8 - cos_t8
    if rel_drop >= args.margin_drop and cos_delta > args.dcos_min:
        return opt_env, True, rel_drop, cos_delta, steps_acc
    return c0_8, False, rel_drop, cos_delta, steps_acc


def run_episode(cfg, model, processor, ac_ranker, pred_fn, prompt_cache, suite, case, args, online_buf_e, online_buf_c, base_row=None):
    tid = int(case["task"])
    task = suite.get_task(tid)
    desc = re.sub(r"\s+(?:light|table|tb)\s+\d+\s*$", "", task.language.strip(), flags=re.I)
    assert task.name.startswith(case["base_task"]), (tid, task.name, case["base_task"])

    device = torch.device("cuda")
    # Extract exact min/max normalizer scale & offset from FasterWAM processor
    norm_obj = processor.normalizer.normalizers["action"]["default"]
    norm_scale = norm_obj.scale.to(device=device, dtype=torch.float32)
    norm_offset = norm_obj.offset.to(device=device, dtype=torch.float32)
    if norm_scale.ndim == 1:
        norm_scale = norm_scale[None, None, :]
        norm_offset = norm_offset[None, None, :]
    elif norm_scale.ndim == 2:
        norm_scale = norm_scale[None, :8, :]
        norm_offset = norm_offset[None, :8, :]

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
        ep_buf_added = 0
        eef_hist, quat_hist, grip_hist = [], [], []
        e_vals, c_vals, trig_trace = [], [], []
        done = False
        action_digest = hashlib.sha256()

        while steps < STOP and not done:
            eef_now = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            q_now = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
            q_now = q_now / max(float(np.linalg.norm(q_now)), 1e-12)
            grip_now = float(np.mean(np.abs(obs["robot0_gripper_qpos"])))
            eef_hist.append(eef_now.copy())
            quat_hist.append(q_now.copy())
            grip_hist.append(grip_now)
            tr3_mm = float(np.linalg.norm(eef_now - eef_hist[-4]) * 1000.0) if len(eef_hist) >= 4 else 999.0
            srp = args.stall_rp
            if len(eef_hist) >= (srp + 1):
                tr_stall_mm = float(np.linalg.norm(eef_now - eef_hist[-(srp + 1)]) * 1000.0)
                grip_chg = abs(grip_now - grip_hist[-(srp + 1)]) >= 0.015
                qdot = float(np.clip(abs(np.dot(q_now, quat_hist[-(srp + 1)])), 0.0, 1.0))
                rot_deg = float(2.0 * np.degrees(np.arccos(qdot)))
            else:
                tr_stall_mm = 999.0
                grip_chg = True
                rot_deg = 999.0
            is_stalled = (not grip_chg) and (tr_stall_mm < args.stall_eef_mm) and (rot_deg < args.stall_rot_deg)

            input_image, proprio, imgs = native._obs_to_model_input(
                obs, cfg=cfg, processor=processor, width=448, height=224, device="cuda", dtype=model.torch_dtype
            )
            kw = dict(
                prompt=None, context=ctx_gpu, context_mask=mask_gpu,
                input_image=input_image, action_horizon=32, num_video_frames=9,
                proprio=proprio, num_inference_steps=10, seed=SEED, rand_device="cpu", tiled=False,
            )

            with torch.no_grad():
                if args.mode in ("joint", "joint_stall", "joint_v61"):
                    pred = model.infer_joint(**kw)
                    pfs = pred["video"][:3]  # t, t+4, t+8
                else:
                    pred = model.infer_action_one_pass_future_cache(**kw)
                    pfs = None

            norm_a0 = pred["action"].detach().cpu().float()
            if norm_a0.ndim == 2:
                norm_a0 = norm_a0[None]
            c0_full = denorm_to_env_action(norm_a0, processor)[0][:args.exec_steps].astype(np.float32)
            c0_8 = c0_full[:8].copy()
            exec_a = c0_full.copy()

            need_pact = (args.mode in ("joint", "joint_v61", "one_pass_all")) or (args.mode in ("joint_stall", "one_pass_stall") and is_stalled)
            if need_pact:
                if pfs is None:
                    with torch.no_grad():
                        pred_v = model.infer_joint(**kw)
                        pfs = pred_v["video"][:3]

                # Current agentview upright (left 224x224 of imgs)
                curr_img = Image.fromarray(native._center_crop_resize(imgs["image"], width=224, height=224))
                pfs_left = [f.crop((0, 0, 224, 224)) if hasattr(f, "crop") else Image.fromarray(np.asarray(f)).crop((0, 0, 224, 224)) for f in pfs]
                state8 = state8_from_obs(obs)

                if replans == 0:
                    mad0 = float(np.abs(np.asarray(curr_img, dtype=np.float32) - np.asarray(pfs_left[0], dtype=np.float32)).mean())
                    print(f"  ALIGN_CHECK tid={tid} curr={curr_img.size} pfs0={pfs_left[0].size} mad(curr,pfs0)={mad0:.2f}", flush=True)
                with torch.no_grad(), torch.autocast("cuda", enabled=False):
                    curr_rep = ac_ranker.encoder(ac_ranker.pixels(curr_img)[None].to(device, torch.bfloat16)).float()
                    pairs = [[pfs_left[0], pfs_left[1]], [pfs_left[1], pfs_left[2]], [pfs_left[0], pfs_left[0]]]
                    pb = torch.stack([torch.stack([ac_ranker.pixels(f) for f in pr]) for pr in pairs]).to(device, torch.bfloat16)
                    preps = ac_ranker.encoder.encode_pair(pb).reshape(3, 576, 1024).float()
                z_wam, z_wam0 = preps[:2], preps[2]
                dwam = z_wam - z_wam0.unsqueeze(0)

                a_zero = np.zeros((1, 8, 7), dtype=np.float32)
                a_zero[0, :, 6] = c0_8[:, 6]
                p_base = predict_ar2(pred_fn, ac_ranker.stats, curr_rep, state8, np.concatenate([c0_8[None], a_zero], axis=0), device)
                p0, pz = p_base[0], p_base[1]
                dp0 = p0 - pz

                m_wam = dwam.flatten(1).norm(dim=-1)
                e_rel = float(((dp0 - dwam).flatten(1).norm(dim=-1) / m_wam.clamp_min(1e-6)).mean().item())
                cos_t8 = float(F.cosine_similarity(dp0[1].flatten(0), dwam[1].flatten(0), dim=0).item())
                e_vals.append(e_rel); c_vals.append(cos_t8)

                thr_e = thr_c = None
                if args.mode in ("joint_stall", "one_pass_stall"):
                    if args.stall_logic == "and":
                        triggered = (e_rel > args.stall_e) and (cos_t8 < args.stall_c)
                    else:
                        triggered = (e_rel > args.stall_e) or (cos_t8 < args.stall_c)
                    eff_radius = args.radius_stall
                elif args.mode == "joint_v61":
                    if len(online_buf_e) >= args.online_min:
                        q_hi = args.stall_q_hi if is_stalled else args.mov_q_hi
                        q_lo = args.stall_q_lo if is_stalled else args.mov_q_lo
                        thr_e = float(np.quantile(online_buf_e[-args.online_win:], q_hi))
                        thr_c = float(np.quantile(online_buf_c[-args.online_win:], q_lo))
                        gate_b_raw = (e_rel > thr_e) and (cos_t8 < thr_c)
                        thr_e_mov = float(np.quantile(online_buf_e[-args.online_win:], args.mov_q_hi))
                        thr_c_mov = float(np.quantile(online_buf_c[-args.online_win:], args.mov_q_lo))
                        mov_hit = (e_rel > thr_e_mov) and (cos_t8 < thr_c_mov)
                    else:
                        gate_b_raw = False
                        mov_hit = False
                    if 20.0 <= tr3_mm < 900.0 and e_rel < 1.0 and cos_t8 > 0.0 and ep_buf_added < args.buf_ep_cap:
                        online_buf_e.append(round(e_rel, 5))
                        online_buf_c.append(round(cos_t8, 5))
                        ep_buf_added += 1
                        if len(online_buf_e) > args.online_win * 2:
                            del online_buf_e[:-args.online_win]
                            del online_buf_c[:-args.online_win]
                    b_streak = (b_streak + 1) if mov_hit else 0
                    mov_speed_ok = (tr3_mm < args.mov_max_tr3_mm)
                    triggered = gate_b_raw if is_stalled else (bool(args.allow_mov) and (b_streak >= args.mov_streak) and mov_speed_ok)
                    use_big_r = is_stalled or (args.escalate_streak > 0 and b_streak >= args.escalate_streak)
                    eff_radius = args.radius_stall if use_big_r else args.radius_mov
                else:
                    if len(online_buf_e) >= args.online_min:
                        thr_e = float(np.quantile(online_buf_e[-args.online_win:], args.q_hi))
                        thr_c = float(np.quantile(online_buf_c[-args.online_win:], args.q_lo))
                        gate_b_raw = (e_rel > thr_e) and (cos_t8 < thr_c)
                    else:
                        gate_b_raw = False
                    b_streak = (b_streak + 1) if gate_b_raw else 0
                    triggered = gate_b_raw if is_stalled else (b_streak >= 2)
                    eff_radius = args.radius

                    if 20.0 <= tr3_mm < 900.0 and e_rel < 1.0 and cos_t8 > 0.0 and ep_buf_added < args.buf_ep_cap:
                        online_buf_e.append(round(e_rel, 5))
                        online_buf_c.append(round(cos_t8, 5))
                        ep_buf_added += 1
                        if len(online_buf_e) > args.online_win * 2:
                            del online_buf_e[:-args.online_win]
                            del online_buf_c[:-args.online_win]

                if triggered:
                    trig_n += 1
                    if is_stalled: stall_trig_n += 1
                    else: mov_trig_n += 1
                    opt_a, ok, rdrop, dcos, k_acc = pact_postopt(
                        ac_ranker, pred_fn, curr_rep, state8, norm_a0[:, :8], c0_8, p0, pz, dwam, cos_t8,
                        norm_scale, norm_offset, args, device, radius=eff_radius,
                    )
                    if ok:
                        exec_a = c0_full.copy()
                        exec_a[:8] = opt_a
                        acc_n += 1
                    else:
                        rb_n += 1
                    trig_trace.append(dict(
                        rp=replans + 1, st=int(is_stalled), stk=int(b_streak),
                        tr3=round(tr3_mm, 1), tr_st=round(tr_stall_mm, 1), rot=round(rot_deg, 1),
                        e=round(e_rel, 4), c=round(cos_t8, 4),
                        te=(None if thr_e is None else round(thr_e, 4)),
                        tc=(None if thr_c is None else round(thr_c, 4)),
                        drop=round(rdrop, 4), dcos=round(dcos, 4), acc=int(ok), k=k_acc, r=eff_radius,
                    ))

            action_digest.update(exec_a.tobytes())
            for act in exec_a[:STOP - steps]:
                obs, _, done, _ = env.step(act.tolist())
                steps += 1
                if done:
                    break
            replans += 1

        sha = action_digest.hexdigest()
        t0_sha = None
        if trig_n == 0 and base_row is not None:
            t0_sha = (sha == base_row["action_sha256"])

        return {
            "task": tid, "base_task": case["base_task"], "language": desc, "seed": SEED,
            "mode": args.mode, "success": bool(done), "steps": steps, "replans": replans,
            "trigger_count": trig_n, "stall_trig_count": stall_trig_n, "mov_trig_count": mov_trig_n,
            "accepted_count": acc_n, "rollback_count": rb_n,
            "mean_e_rel": round(float(np.mean(e_vals)), 4) if e_vals else None,
            "mean_cos_t8": round(float(np.mean(c_vals)), 4) if c_vals else None,
            "wall_s": round(time.perf_counter() - t_ep, 2),
            "action_sha256": sha, "trig0_sha_eq": t0_sha,
            "trig_trace": trig_trace,
        }
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["smoke", "id10", "light45", "bg45", "bg289", "light274"])
    ap.add_argument("--mode", choices=["joint", "joint_stall", "joint_v61", "one_pass_all", "one_pass_stall"], default="joint")
    ap.add_argument("--base-dir", default=None)
    ap.add_argument("--ar2-ckpt", default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--online-win", type=int, default=400)
    ap.add_argument("--online-min", type=int, default=50)
    ap.add_argument("--buf-ep-cap", type=int, default=12)
    ap.add_argument("--q-hi", type=float, default=0.90)
    ap.add_argument("--q-lo", type=float, default=0.10)
    ap.add_argument("--stall-q-hi", type=float, default=0.85)
    ap.add_argument("--stall-q-lo", type=float, default=0.15)
    ap.add_argument("--mov-q-hi", type=float, default=0.90)
    ap.add_argument("--mov-q-lo", type=float, default=0.10)
    ap.add_argument("--mov-streak", type=int, default=2)
    ap.add_argument("--allow-mov", type=int, default=1)
    ap.add_argument("--stall-rp", type=int, default=4)
    ap.add_argument("--stall-eef-mm", type=float, default=10.0)
    ap.add_argument("--stall-rot-deg", type=float, default=5.0)
    ap.add_argument("--stall-e", type=float, default=0.95)
    ap.add_argument("--stall-c", type=float, default=0.25)
    ap.add_argument("--stall-logic", choices=["and", "or"], default="and")
    ap.add_argument("--post-k", type=int, default=15)
    ap.add_argument("--post-lr", type=float, default=0.04)
    ap.add_argument("--radius", type=float, default=0.35)
    ap.add_argument("--radius-stall", type=float, default=0.35)
    ap.add_argument("--radius-mov", type=float, default=0.18)
    ap.add_argument("--margin-drop", type=float, default=0.05)
    ap.add_argument("--dcos-min", type=float, default=0.0)
    ap.add_argument("--mov-max-tr3-mm", type=float, default=999.0)
    ap.add_argument("--escalate-streak", type=int, default=0)
    ap.add_argument("--exec-steps", type=int, default=8)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    out_dir = OUT_ROOT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    base_pt_dir = Path(args.base_dir) / "per_task" if args.base_dir else None

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    all_cases = load_cases(args.group)
    cases = all_cases[args.shard_idx::args.num_shards]
    cfg, model, processor = build_model()
    prompt_cache = preencode_prompts(model, suite, cases)
    ac_ranker, pred_fn = build_ar2(ar2_ckpt=args.ar2_ckpt, device="cuda")

    online_buf_e, online_buf_c = [], []
    rows = []
    for idx, case in enumerate(cases):
        tid = int(case["task"])
        base_row = None
        if base_pt_dir is not None and (base_pt_dir / f"task{tid}_seed{SEED}.json").exists():
            base_row = json.loads((base_pt_dir / f"task{tid}_seed{SEED}.json").read_text())

        pt_file = out_dir / "per_task" / f"task{tid}_seed{SEED}.json"
        if pt_file.exists():
            rows.append(json.loads(pt_file.read_text()))
            continue

        print(f"START {args.tag} [{idx+1}/{len(cases)}] tid={tid}", flush=True)
        row = run_episode(cfg, model, processor, ac_ranker, pred_fn, prompt_cache, suite, case, args, online_buf_e, online_buf_c, base_row=base_row)
        atomic_json(pt_file, row)
        rows.append(row)

        b_ok = None if base_row is None else base_row["success"]
        r_ok, r_st, r_tr, r_acc, r_rb, r_e, r_c, r_w, r_t0 = (
            row["success"], row["steps"], row["trigger_count"], row["accepted_count"],
            row["rollback_count"], row["mean_e_rel"], row["mean_cos_t8"], row["wall_s"], row["trig0_sha_eq"]
        )
        print(f"DONE {args.tag} [{len(rows)}/{len(cases)}] tid={tid} base={b_ok} pact={r_ok} st={r_st} tr={r_tr}(acc={r_acc},rb={r_rb}) e={r_e} c={r_c} wall={r_w}s t0_sha={r_t0}", flush=True)

        paired = []
        for r in rows:
            rtid = r["task"]; bf = (base_pt_dir / f"task{rtid}_seed{SEED}.json") if base_pt_dir else None
            if bf and bf.exists():
                paired.append((json.loads(bf.read_text())["success"], r["success"]))
        gains = sum(1 for bo, po in paired if (not bo) and po)
        losses = sum(1 for bo, po in paired if bo and (not po))
        tot_rp = sum(r["replans"] for r in rows)
        tot_tr = sum(r["trigger_count"] for r in rows)
        t0_checks = [r["trig0_sha_eq"] for r in rows if r["trig0_sha_eq"] is not None]
        summary = {
            "tag": args.tag, "group": args.group, "mode": args.mode,
            "completed": len(rows), "total": len(cases),
            "base_successes": sum(1 for bo, _ in paired if bo) if paired else None,
            "pact_successes": sum(r["success"] for r in rows),
            "pact_sr": round(sum(r["success"] for r in rows) / len(rows), 4),
            "gain": gains, "loss": losses, "net": gains - losses,
            "delta_pp": round((gains - losses) / len(paired) * 100.0, 2) if paired else None,
            "trigger_rate": round(tot_tr / max(tot_rp, 1), 4),
            "accepted_total": sum(r["accepted_count"] for r in rows),
            "rollback_total": sum(r["rollback_count"] for r in rows),
            "trig0_sha_parity": f"{sum(t0_checks)}/{len(t0_checks)}",
            "avg_wall_s": round(float(np.mean([r["wall_s"] for r in rows])), 2),
            "online_buf_n": len(online_buf_e),
            "thr_e": round(float(np.quantile(online_buf_e[-args.online_win:], args.q_hi)), 4) if len(online_buf_e) >= args.online_min else None,
            "thr_c": round(float(np.quantile(online_buf_c[-args.online_win:], args.q_lo)), 4) if len(online_buf_c) >= args.online_min else None,
            **mem_stats(),
        }
        sum_name = f"summary_shard{args.shard_idx}.json" if args.num_shards > 1 else "summary.json"
        atomic_json(out_dir / sum_name, summary)

    print("ALL_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
