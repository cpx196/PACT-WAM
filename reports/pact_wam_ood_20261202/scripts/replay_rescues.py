"""Side-by-side visual replay of 3 rescued tasks: BG289 tid=36, tid=52 (SCENE4) & Light274 tid=2384 (SCENE8)."""
import os
os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
from wand.api import library as _wand_library  # noqa: F401
import inspect, json, re, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from hydra import compose, initialize_config_dir

ROOT = Path("/data/pxchen/PACT-WAM")
V3 = ROOT / "evaluate_results/clean_eager_v3_20261201"
OUT = ROOT / "evaluate_results/rescue_vis_20261202"
GPU_IDX = 7
SEED = 7

sys.path.insert(0, str(V3))
from fastwam_ar2_eval import ARRanker, RawAdapter
from experiments.libero import eval_libero_single as native
from experiments.libero.libero_utils import get_libero_dummy_action, get_libero_env
from experiments.libero.text_context_cache import load_cache

POST_K, POST_LR, POST_RADIUS, POST_BT_TRIES = 15, 0.04, 0.35, 3
MARGIN_REL_DROP, MARGIN_COS_DELTA = 0.05, 0.0

# Exact tasks and the exact threshold logged in v3 when each episode ran
TARGETS = [
    dict(tag="bg289_scene4_tid36", tid=36, v3_json=V3 / "bg289_planA_v3_eager/per_task/task36_seed7.json",
         snap_rps=[20, 32, 35, 42, 50, 75]),
    dict(tag="bg289_scene4_tid52", tid=52, v3_json=V3 / "bg289_planA_v3_eager/per_task/task52_seed7.json",
         snap_rps=[20, 37, 42, 48, 54, 75]),
    dict(tag="light274_scene8_tid2384", tid=2384, v3_json=V3 / "light274_planA_v3_eager/per_task/task2384_seed7.json",
         snap_rps=[18, 37, 42, 55, 70, 82]),
]

def clean_desc(s):
    return re.sub(r"\s+(?:light|table|tb)\s+\d+\s*$", "", str(s).strip(), flags=re.I)

def denorm_to_env_action(norm_a, processor):
    ea = native._denormalize_action(norm_a, processor)
    ea[..., -1] = -(ea[..., -1] * 2.0 - 1.0)
    ea[..., -1] = np.sign(ea[..., -1])
    return ea

def annotate(im, text, color=(255, 255, 0)):
    im = im.copy()
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, im.width, 28], fill=(0, 0, 0))
    dr.text((4, 2), text, fill=color)
    return im

@torch.no_grad()
def predict_ar2(pred_fn, stats, curr_rep, state8, actions_np, device):
    am, ast = stats["action"]; sm, sst = stats["state"]
    a_t = (torch.as_tensor(actions_np, device=device, dtype=torch.float32) - am) / ast
    s_t = (torch.as_tensor(state8, device=device, dtype=torch.float32)[None].expand(len(actions_np), -1) - sm) / sst
    z0 = curr_rep.to(device=device, dtype=torch.float32).expand(len(actions_np), -1, -1)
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
    diffs = []
    for i in range(3):
        diffs.append((preds[2*i] - preds[2*i+1]).square().mean(dim=-1))
    sens = torch.stack(diffs, dim=0).mean(dim=0)
    k = max(1, int(0.20 * sens.shape[-1]))
    w = torch.zeros_like(sens)
    for t_i in range(sens.shape[0]):
        idx = torch.topk(sens[t_i], k=k).indices
        w[t_i, idx] = 1.0
    return w / w.mean(dim=-1, keepdim=True).clamp_min(1e-6)

def run_replay(**kw):
    cfg, model, processor, ac_ranker, ac_adapter = (
        kw["cfg"], kw["model"], kw["processor"], kw["ac_ranker"], kw["ac_adapter"]
    )
    device = torch.device("cuda:%d" % GPU_IDX)
    torch.cuda.set_device(device)
    egl_map = json.loads((V3 / "egl_map.json").read_text())
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_map[str(GPU_IDX)])
    model.to(device); model.device = device
    ac_ranker.device = device
    ac_ranker.encoder.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    ac_ranker.predictor.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    ac_ranker.stats = {k: (m.to(device=device, dtype=torch.float32), s.to(device=device, dtype=torch.float32)) for k, (m, s) in ac_ranker.stats.items()}
    pred_fn = ac_ranker.predictor  # eager FP32 fast enough for 3 tasks, zero compile wait!

    action_key = processor.shape_meta["action"][0]["key"]
    normalizer = processor.normalizer.normalizers["action"][action_key]
    norm_scale = normalizer.scale.to(device=device, dtype=torch.float32)
    norm_offset = normalizer.offset.to(device=device, dtype=torch.float32)

    action_horizon, input_w, input_h = int(kw["action_horizon"]), int(kw["input_w"]), int(kw["input_h"])
    num_video_frames = native._get_num_video_frames(cfg)
    vid_sig = set(inspect.signature(model.infer_video).parameters)
    act_sig = set(inspect.signature(model.infer_action).parameters)

    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()["libero_10"]()

    summary = []
    for tgt in TARGETS:
        tid = tgt["tid"]
        v3_rec = json.loads(tgt["v3_json"].read_text())
        # Replay exact triggered replans from v3_rec so we match the exact v3 episode trajectory!
        trig_rps = {x["rp"]: x for x in v3_rec["trig_trace"]}
        first_trig_rp = min(trig_rps.keys())
        snap_rps = tgt["snap_rps"]

        def run_one(do_opt):
            task = suite.get_task(tid)
            env, raw_desc = get_libero_env(task, resolution=256, seed=SEED)
            inits = suite.get_task_init_states(tid)
            cfg.seed = SEED
            native.set_global_seed(SEED, get_worker_init_fn=False)
            env.seed(SEED); env.reset()
            obs = env.set_init_state(inits[0])
            for _ in range(30):
                obs, _, _, _ = env.step(get_libero_dummy_action())
            clean = clean_desc(raw_desc)
            prompt = native.DEFAULT_PROMPT.format(task=clean)
            ctx, msk = model._libero_prompt_context_cache[prompt]

            eef_hist = []
            snaps = {}
            wam_strip = None
            act_logs = []
            done = False; steps = replans = 0
            last_img = None

            while steps < 700 and not done:
                eef_now = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                eef_hist.append(eef_now.copy())
                tr3 = float(np.linalg.norm(eef_now - eef_hist[-4]) * 1000.0) if len(eef_hist) >= 4 else 999.0

                image, proprio, imgs = native._obs_to_model_input(
                    obs, cfg=cfg, processor=processor, width=input_w, height=input_h, device=str(device), dtype=model.torch_dtype
                )
                curr_img = Image.fromarray(np.asarray(native._agentview_for_jepa(imgs, processor), dtype=np.uint8))
                last_img = curr_img

                ikw = dict(
                    input_image=image, action_horizon=action_horizon, negative_prompt="", text_cfg_scale=1.0,
                    num_inference_steps=10, proprio=proprio, sigma_shift=None, video_sigma_shift=1.0, action_sigma_shift=1.0,
                    seed=SEED, rand_device="cpu", tiled=False,
                    context=ctx.to(device=device, dtype=model.torch_dtype, non_blocking=True),
                    context_mask=msk.to(device=device, dtype=torch.bool, non_blocking=True),
                    prompt=None, num_video_frames=num_video_frames,
                )
                with torch.no_grad():
                    vlat = model.infer_video(**{k: v for k, v in ikw.items() if k in vid_sig}, compile_video_infer=False, decode_video=False)["video_latents"]
                    ak1 = {k: v for k, v in ikw.items() if k in act_sig}
                    ak1["num_action_candidates"] = 1; ak1["action_infer_mode"] = "idm"
                    norm_a0 = model.infer_action_from_video(video_latents=vlat, **ak1, compile_action_infer=False)["action"].detach().cpu().float()
                    if norm_a0.ndim == 2: norm_a0 = norm_a0[None]
                    c0_8 = denorm_to_env_action(norm_a0, processor)[0][:8].astype(np.float32)

                rp_idx = replans + 1  # matches 1-indexed rp in trig_trace
                act_exec = c0_8
                did_acc = False

                if do_opt and (rp_idx in trig_rps):
                    with torch.no_grad():
                        dec = model.decode_video_latents(vlat, tiled=False, compile_vae_decode=False)
                        pfs = native._select_predicted_future_frames(dec, cfg)
                        if rp_idx == first_trig_rp and wam_strip is None:
                            f_ims = [annotate(curr_img, "WAM_IN rp=%d tr3=%.0fmm" % (rp_idx, tr3), (0, 255, 255))]
                            for fi, f in enumerate(pfs[:3]):
                                im = f if isinstance(f, Image.Image) else Image.fromarray(np.asarray(f, dtype=np.uint8))
                                if im.width == 2 * im.height:
                                    im = im.crop((0, 0, im.height, im.height))
                                im = im.resize(curr_img.size)
                                f_ims.append(annotate(im, "WAM pred f%d" % ([1,4,8][fi]), (0, 255, 255)))
                            wam_strip = f_ims

                        state8 = ac_adapter.state_from_observation(obs)
                        with torch.autocast("cuda", enabled=False):
                            cr = ac_ranker.encoder(ac_ranker.pixels(curr_img)[None].to(device, torch.bfloat16)).float()
                            pairs = [[pfs[0], pfs[1]], [pfs[1], pfs[2]], [pfs[0], pfs[0]]]
                            pb = torch.stack([torch.stack([ac_ranker.pixels(f) for f in pr]) for pr in pairs]).to(device, torch.bfloat16)
                            preps = ac_ranker.encoder.encode_pair(pb).reshape(3, 576, 1024).float()
                        dwam = preps[:2] - preps[2].unsqueeze(0)
                        a_zero = np.zeros((1, 8, 7), dtype=np.float32); a_zero[0, :, 6] = c0_8[:, 6]
                        p_base = predict_ar2(pred_fn, ac_ranker.stats, cr, state8, np.concatenate([c0_8[None], a_zero], axis=0), device)
                        p0, pz = p_base[0], p_base[1]
                        dp0 = p0 - pz
                        cos_t8 = float(F.cosine_similarity(dp0[1].flatten(0), dwam[1].flatten(0), dim=0).item())

                    w_top20 = compute_cf_mask_top20(pred_fn, ac_ranker.stats, cr, state8, c0_8, device)
                    am, ast = ac_ranker.stats["action"]; sm, sst = ac_ranker.stats["state"]
                    sn_t = (torch.as_tensor(state8, device=device, dtype=torch.float32)[None] - sm) / sst
                    z0_c = cr.to(device=device, dtype=torch.float32).detach()
                    pz_c = pz.detach(); dwam_c = dwam.detach()
                    g_t = torch.as_tensor(c0_8[None, :, 6:7], device=device, dtype=torch.float32)

                    def energy_m5(clean_na):
                        denorm = (clean_na[:, :8] - norm_offset) / norm_scale
                        exec_a = torch.cat((denorm[..., :6], g_t), dim=-1)
                        an = (exec_a - am) / ast
                        with torch.autocast("cuda", enabled=False):
                            p1 = pred_fn(z0_c, an[:, :4], sn_t, 0)
                            p2 = pred_fn(p1, an[:, 4:8], sn_t, 1)
                            p = torch.stack([p1, p2], dim=1)[0].float()
                            return (((p - pz_c) - dwam_c).square().mean(dim=-1) * w_top20).mean()

                    base_na = norm_a0[:, :8].to(device=device, dtype=torch.float32).clone()
                    cur_na = base_na.clone()
                    with torch.no_grad():
                        base_lm = float(energy_m5(base_na).item()); cur_l = base_lm
                    cur_lr = POST_LR
                    for _ in range(POST_K):
                        x = cur_na.detach().clone().requires_grad_(True)
                        with torch.enable_grad():
                            g = torch.autograd.grad(energy_m5(x), x, only_inputs=True)[0]
                        g_sub = g[:, :8, :6]
                        g_rms = g_sub.square().mean().sqrt().clamp_min(1e-8)
                        acc_s = False
                        for _bt in range(POST_BT_TRIES):
                            cand = cur_na.clone()
                            cand[:, :8, :6] = cand[:, :8, :6] - cur_lr * (g_sub / g_rms)
                            delta = cand[:, :8, :6] - base_na[:, :8, :6]
                            d_rms = delta.square().mean().sqrt()
                            if float(d_rms) > POST_RADIUS:
                                cand[:, :8, :6] = base_na[:, :8, :6] + delta * (POST_RADIUS / d_rms)
                            den = ((cand[:, :8] - norm_offset) / norm_scale).clamp(-1.0, 1.0)
                            cand[:, :8, :6] = den[:, :, :6] * norm_scale[:6] + norm_offset[:6]
                            with torch.no_grad():
                                cl = float(energy_m5(cand).item())
                            if cl < cur_l:
                                cur_na = cand; cur_l = cl; acc_s = True; break
                            cur_lr *= 0.5
                        if not acc_s:
                            break
                    opt_env = denorm_to_env_action(cur_na.detach().cpu(), processor)[0][:8].astype(np.float32)
                    with torch.no_grad():
                        p_opt = predict_ar2(pred_fn, ac_ranker.stats, cr, state8, opt_env[None], device)[0]
                        dp_opt = p_opt - pz_c
                        opt_lm = float((((dp_opt - dwam_c) ** 2).mean(dim=-1) * w_top20).mean().item())
                        opt_cos = float(F.cosine_similarity(dp_opt[1].flatten(0), dwam_c[1].flatten(0), dim=0).item())
                    rd = (base_lm - opt_lm) / max(base_lm, 1e-12)
                    if rd >= MARGIN_REL_DROP and (opt_cos - cos_t8) > MARGIN_COS_DELTA:
                        act_exec = opt_env; did_acc = True

                    a0_xyz = c0_8[:, :3].mean(axis=0); opt_xyz = act_exec[:, :3].mean(axis=0)
                    a0_n = float(np.linalg.norm(c0_8[:, :3], axis=-1).mean())
                    opt_n = float(np.linalg.norm(act_exec[:, :3], axis=-1).mean())
                    act_logs.append(dict(
                        rp=rp_idx, tr3=round(tr3, 1), acc=int(did_acc), rd=round(rd, 3),
                        a0_norm=round(a0_n, 3), opt_norm=round(opt_n, 3),
                        a0_xyz=[round(float(v), 2) for v in a0_xyz],
                        opt_xyz=[round(float(v), 2) for v in opt_xyz],
                        d_xyz=[round(float(v), 2) for v in (opt_xyz - a0_xyz)],
                        grip=round(float(c0_8[:, 6].mean()), 1),
                    ))

                if rp_idx in snap_rps:
                    cn = float(np.linalg.norm(act_exec[:, :3], axis=-1).mean())
                    lbl = "%s rp=%d tr3=%.0f cmd=%.2f%s" % ("V3" if do_opt else "BASE", rp_idx, tr3, cn, "*" if did_acc else "")
                    col = (80, 255, 80) if did_acc else (255, 255, 0)
                    snaps[rp_idx] = annotate(curr_img, lbl, col)

                replans += 1
                for a in act_exec:
                    obs, _, done, _ = env.step(a.tolist())
                    steps += 1
                    if done or steps >= 700:
                        break

            # Fill any remaining snap_rps after episode ended with final frame
            end_lbl = "%s %s st=%d" % ("V3" if do_opt else "BASE", "SUCC" if done else "FAIL", steps)
            end_col = (80, 255, 80) if done else (255, 100, 100)
            end_im = annotate(last_img, end_lbl, end_col)
            env.close()
            return dict(success=bool(done), steps=steps, snaps=snaps, end_im=end_im, wam_strip=wam_strip, act_logs=act_logs)

        res_b = run_one(do_opt=False)
        res_v = run_one(do_opt=True)

        # Build 3-row collage: Row 1 = Base, Row 2 = V3, Row 3 = WAM Pred at first_trig_rp
        ncols = len(snap_rps)
        w, h = res_b["end_im"].size
        canvas = Image.new("RGB", (w * ncols, h * 3), (20, 20, 20))
        for ci, rp in enumerate(snap_rps):
            canvas.paste(res_b["snaps"].get(rp, res_b["end_im"]), (ci * w, 0))
            canvas.paste(res_v["snaps"].get(rp, res_v["end_im"]), (ci * w, h))
        if res_v["wam_strip"]:
            for ci, im in enumerate(res_v["wam_strip"][:ncols]):
                canvas.paste(im, (ci * w, 2 * h))
        out_p = OUT / "collages" / ("%s.png" % tgt["tag"])
        canvas.save(out_p)
        print("\n[%s] BASE=(%s,%d) -> V3=(%s,%d) | saved %s" % (
            tgt["tag"], res_b["success"], res_b["steps"], res_v["success"], res_v["steps"], out_p), flush=True)
        for al in res_v["act_logs"][:6]:
            print("  ", al, flush=True)
        summary.append(dict(tag=tgt["tag"], tid=tid, base_succ=res_b["success"], base_steps=res_b["steps"],
                            v3_succ=res_v["success"], v3_steps=res_v["steps"], act_logs=res_v["act_logs"]))

    (OUT / "replay_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nREPLAY_COMPLETE", flush=True)
    return None, dict(successes=0, duration=0.0)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Load T5 cache from BG289 manifest (contains all 10 LIBERO-10 prompts!)
    man = json.loads((V3 / "manifest_bg289.json").read_text())
    native.clean_libero_task_description = clean_desc
    native.VJEPA2ACRanker = ARRanker
    native.LiberoACAdapter = RawAdapter
    native._resolve_eval_device = lambda cfg: "cpu"
    native._evaluation_task_keys = lambda cfg: [("libero_10", 36)]
    def _load_t5(*a, **kw):
        t5_man = json.loads(Path(man["t5_cache_manifest"]).read_text())
        full_prompts = sorted(set(t5_man["reused_prompts"] + t5_man["new_gpu_prompts"]))
        cache, _ = load_cache(Path(t5_man["path"]), t5_man["identity"], full_prompts, t5_man["sha256"])
        return cache
    native._preencode_prompt_contexts = _load_t5
    native._run_task_to_file = run_replay
    overrides = [
        "task=libero_optional_idm_2cam224_1e-4",
        "ckpt=/data/pxchen/PACT-WAM/checkpoints/fastwam/libero_optional_idm_2cam224.pt",
        "EVALUATION.output_dir=%s/native" % OUT,
        "EVALUATION.num_trials=1", "EVALUATION.max_steps_override=700",
        "EVALUATION.dataset_stats_path=/data/pxchen/PACT-WAM/checkpoints/fastwam/libero_optional_idm_2cam224_dataset_stats.json",
        "EVALUATION.replan_steps=8", "EVALUATION.num_inference_steps=10",
        "EVALUATION.compile_action_infer=false", "EVALUATION.visualize_future_video=true",
        "EVALUATION.offload_text_encoder=true", "EVALUATION.action_infer_mode=idm",
        "EVALUATION.video_sigma_shift=1.0", "EVALUATION.action_sigma_shift=1.0", "EVALUATION.sigma_shift=null",
        "EVALUATION.num_steps_wait=30", "EVALUATION.trigger_probe.enabled=false",
        "model.load_text_encoder=true", "model.redirect_common_files=false", "model.skip_dit_load_from_pretrain=true",
        "seed=7", "EVALUATION.vjepa2_ac.enabled=true", "EVALUATION.vjepa2_ac.num_action_candidates=8",
        "EVALUATION.vjepa2_ac.camera.preset=libero_default", "EVALUATION.vjepa2_ac.camera.name=agentview",
        "EVALUATION.vjepa2_ac.camera.position=null", "EVALUATION.vjepa2_ac.camera.quaternion=null",
        "EVALUATION.vjepa2_ac.camera.fovy=null", "EVALUATION.vjepa2_ac.camera.image_rotation_degrees=180",
        "EVALUATION.vjepa2_ac.guidance.enabled=false", "EVALUATION.vjepa2_ac.guidance.overlap_encoder_with_action=false",
        "EVALUATION.vjepa2_ac.guidance.compile_predictor=false", "EVALUATION.vjepa2_ac.guidance.after_flow_steps=[7,8,9]",
        "EVALUATION.vjepa2_ac.guidance.last_flow_steps=2", "EVALUATION.vjepa2_ac.guidance.step_size=1",
        "EVALUATION.vjepa2_ac.guidance.normalize_gradient=false", "EVALUATION.vjepa2_ac.guidance.max_delta_rms=null",
        "EVALUATION.vjepa2_ac.guidance.ac_steps=2", "EVALUATION.vjepa2_ac.guidance.verify_descent=true",
        "EVALUATION.vjepa2_ac.guidance.trigger.enabled=false", "EVALUATION.vjepa2_ac.candidate_generation_mode=separate",
        "EVALUATION.vjepa2_ac.replan_steps=8", "EVALUATION.vjepa2_ac.device=cpu", "EVALUATION.vjepa2_ac.dtype=float32",
        "EVALUATION.vjepa2_ac.checkpoint_path=/data/pxchen/PACT-WAM/artifacts/ar2_counterfactual_20261123/ar2_cf_best.pt",
        "EVALUATION.vjepa2_ac.repo_path=/data/pxchen/vjepa2", "EVALUATION.vjepa2_ac.low_level_steps_per_ac_step=4",
        "EVALUATION.vjepa2_ac.max_ac_steps=8", "EVALUATION.vjepa2_ac.max_gripper_width=0.08",
        "EVALUATION.vjepa2_ac.osc_position_scale=0.011741824357686977",
        "EVALUATION.vjepa2_ac.osc_rotation_scale=0.11034873961020975",
        "++EVALUATION.vjepa2_ac.encoder_image_rotation_degrees=0",
        "EVALUATION.text_encoder_batch_size=1", "EVALUATION.binarize_gripper=true",
        "EVALUATION.task_suite_name=libero_10", "EVALUATION.task_id=36",
        "EVALUATION.use_action_ensembler=false", "++EVALUATION.vjepa2_ac.guidance.loss=mse",
    ]
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        cfg = compose(config_name="sim_libero", overrides=overrides)
    native.eval_single_process.__wrapped__(cfg)
