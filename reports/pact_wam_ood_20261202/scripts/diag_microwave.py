"""Forensic diagnosis of 8 failed KITCHEN_SCENE6 (microwave) Light274 tasks on GPU 3."""
import os
os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
from wand.api import library as _wand_library  # noqa: F401
import inspect, json, re, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from hydra import compose, initialize_config_dir

ROOT = Path("/data/pxchen/PACT-WAM")
L274 = ROOT / "evaluate_results/light274_full_diag_20261129"
OUT = ROOT / "evaluate_results/microwave_diag_20261130"
GPU_IDX = 6
SEED = 7
TASKS = [2337, 2355, 2361, 2373, 2347, 2353, 2363, 2366]

sys.path.insert(0, str(L274))
from fastwam_ar2_eval import ARRanker, RawAdapter
from experiments.libero import eval_libero_single as native
from experiments.libero.libero_utils import get_libero_dummy_action, get_libero_env
from experiments.libero.text_context_cache import load_cache

def clean_desc(s):
    return re.sub(r"\s+(?:light|table|tb)\s+\d+\s*$", "", str(s).strip(), flags=re.I)

def denorm_to_env_action(norm_a, processor):
    ea = native._denormalize_action(norm_a, processor)
    ea[..., -1] = -(ea[..., -1] * 2.0 - 1.0)
    ea[..., -1] = np.sign(ea[..., -1])
    return ea

def get_scene_state(env, obs):
    sim = env.env.sim
    eef = np.asarray(obs["robot0_eef_pos"], dtype=float)
    grip = float(np.mean(np.abs(obs["robot0_gripper_qpos"])))
    mug_pos = None
    mw_pos = None
    for bname in sim.model.body_names:
        bl = bname.lower()
        if "mug" in bl and mug_pos is None:
            mug_pos = sim.data.get_body_xpos(bname).copy()
        if "microwave" in bl and mw_pos is None:
            mw_pos = sim.data.get_body_xpos(bname).copy()
    mw_joint = None
    for jname in sim.model.joint_names:
        if "microwave" in jname.lower():
            mw_joint = float(sim.data.get_joint_qpos(jname))
            break
    return dict(
        eef=eef.tolist(),
        grip=round(grip, 4),
        mug=(mug_pos.tolist() if mug_pos is not None else None),
        mw=(mw_pos.tolist() if mw_pos is not None else None),
        mw_joint=(round(mw_joint, 4) if mw_joint is not None else None),
    )

def save_strip(curr_img, pfs, out_path):
    imgs = [Image.fromarray(np.asarray(curr_img, dtype=np.uint8))]
    for f in pfs[:3]:
        im = f if isinstance(f, Image.Image) else Image.fromarray(np.asarray(f, dtype=np.uint8))
        if im.width == 2 * im.height:
            im = im.crop((0, 0, im.height, im.height))
        imgs.append(im.resize(imgs[0].size))
    w, h = imgs[0].size
    canvas = Image.new("RGB", (w * len(imgs), h))
    for i, im in enumerate(imgs):
        canvas.paste(im, (i * w, 0))
    canvas.save(out_path)

def run_diag(**kw):
    cfg, model, processor, ac_ranker, ac_adapter = (
        kw["cfg"], kw["model"], kw["processor"], kw["ac_ranker"], kw["ac_adapter"]
    )
    device = torch.device("cuda:%d" % GPU_IDX)
    torch.cuda.set_device(device)
    egl_map = json.loads((L274 / "egl_map.json").read_text())
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_map[str(GPU_IDX)])
    model.to(device); model.device = device
    ac_ranker.device = device
    ac_ranker.encoder.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    ac_ranker.predictor.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    ac_ranker.stats = {k: (m.to(device=device, dtype=torch.float32), s.to(device=device, dtype=torch.float32)) for k, (m, s) in ac_ranker.stats.items()}

    action_horizon, input_w, input_h = int(kw["action_horizon"]), int(kw["input_w"]), int(kw["input_h"])
    num_video_frames = native._get_num_video_frames(cfg)
    vid_sig = set(inspect.signature(model.infer_video).parameters)
    act_sig = set(inspect.signature(model.infer_action).parameters)

    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()["libero_10"]()

    summary = []
    for tid in TASKS:
        task = suite.get_task(tid)
        env, raw_desc = get_libero_env(task, resolution=256, seed=SEED)
        inits = suite.get_task_init_states(tid)
        env.seed(SEED); env.reset()
        obs = env.set_init_state(inits[0])
        for _ in range(30):
            obs, _, _, _ = env.step(get_libero_dummy_action())

        st0 = get_scene_state(env, obs)
        if tid == TASKS[0]:
            sim = env.env.sim
            print("Body names matching mug/micro:", [b for b in sim.model.body_names if "mug" in b.lower() or "micro" in b.lower()], flush=True)
            print("Joint names matching micro:", [j for j in sim.model.joint_names if "micro" in j.lower()], flush=True)

        clean = clean_desc(raw_desc)
        prompt = native.DEFAULT_PROMPT.format(task=clean)
        ctx, msk = model._libero_prompt_context_cache[prompt]

        eef_hist = []
        done = False
        steps = replans = 0
        mug_z0 = st0["mug"][2] if st0["mug"] else 0.0
        max_mug_dz = 0.0
        min_mug_mw_xy = 999.0
        min_mw_j = st0["mw_joint"] if st0["mw_joint"] is not None else 0.0
        max_mw_j = min_mw_j
        stall_logs = []

        while steps < 700 and not done:
            eef_now = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            eef_hist.append(eef_now.copy())
            tr3 = float(np.linalg.norm(eef_now - eef_hist[-4]) * 1000.0) if len(eef_hist) >= 4 else 999.0

            image, proprio, imgs = native._obs_to_model_input(
                obs, cfg=cfg, processor=processor, width=input_w, height=input_h, device=str(device), dtype=model.torch_dtype
            )
            ikw = dict(
                input_image=image, action_horizon=action_horizon, negative_prompt="", text_cfg_scale=1.0,
                num_inference_steps=10, proprio=proprio, sigma_shift=None, video_sigma_shift=1.0, action_sigma_shift=1.0,
                seed=SEED + replans, rand_device="cpu", tiled=False,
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

                # Decode + JEPA metrics on key replans or every 5th replan after rp=15
                if replans in (15, 22, 30, 45, 65):
                    dec = model.decode_video_latents(vlat, tiled=False, compile_vae_decode=False)
                    pfs = native._select_predicted_future_frames(dec, cfg)
                    curr_img = native._agentview_for_jepa(imgs, processor)
                    if replans in (22, 35, 45, 65):
                        save_strip(curr_img, pfs, OUT / "frames" / ("task%d_rp%02d.png" % (tid, replans)))
                    state8 = ac_adapter.state_from_observation(obs)
                    with torch.autocast("cuda", enabled=False):
                        cr = ac_ranker.encoder(ac_ranker.pixels(curr_img)[None].to(device, torch.bfloat16)).float()
                        pairs = [[pfs[0], pfs[1]], [pfs[1], pfs[2]], [pfs[0], pfs[0]]]
                        pb = torch.stack([torch.stack([ac_ranker.pixels(f) for f in pr]) for pr in pairs]).to(device, torch.bfloat16)
                        preps = ac_ranker.encoder.encode_pair(pb).reshape(3, 576, 1024).float()
                    dwam = preps[:2] - preps[2].unsqueeze(0)
                    a_zero = np.zeros((1, 8, 7), dtype=np.float32); a_zero[0, :, 6] = c0_8[:, 6]
                    am, ast = ac_ranker.stats["action"]; sm, sst = ac_ranker.stats["state"]
                    a_t = (torch.as_tensor(np.concatenate([c0_8[None], a_zero], axis=0), device=device, dtype=torch.float32) - am) / ast
                    s_t = (torch.as_tensor(state8, device=device, dtype=torch.float32)[None].expand(2, -1) - sm) / sst
                    z0 = cr.expand(2, -1, -1)
                    p1 = ac_ranker.predictor(z0, a_t[:, :4], s_t, 0)
                    p2 = ac_ranker.predictor(p1, a_t[:, 4:8], s_t, 1)
                    pb_out = torch.stack([p1, p2], dim=1)
                    dp0 = pb_out[0] - pb_out[1]
                    m_wam = float(dwam[1].flatten().norm().item())
                    m_act = float(dp0[1].flatten().norm().item())
                    e_rel = float(((dp0 - dwam).flatten(1).norm(dim=-1) / dwam.flatten(1).norm(dim=-1).clamp_min(1e-6)).mean().item())
                    cos8 = float(F.cosine_similarity(dp0[1].flatten(), dwam[1].flatten(), dim=0).item())
                    cmd_xyz_norm = float(np.linalg.norm(c0_8[:, :3], axis=-1).mean())
                    cmd_grip = float(c0_8[:, 6].mean())
                    # Pixel diff between wam_t0 and wam_t8
                    im0 = np.asarray(pfs[0], dtype=float)
                    im2 = np.asarray(pfs[2], dtype=float)
                    if im0.shape[1] == 2 * im0.shape[0]:
                        im0 = im0[:, :im0.shape[0]]; im2 = im2[:, :im2.shape[0]]
                    wam_px_diff = float(np.abs(im2 - im0).mean())
                    sc = get_scene_state(env, obs)
                    mug_dz = (sc["mug"][2] - mug_z0) * 100.0 if sc["mug"] else 0.0
                    mug_mw_xy = float(np.linalg.norm(np.array(sc["mug"][:2]) - np.array(sc["mw"][:2])) * 100.0) if (sc["mug"] and sc["mw"]) else -1.0
                    eef_mug = float(np.linalg.norm(np.array(sc["eef"]) - np.array(sc["mug"])) * 100.0) if sc["mug"] else -1.0
                    stall_logs.append(dict(
                        rp=replans, tr3=round(tr3,1), cmd_xyz=round(cmd_xyz_norm,3), cmd_grip=round(cmd_grip,1),
                        grip_q=sc["grip"], eef_mug_cm=round(eef_mug,1), mug_dz_cm=round(mug_dz,1),
                        mug_mw_cm=round(mug_mw_xy,1), mw_j=sc["mw_joint"],
                        m_wam=round(m_wam,1), m_act=round(m_act,1), wam_px=round(wam_px_diff,2),
                        e_rel=round(e_rel,3), cos8=round(cos8,3),
                    ))

            replans += 1
            for a in c0_8:
                obs, _, done, _ = env.step(a.tolist())
                steps += 1
                if done or steps >= 700:
                    break
            sc = get_scene_state(env, obs)
            if sc["mug"]:
                max_mug_dz = max(max_mug_dz, (sc["mug"][2] - mug_z0) * 100.0)
                if sc["mw"]:
                    min_mug_mw_xy = min(min_mug_mw_xy, float(np.linalg.norm(np.array(sc["mug"][:2]) - np.array(sc["mw"][:2])) * 100.0))
            if sc["mw_joint"] is not None:
                min_mw_j = min(min_mw_j, sc["mw_joint"])
                max_mw_j = max(max_mw_j, sc["mw_joint"])

        st_end = get_scene_state(env, obs)
        env.close()
        row = dict(
            task=tid, succ=bool(done), steps=steps,
            max_mug_dz_cm=round(max_mug_dz, 1),
            min_mug_mw_cm=round(min_mug_mw_xy, 1),
            mw_j_start=st0["mw_joint"], mw_j_end=st_end["mw_joint"],
            mw_j_min=round(min_mw_j, 4), mw_j_max=round(max_mw_j, 4),
            logs=stall_logs,
        )
        summary.append(row)
        print("\n=== Task %d (succ=%s steps=%d | max_mug_dz=%.1fcm min_mug_mw=%.1fcm mw_j: %.3f->%.3f [%.3f,%.3f]) ===" % (
            tid, done, steps, max_mug_dz, min_mug_mw_xy,
            st0["mw_joint"] or 0, st_end["mw_joint"] or 0, min_mw_j, max_mw_j), flush=True)
        for lg in stall_logs:
            print("  rp=%2d tr3=%5.1fmm cmd=%.3f(g=%+.0f) grip=%.3f eef-mug=%4.1fcm mug_dz=%+4.1fcm mug-mw=%4.1fcm mw_j=%+.3f | Mwam=%5.1f Mact=%5.1f px=%4.2f e=%.3f cos=%+.3f" % (
                lg["rp"], lg["tr3"], lg["cmd_xyz"], lg["cmd_grip"], lg["grip_q"],
                lg["eef_mug_cm"], lg["mug_dz_cm"], lg["mug_mw_cm"], lg["mw_j"] or 0,
                lg["m_wam"], lg["m_act"], lg["wam_px"], lg["e_rel"], lg["cos8"]), flush=True)

    (OUT / "diag_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nDIAG_COMPLETE", flush=True)
    return None, dict(successes=0, duration=0.0)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    man = json.loads((L274 / "manifest_light274.json").read_text())
    native.clean_libero_task_description = clean_desc
    native.VJEPA2ACRanker = ARRanker
    native.LiberoACAdapter = RawAdapter
    native._resolve_eval_device = lambda cfg: "cpu"
    native._evaluation_task_keys = lambda cfg: [("libero_10", TASKS[0])]
    def _load_t5(*a, **kw):
        t5_man = json.loads(Path(man["t5_cache_manifest"]).read_text())
        full_prompts = sorted(set(t5_man["reused_prompts"] + t5_man["new_gpu_prompts"]))
        cache, _ = load_cache(Path(t5_man["path"]), t5_man["identity"], full_prompts, t5_man["sha256"])
        return cache
    native._preencode_prompt_contexts = _load_t5
    native._run_task_to_file = run_diag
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
        "EVALUATION.task_suite_name=libero_10", "EVALUATION.task_id=2337",
        "EVALUATION.use_action_ensembler=false", "++EVALUATION.vjepa2_ac.guidance.loss=mse",
    ]
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        cfg = compose(config_name="sim_libero", overrides=overrides)
    native.eval_single_process.__wrapped__(cfg)
