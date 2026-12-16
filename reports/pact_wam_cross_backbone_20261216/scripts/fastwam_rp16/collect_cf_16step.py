"""Stage 3: Collect 360 diverse vanilla-scene states x 8 counterfactual 16-step action branches (2,880 branches).

Uses 10 vanilla-visual libero_10 tasks (zero OOD overlap), T5 CPU cache only (never on GPU),
CPU preload before GPU acquisition, and frozen V-JEPA 2.1 ViT-L 384px BF16 latent encoding.
Targets: [[obs_0, obs_8], [obs_8, obs_16]] matching ARPredictor16 (2x8 = 16 step).
"""
import os
os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
from wand.api import library as _wand_library  # noqa: F401
import json
import subprocess
import sys
import time
import traceback
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from hydra import compose, initialize_config_dir

ROOT = Path("/data/pxchen/PACT-WAM")
OUT = Path(os.environ["CF_OUTPUT"])
sys.path.insert(0, str(OUT))
from fastwam_ar2_eval import RawAdapter
from experiments.libero import eval_libero_single as native
from experiments.libero.libero_utils import get_libero_dummy_action, get_libero_env, get_libero_image
from experiments.libero.text_context_cache import load_cache

VANILLA_TASKS = [
    (1167, "KITCHEN_SCENE3_stove_moka_pot", "turn on the stove and put the moka pot on it"),
    (1208, "KITCHEN_SCENE4_black_bowl_drawer", "put the black bowl in the bottom drawer of the cabinet and close it"),
    (1442, "KITCHEN_SCENE6_mug_microwave", "put the yellow and white mug in the microwave and close it"),
    (1412, "KITCHEN_SCENE8_both_moka_pots", "put both moka pots on the stove"),
    (1371, "LIVING_ROOM_SCENE1_soup_cheese", "put both the alphabet soup and the cream cheese box in the basket"),
    (1101, "LIVING_ROOM_SCENE2_soup_tomato", "put both the alphabet soup and the tomato sauce in the basket"),
    (1146, "LIVING_ROOM_SCENE2_cheese_butter", "put both the cream cheese box and the butter in the basket"),
    (1255, "LIVING_ROOM_SCENE5_two_mugs_plates", "put the white mug on the left plate and put the yellow and white mug on the right plate"),
    (1325, "LIVING_ROOM_SCENE6_white_mug_pudding", "put the white mug on the plate and put the chocolate pudding to the right of the plate"),
    (1297, "STUDY_SCENE1_book_caddy", "pick up the book and place it in the back compartment of the caddy"),
]
T5_MAN_PATH = Path("/data/pxchen/PACT-WAM/evaluate_results/demo_sixarm_diag_20261118/all_task_contexts_manifest.json")
CACHED_PROMPTS = None


class EncoderOnlyRanker:
    """Minimal frozen V-JEPA 2.1 ViT-L 384px BF16 encoder wrapper (no predictor checkpoint needed)."""
    def __init__(self, device="cpu", **kwargs):
        self.device = torch.device(device)
        self.dtype = torch.bfloat16
        self.encoder_image_rotation_degrees = int(kwargs.get("encoder_image_rotation_degrees", 0))
        self.last_timing = {}
        self.calls = 0
        for pkg in ["prismatic", "prismatic.models", "prismatic.models.backbones", "prismatic.models.backbones.vision"]:
            if pkg not in sys.modules:
                mod = types.ModuleType(pkg)
                mod.__path__ = ["/data/pxchen/JEPA_WAM/" + pkg.replace(".", "/")]
                sys.modules[pkg] = mod
        from prismatic.models.backbones.vision.vjepa_vit import VJEPA21ViTBackbone
        enc = ROOT / "checkpoints/jepa_wam_assets_20261009/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt"
        self.encoder = VJEPA21ViTBackbone("vjepa2_1-vit-l-384px", "resize-naive", checkpoint_path=str(enc))
        self.encoder.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)
        print("ENCODER_ONLY_LOADED " + json.dumps(dict(encoder=str(enc), dtype="bfloat16")), flush=True)

    def pixels(self, frame):
        image = frame if isinstance(frame, Image.Image) else Image.fromarray(np.asarray(frame, dtype=np.uint8))
        if image.width == 2 * image.height:
            image = image.crop((0, 0, image.height, image.height))
        return self.encoder.image_transform(image.convert("RGB"))


def save_json(name, val):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(val, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(p)


def status(stage, **kw):
    val = dict(stage=stage, pid=os.getpid(), time=time.strftime("%F %T"), **kw)
    save_json("status.json", val)
    print("CF16_COLLECT_STATUS", json.dumps(val, ensure_ascii=False), flush=True)


def gpu_memory(device):
    mib = 2 ** 20
    return dict(
        device=str(device),
        allocated_mib=round(torch.cuda.memory_allocated(device) / mib, 1),
        reserved_mib=round(torch.cuda.memory_reserved(device) / mib, 1),
        peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / mib, 1),
        peak_reserved_mib=round(torch.cuda.max_memory_reserved(device) / mib, 1),
    )


def load_cached_t5(cfg, **kwargs):
    global CACHED_PROMPTS
    t5_man = json.loads(T5_MAN_PATH.read_text())
    full_prompts = list(t5_man["reused_prompts"]) + list(t5_man["new_gpu_prompts"])
    cache, _ = load_cache(Path(t5_man["path"]), t5_man["identity"], full_prompts, t5_man["sha256"])
    for _, _, desc in VANILLA_TASKS:
        pr = native.DEFAULT_PROMPT.format(task=desc)
        assert pr in cache, f"Missing prompt: {pr}"
    CACHED_PROMPTS = cache
    status("COLLECT_T5_VERIFIED", prompts=len(cache), t5_loaded_on_gpu=False)
    return cache


def acquire_gpu(model, ac_ranker):
    assert all(p.device.type == "cpu" for p in model.parameters())
    assert getattr(model, "text_encoder", None) is None
    assert all(p.device.type == "cpu" for p in ac_ranker.encoder.parameters())
    status("COLLECT_CPU_READY", t5_attached=False)

    preferred = [int(x) for x in os.environ.get("CF_PREFERRED_GPUS", "2,3,0,1").split(",") if x.strip()]
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"], text=True
    )
    by_idx = {}
    for r in rows.splitlines():
        idx, uid, free = map(str.strip, r.split(","))
        by_idx[int(idx)] = (int(free), int(idx), uid)
    picked = None
    for g in preferred:
        if g in by_idx and by_idx[g][0] >= 21000:
            picked = by_idx[g]
            break
    assert picked is not None, f"No idle GPU (>=21000 MiB free) in {preferred}: {by_idx}" 
    free, index, uid = picked
    device = torch.device(f"cuda:{index}")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    actual = str(torch.cuda.get_device_properties(device).uuid)
    assert actual.removeprefix("GPU-") == uid.removeprefix("GPU-")
    egl_map = json.loads((OUT / "egl_map.json").read_text())
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_map[str(index)])

    model.to(device)
    model.device = device
    ac_ranker.device = device
    ac_ranker.encoder.to(device=device, dtype=ac_ranker.dtype).eval().requires_grad_(False)
    torch.cuda.synchronize(device)
    status("COLLECT_GPU_RESIDENT", gpu=index, egl=egl_map[str(index)], **gpu_memory(device))
    return device


def snapshot_env(env):
    inner = env.env
    robot = inner.robots[0]
    ctrl = robot.controller
    ctrl_snap = {}
    for attr in ("goal_pos", "goal_ori", "last_pos", "last_ori", "last_qpos"):
        if hasattr(ctrl, attr):
            v = getattr(ctrl, attr)
            ctrl_snap[attr] = None if v is None else np.array(v, copy=True)
    grip_act = getattr(robot.gripper, "current_action", None)
    return dict(
        sim_state=np.array(env.get_sim_state(), copy=True),
        timestep=int(getattr(inner, "timestep", 0)),
        done=bool(getattr(inner, "done", False)),
        ctrl_snap=ctrl_snap,
        grip_act=None if grip_act is None else np.array(grip_act, copy=True),
    )


def restore_env(env, snap):
    inner = env.env
    inner.timestep = int(snap["timestep"])
    inner.done = bool(snap["done"])
    obs = env.regenerate_obs_from_state(snap["sim_state"])
    robot = inner.robots[0]
    ctrl = robot.controller
    if hasattr(ctrl, "update"):
        ctrl.update()
    for attr, v in snap["ctrl_snap"].items():
        setattr(ctrl, attr, None if v is None else np.array(v, copy=True))
    if snap["grip_act"] is not None:
        robot.gripper.current_action = np.array(snap["grip_act"], copy=True)
    return obs


@torch.inference_mode()
def predict_nominal_action(obs, clean_desc, model, processor, cfg, action_horizon, input_w, input_h, device, seed):
    prompt = native.DEFAULT_PROMPT.format(task=clean_desc)
    cached_context, cached_mask = model._libero_prompt_context_cache[prompt]
    image, proprio, imgs = native._obs_to_model_input(
        obs, cfg=cfg, processor=processor, width=input_w, height=input_h, device=str(device), dtype=model.torch_dtype
    )
    infer_kwargs = dict(
        input_image=image,
        action_horizon=action_horizon,
        negative_prompt="",
        text_cfg_scale=1.0,
        num_inference_steps=10,
        proprio=proprio,
        sigma_shift=None,
        video_sigma_shift=1.0,
        action_sigma_shift=1.0,
        seed=int(seed),
        rand_device="cpu",
        tiled=False,
        context=cached_context.to(device=device, dtype=model.torch_dtype, non_blocking=True),
        context_mask=cached_mask.to(device=device, dtype=torch.bool, non_blocking=True),
        prompt=None,
        num_video_frames=native._get_num_video_frames(cfg),
    )
    vid_sig = set(native.inspect.signature(model.infer_video).parameters)
    pred = model.infer_video(**{k: v for k, v in infer_kwargs.items() if k in vid_sig}, compile_video_infer=False, decode_video=False)
    act_sig = set(native.inspect.signature(model.infer_action).parameters)
    act_kwargs = {k: v for k, v in infer_kwargs.items() if k in act_sig}
    act_kwargs["num_action_candidates"] = 1
    if "action_infer_mode" in act_sig:
        act_kwargs["action_infer_mode"] = "idm"
    act_pred = model.infer_action_from_video(video_latents=pred["video_latents"], **act_kwargs, compile_action_infer=False)
    action = native._denormalize_action(act_pred["action"], processor)[0]  # [32, 7]
    action[..., -1] = action[..., -1] * 2 - 1
    action = native.invert_gripper_action(action)
    action[..., -1] = np.sign(action[..., -1])
    assert action.shape[0] >= 16, action.shape
    return action[:16].astype(np.float32), imgs


def make_8_branches_16step(nominal_a, rng):
    """Create 8 diverse counterfactual 16-step action chunks from nominal_a [16, 7].

    Includes both full-horizon perturbations (independent amplitudes on [0:8] and [8:16])
    and half-horizon perturbations (first-half-only or second-half-only) so 2-step AR
    supervises both cross-step propagation (p1 -> p2) and per-step action sensitivity.
    """
    branches = [nominal_a.copy()]
    # 6 structured +/- x, y, z direction perturbations
    for axis in (0, 1, 2):
        for sign in (+1.0, -1.0):
            b = nominal_a.copy()
            mode = float(rng.random())
            if mode < 0.70:
                amp1 = float(rng.uniform(0.18, 0.50))
                amp2 = float(rng.uniform(0.18, 0.50))
                b[:8, axis] = np.clip(b[:8, axis] + sign * amp1, -1.0, 1.0)
                b[8:16, axis] = np.clip(b[8:16, axis] + sign * amp2, -1.0, 1.0)
            elif mode < 0.85:
                # First half only: tests AR propagation p1 -> p2
                amp1 = float(rng.uniform(0.22, 0.55))
                b[:8, axis] = np.clip(b[:8, axis] + sign * amp1, -1.0, 1.0)
            else:
                # Second half only: tests step-2 action sensitivity
                amp2 = float(rng.uniform(0.22, 0.55))
                b[8:16, axis] = np.clip(b[8:16, axis] + sign * amp2, -1.0, 1.0)
            branches.append(b)
    # 8th branch: combined random diagonal xyz + rotation + occasional gripper flip
    b7 = nominal_a.copy()
    d_xyz = rng.uniform(-0.42, 0.42, size=(1, 3))
    d_rot = rng.uniform(-0.25, 0.25, size=(1, 3))
    b7[:, :3] = np.clip(b7[:, :3] + d_xyz, -1.0, 1.0)
    b7[:, 3:6] = np.clip(b7[:, 3:6] + d_rot, -1.0, 1.0)
    if rng.random() < 0.5:
        b7[:, 6] = -b7[:, 6]
    branches.append(b7.astype(np.float32))
    return np.stack(branches, axis=0)  # [8, 16, 7]


@torch.inference_mode()
def encode_state_and_branches_16(ac_ranker, curr_img, f8_list, f16_list):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x0 = ac_ranker.pixels(curr_img)[None].to(device=ac_ranker.device, dtype=ac_ranker.dtype)
        z0 = ac_ranker.encoder(x0)[0].to(dtype=torch.bfloat16).cpu()  # [576, 1024]
        pairs = []
        for f8, f16 in zip(f8_list, f16_list):
            pairs.append([curr_img, f8])
            pairs.append([f8, f16])
        outs = []
        for i in range(0, len(pairs), 8):
            sub = pairs[i : i + 8]
            batch = torch.stack([torch.stack([ac_ranker.pixels(f) for f in pr]) for pr in sub]).to(
                device=ac_ranker.device, dtype=ac_ranker.dtype
            )
            reps = ac_ranker.encoder.encode_pair(batch).reshape(len(sub), 576, 1024).to(dtype=torch.bfloat16).cpu()
            outs.append(reps)
        y = torch.cat(outs, dim=0).view(len(f8_list), 2, 576, 1024)  # [8, 2, 576, 1024]
    return z0, y


def run_collect(**kw):
    cfg, model, processor, ac_ranker, ac_adapter = (
        kw["cfg"], kw["model"], kw["processor"], kw["ac_ranker"], kw["ac_adapter"]
    )
    device = acquire_gpu(model, ac_ranker)
    action_horizon, input_w, input_h = int(kw["action_horizon"]), int(kw["input_w"]), int(kw["input_h"])
    image_rot = 180

    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()["libero_10"]()

    train_per_task = int(os.environ.get("CF_TRAIN_PER_TASK", "30"))
    val_per_task = int(os.environ.get("CF_VAL_PER_TASK", "6"))
    rng = np.random.default_rng(20261204)

    manifest_rows = []
    started = time.monotonic()
    total_target = len(VANILLA_TASKS) * (train_per_task + val_per_task)
    total_done = 0

    for tid, base_name, clean_desc in VANILLA_TASKS:
        task = suite.get_task(tid)
        init_states = suite.get_task_init_states(tid)

        for split, n_target, init_indices, base_seed in [
            ("train", train_per_task, [0, 1, 2, 3], 101),
            ("val", val_per_task, [4, 5], 201),
        ]:
            shard_path = OUT / "data" / f"{split}_{base_name}.pt"
            if shard_path.exists():
                existing = torch.load(shard_path, map_location="cpu", weights_only=False)
                n_have = len(existing["states"])
                assert existing["actions"].shape == (n_have, 8, 16, 7), existing["actions"].shape
                total_done += n_have
                manifest_rows.append(dict(split=split, task=tid, base_task=base_name, file=str(shard_path), count=n_have))
                continue

            z0_list, y_list, a_list, s_list, meta_list = [], [], [], [], []
            ep_idx = 0
            while len(z0_list) < n_target and ep_idx < 8:
                seed_ep = base_seed + ep_idx * 17
                init_i = init_indices[ep_idx % len(init_indices)] % len(init_states)
                ep_idx += 1
                env, _ = get_libero_env(task, resolution=256, seed=seed_ep)
                env.reset()
                obs = env.set_init_state(init_states[init_i])
                for _ in range(30):
                    obs, _, _, _ = env.step(get_libero_dummy_action())

                done = False
                for rp in range(55):
                    if done or len(z0_list) >= n_target:
                        break
                    nom_a, imgs = predict_nominal_action(
                        obs, clean_desc, model, processor, cfg, action_horizon, input_w, input_h, device, seed_ep + rp
                    )
                    # Sample every 2nd replan starting at rp=1 to cover diverse manipulation phases
                    if rp >= 1 and (rp % 2 == 1):
                        snap = snapshot_env(env)
                        state8 = ac_adapter.state_from_observation(obs)
                        curr_img = native._agentview_for_jepa(imgs, processor)
                        branches = make_8_branches_16step(nom_a, rng)

                        f8_list, f16_list, disps8, disps16 = [], [], [], []
                        eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
                        for k in range(8):
                            obs_k = restore_env(env, snap)
                            f8 = f16 = None
                            d8 = 0.0
                            for s_idx in range(16):
                                obs_k, _, _, _ = env.step(branches[k, s_idx].tolist())
                                if s_idx == 7:
                                    f8 = native._agentview_for_jepa(get_libero_image(obs_k, image_rotation_degrees=image_rot), processor)
                                    d8 = round(float(np.linalg.norm(np.asarray(obs_k["robot0_eef_pos"]) - eef0) * 1000.0), 2)
                                if s_idx == 15:
                                    f16 = native._agentview_for_jepa(get_libero_image(obs_k, image_rotation_degrees=image_rot), processor)
                            disps8.append(d8)
                            disps16.append(round(float(np.linalg.norm(np.asarray(obs_k["robot0_eef_pos"]) - eef0) * 1000.0), 2))
                            f8_list.append(f8)
                            f16_list.append(f16)
                        obs = restore_env(env, snap)
                        z0, y = encode_state_and_branches_16(ac_ranker, curr_img, f8_list, f16_list)
                        z0_list.append(z0)
                        y_list.append(y)
                        a_list.append(torch.from_numpy(branches))
                        s_list.append(torch.from_numpy(state8))
                        meta_list.append(dict(
                            task=tid, base_task=base_name, split=split, ep=ep_idx, replan=rp,
                            disps8_mm=disps8, disps16_mm=disps16,
                        ))
                        total_done += 1
                        if total_done in (1, 2, 5) or total_done % 15 == 0:
                            status(
                                "COLLECTING",
                                completed_states=total_done,
                                total_states=total_target,
                                split=split,
                                base_task=base_name,
                                last_disps8_mm=disps8,
                                last_disps16_mm=disps16,
                                elapsed_s=round(time.monotonic() - started, 1),
                                **gpu_memory(device),
                            )

                    # Advance environment by 8 steps (matches MPC replan=8 trajectory distribution)
                    exec_a = nom_a[:8].copy()
                    if split == "train" and ep_idx >= 2 and rng.random() < 0.25:
                        exec_a[:, :3] = np.clip(exec_a[:, :3] + rng.uniform(-0.20, 0.20, size=(1, 3)), -1.0, 1.0)
                    for s_idx in range(8):
                        obs, _, d, _ = env.step(exec_a[s_idx].tolist())
                        if d:
                            done = True
                            break
                env.close()

            payload = dict(
                z0=torch.stack(z0_list, dim=0),      # [N, 576, 1024] bf16
                y=torch.stack(y_list, dim=0),        # [N, 8, 2, 576, 1024] bf16
                actions=torch.stack(a_list, dim=0),  # [N, 8, 16, 7] fp32
                states=torch.stack(s_list, dim=0),   # [N, 8] fp32
                meta=meta_list,
                action_steps=16,
                targets=[[0, 8], [8, 16]],
            )
            tmp = shard_path.with_suffix(".pt.tmp")
            torch.save(payload, tmp)
            tmp.replace(shard_path)
            manifest_rows.append(dict(split=split, task=tid, base_task=base_name, file=str(shard_path), count=len(z0_list)))
            save_json("data/index.json", dict(
                completed_states=total_done,
                total_target=total_target,
                action_steps=16,
                targets=[[0, 8], [8, 16]],
                elapsed_s=round(time.monotonic() - started, 1),
                shards=manifest_rows,
            ))

    status("COLLECT_COMPLETE", total_states=total_done, elapsed_s=round(time.monotonic() - started, 1))
    return None, dict(successes=0, duration=time.monotonic() - started)


if __name__ == "__main__":
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        native.VJEPA2ACRanker = EncoderOnlyRanker
        native.LiberoACAdapter = RawAdapter
        native._resolve_eval_device = lambda cfg: "cpu"
        native._evaluation_task_keys = lambda cfg: [("libero_10", 2409)]
        native._preencode_prompt_contexts = load_cached_t5
        native._run_task_to_file = run_collect
        with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
            cfg = compose(config_name="sim_libero", overrides=sys.argv[1:])
        status("COLLECT_CPU_LOADING")
        native.eval_single_process.__wrapped__(cfg)
    except BaseException:
        save_json("collect_failure.json", dict(traceback=traceback.format_exc(), time=time.strftime("%F %T")))
        status("COLLECT_FAILED")
        raise
