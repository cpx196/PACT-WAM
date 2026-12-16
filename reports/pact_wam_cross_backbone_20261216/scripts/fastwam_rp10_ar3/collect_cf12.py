"""Stage 1 (4-GPU Sharded): Collect 360 vanilla-scene states x 8 counterfactual 12-step branches (f4, f8, f12)."""
import os
os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
from wand.api import library as _wand_library  # noqa: F401
import json, subprocess, sys, time, traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from hydra import compose, initialize_config_dir

ROOT = Path("/data/pxchen/PACT-WAM")
OUT = Path(os.environ["CF_OUTPUT"])
SHARD_IDX = int(os.environ.get("CF_SHARD_IDX", "0"))
NUM_SHARDS = int(os.environ.get("CF_NUM_SHARDS", "4"))
FIXED_GPU = int(os.environ.get("CF_GPU", str(SHARD_IDX)))

sys.path.insert(0, str(OUT))
from fastwam_ar2_eval import ARRanker, RawAdapter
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


def save_json(name, val):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(val, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(p)


def status(stage, **kw):
    val = dict(stage=stage, shard=SHARD_IDX, gpu=FIXED_GPU, pid=os.getpid(), time=time.strftime("%F %T"), **kw)
    save_json(f"logs/collect_status_s{SHARD_IDX}.json", val)
    print(f"CF12_S{SHARD_IDX}", json.dumps(val, ensure_ascii=False), flush=True)


def load_cached_t5(cfg, **kwargs):
    global CACHED_PROMPTS
    t5_man = json.loads(T5_MAN_PATH.read_text())
    full_prompts = list(t5_man["reused_prompts"]) + list(t5_man["new_gpu_prompts"])
    cache, _ = load_cache(Path(t5_man["path"]), t5_man["identity"], full_prompts, t5_man["sha256"])
    CACHED_PROMPTS = cache
    return cache


def acquire_gpu(model, ac_ranker):
    device = torch.device(f"cuda:{FIXED_GPU}")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    egl_map = json.loads((OUT / "egl_map.json").read_text())
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_map[str(FIXED_GPU)])
    model.to(device)
    model.device = device
    ac_ranker.device = device
    ac_ranker.predictor = None
    ac_ranker.encoder.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    torch.cuda.synchronize(device)
    status("GPU_READY", egl=egl_map[str(FIXED_GPU)], alloc_mib=round(torch.cuda.memory_allocated(device)/2**20, 1))
    return device


def snapshot_env(env):
    inner = env.env
    ctrl = inner.robots[0].controller
    ctrl_snap = {}
    for attr in ("goal_pos", "goal_ori", "last_pos", "last_ori", "last_qpos"):
        if hasattr(ctrl, attr):
            v = getattr(ctrl, attr)
            ctrl_snap[attr] = None if v is None else np.array(v, copy=True)
    return dict(
        sim_state=np.array(env.get_sim_state(), copy=True),
        timestep=int(getattr(inner, "timestep", 0)),
        done=bool(getattr(inner, "done", False)),
        ctrl_snap=ctrl_snap,
    )


def restore_env(env, snap):
    inner = env.env
    inner.timestep = int(snap["timestep"])
    inner.done = bool(snap["done"])
    obs = env.regenerate_obs_from_state(snap["sim_state"])
    ctrl = inner.robots[0].controller
    if hasattr(ctrl, "update"):
        ctrl.update()
    for attr, v in snap["ctrl_snap"].items():
        setattr(ctrl, attr, None if v is None else np.array(v, copy=True))
    return obs


@torch.inference_mode()
def predict_nominal_action(obs, clean_desc, model, processor, cfg, action_horizon, input_w, input_h, device, seed):
    prompt = native.DEFAULT_PROMPT.format(task=clean_desc)
    cached_context, cached_mask = model._libero_prompt_context_cache[prompt]
    image, proprio, imgs = native._obs_to_model_input(
        obs, cfg=cfg, processor=processor, width=input_w, height=input_h, device=str(device), dtype=model.torch_dtype
    )
    infer_kwargs = dict(
        input_image=image, action_horizon=action_horizon, negative_prompt="", text_cfg_scale=1.0,
        num_inference_steps=10, proprio=proprio, sigma_shift=None, video_sigma_shift=1.0,
        action_sigma_shift=1.0, seed=int(seed), rand_device="cpu", tiled=False,
        context=cached_context.to(device=device, dtype=model.torch_dtype, non_blocking=True),
        context_mask=cached_mask.to(device=device, dtype=torch.bool, non_blocking=True),
        prompt=None, num_video_frames=native._get_num_video_frames(cfg),
    )
    vid_sig = set(native.inspect.signature(model.infer_video).parameters)
    pred = model.infer_video(**{k: v for k, v in infer_kwargs.items() if k in vid_sig}, compile_video_infer=False, decode_video=False)
    act_sig = set(native.inspect.signature(model.infer_action).parameters)
    act_kwargs = {k: v for k, v in infer_kwargs.items() if k in act_sig}
    act_kwargs["num_action_candidates"] = 1
    if "action_infer_mode" in act_sig:
        act_kwargs["action_infer_mode"] = "idm"
    act_pred = model.infer_action_from_video(video_latents=pred["video_latents"], **act_kwargs, compile_action_infer=False)
    action = native._denormalize_action(act_pred["action"], processor)[0]
    action[..., -1] = action[..., -1] * 2 - 1
    action = native.invert_gripper_action(action)
    action[..., -1] = np.sign(action[..., -1])
    return action[:12].astype(np.float32), imgs


def make_8_branches_12(nominal_a, rng):
    """8 counterfactual 12-step action chunks; branches 1-6 perturb prefix a[:10] (matching opt=10!) or full a[:12]."""
    branches = [nominal_a.copy()]
    for axis in (0, 1, 2):
        for sign in (+1.0, -1.0):
            amp = float(rng.uniform(0.20, 0.55))
            b = nominal_a.copy()
            # 50% perturb first 10 steps (exact opt=10 regime), 50% perturb full 12 steps
            end = 10 if rng.random() < 0.5 else 12
            b[:end, axis] = np.clip(b[:end, axis] + sign * amp, -1.0, 1.0)
            branches.append(b)
    b7 = nominal_a.copy()
    d_xyz = rng.uniform(-0.45, 0.45, size=(1, 3))
    d_rot = rng.uniform(-0.25, 0.25, size=(1, 3))
    b7[:, :3] = np.clip(b7[:, :3] + d_xyz, -1.0, 1.0)
    b7[:, 3:6] = np.clip(b7[:, 3:6] + d_rot, -1.0, 1.0)
    if rng.random() < 0.5:
        b7[:, 6] = -b7[:, 6]
    branches.append(b7.astype(np.float32))
    return np.stack(branches, axis=0)  # [8, 12, 7]


@torch.inference_mode()
def encode_state_and_branches_12(ac_ranker, curr_img, f4_list, f8_list, f12_list, device):
    with torch.autocast("cuda", enabled=False):
        x0 = ac_ranker.pixels(curr_img)[None].to(device=device, dtype=torch.bfloat16)
        z0 = ac_ranker.encoder(x0)[0].to(dtype=torch.bfloat16).cpu()
        pairs = []
        for f4, f8, f12 in zip(f4_list, f8_list, f12_list):
            pairs.append([curr_img, f4])
            pairs.append([f4, f8])
            pairs.append([f8, f12])
        outs = []
        for i in range(0, len(pairs), 6):
            sub = pairs[i : i + 6]
            batch = torch.stack([torch.stack([ac_ranker.pixels(f) for f in pr]) for pr in sub]).to(
                device=device, dtype=torch.bfloat16
            )
            reps = ac_ranker.encoder.encode_pair(batch).reshape(len(sub), 576, 1024).to(dtype=torch.bfloat16).cpu()
            outs.append(reps)
        y = torch.cat(outs, dim=0).view(len(f4_list), 3, 576, 1024)  # [8, 3, 576, 1024]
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
    my_tasks = VANILLA_TASKS[SHARD_IDX::NUM_SHARDS]
    train_per_task = int(os.environ.get("CF_TRAIN_PER_TASK", "30"))
    val_per_task = int(os.environ.get("CF_VAL_PER_TASK", "6"))
    rng = np.random.default_rng(20261215 + SHARD_IDX * 97)

    started = time.monotonic()
    total_target = len(my_tasks) * (train_per_task + val_per_task)
    total_done = 0

    for tid, base_name, clean_desc in my_tasks:
        task = suite.get_task(tid)
        init_states = suite.get_task_init_states(tid)
        for split, n_target, init_indices, base_seed in [
            ("train", train_per_task, [0, 1, 2, 3], 101),
            ("val", val_per_task, [4, 5], 201),
        ]:
            shard_path = OUT / "data" / f"{split}_{base_name}.pt"
            if shard_path.exists():
                existing = torch.load(shard_path, map_location="cpu", weights_only=False)
                if len(existing["states"]) >= n_target:
                    total_done += len(existing["states"])
                    continue

            z0_list, y_list, a_list, s_list, meta_list = [], [], [], [], []
            for ep_idx, init_i in enumerate(init_indices):
                if len(z0_list) >= n_target:
                    break
                seed_ep = base_seed + tid * 10 + ep_idx
                env, _ = get_libero_env(task, 256, seed_ep)
                env.seed(seed_ep)
                env.reset()
                obs = env.set_init_state(init_states[init_i])
                for _ in range(30):
                    obs, _, _, _ = env.step(get_libero_dummy_action())

                done = False
                for rp in range(50):
                    if done or len(z0_list) >= n_target:
                        break
                    nom_a, imgs = predict_nominal_action(
                        obs, clean_desc, model, processor, cfg, action_horizon, input_w, input_h, device, seed_ep + rp
                    )
                    if rp >= 1 and (rp % 2 == 1):
                        snap = snapshot_env(env)
                        state8 = ac_adapter.state_from_observation(obs)
                        curr_img = native._agentview_for_jepa(imgs, processor)
                        branches = make_8_branches_12(nom_a, rng)

                        f4_list, f8_list, f12_list, disps = [], [], [], []
                        eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
                        for k in range(8):
                            obs_k = restore_env(env, snap)
                            f4 = f8 = f12 = None
                            for s_idx in range(12):
                                obs_k, _, _, _ = env.step(branches[k, s_idx].tolist())
                                if s_idx == 3:
                                    f4 = native._agentview_for_jepa(get_libero_image(obs_k, image_rotation_degrees=image_rot), processor)
                                elif s_idx == 7:
                                    f8 = native._agentview_for_jepa(get_libero_image(obs_k, image_rotation_degrees=image_rot), processor)
                                elif s_idx == 11:
                                    f12 = native._agentview_for_jepa(get_libero_image(obs_k, image_rotation_degrees=image_rot), processor)
                            disps.append(round(float(np.linalg.norm(np.asarray(obs_k["robot0_eef_pos"]) - eef0) * 1000.0), 2))
                            f4_list.append(f4); f8_list.append(f8); f12_list.append(f12)
                        obs = restore_env(env, snap)
                        z0, y = encode_state_and_branches_12(ac_ranker, curr_img, f4_list, f8_list, f12_list, device)
                        z0_list.append(z0); y_list.append(y)
                        a_list.append(torch.from_numpy(branches)); s_list.append(torch.from_numpy(state8))
                        meta_list.append(dict(task=tid, base_task=base_name, split=split, ep=ep_idx, replan=rp, disps_mm=disps))
                        total_done += 1
                        if total_done in (1, 5) or total_done % 18 == 0:
                            status("COLLECTING", done=total_done, target=total_target, split=split, base_task=base_name, elapsed_s=round(time.monotonic()-started, 1))

                    # Advance env by official replan=10 steps!
                    exec_a = nom_a[:10].copy()
                    if split == "train" and ep_idx >= 2 and rng.random() < 0.25:
                        exec_a[:, :3] = np.clip(exec_a[:, :3] + rng.uniform(-0.20, 0.20, size=(1, 3)), -1.0, 1.0)
                    for s_idx in range(10):
                        obs, _, d, _ = env.step(exec_a[s_idx].tolist())
                        if d:
                            done = True
                            break
                env.close()

            payload = dict(
                z0=torch.stack(z0_list, dim=0),
                y=torch.stack(y_list, dim=0),
                actions=torch.stack(a_list, dim=0),
                states=torch.stack(s_list, dim=0),
                meta=meta_list,
            )
            tmp = shard_path.with_suffix(".pt.tmp")
            torch.save(payload, tmp)
            tmp.replace(shard_path)
            status("SHARD_SAVED", file=shard_path.name, count=len(z0_list), done=total_done, target=total_target)

    status("COLLECT_COMPLETE", total_states=total_done, elapsed_s=round(time.monotonic() - started, 1))
    return None, dict(successes=0, duration=time.monotonic() - started)


if __name__ == "__main__":
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        native.VJEPA2ACRanker = ARRanker
        native.LiberoACAdapter = RawAdapter
        native._resolve_eval_device = lambda cfg: "cpu"
        native._evaluation_task_keys = lambda cfg: [("libero_10", 2409)]
        native._preencode_prompt_contexts = load_cached_t5
        native._run_task_to_file = run_collect
        with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
            cfg = compose(config_name="sim_libero", overrides=sys.argv[1:])
        status("CPU_LOADING")
        native.eval_single_process.__wrapped__(cfg)
    except BaseException:
        save_json(f"logs/collect_failure_s{SHARD_IDX}.json", dict(traceback=traceback.format_exc(), time=time.strftime("%F %T")))
        status("COLLECT_FAILED")
        raise
