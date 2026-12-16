import ctypes, glob, json, os, sys, time, traceback
from pathlib import Path

os.environ["MAGICK_HOME"] = "/data/pxchen/envs/jepa-wam"
for p in sorted(glob.glob("/data/pxchen/envs/jepa-wam/lib/libMagickWand*.so*")):
    try:
        ctypes.CDLL(p)
        break
    except OSError:
        pass
import wand.api  # noqa: F401

import numpy as np
from PIL import Image
import torch
_orig_torch_load = torch.load
def _compat_torch_load(*a, **kw):
    kw.setdefault("weights_only", False)
    return _orig_torch_load(*a, **kw)
torch.load = _compat_torch_load
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

FASTERWAM_ROOT = Path("/data/pxchen/gate0_repos/FasterWAM")
PACT_ROOT = Path("/data/pxchen/PACT-WAM")
SANDBOX = Path("/data/pxchen/fasterwam_sandbox")
OUT = Path(os.environ["CF_OUTPUT"])

sys.path.insert(0, str(FASTERWAM_ROOT))
sys.path.insert(0, str(PACT_ROOT / "scripts"))
sys.path.insert(0, str(PACT_ROOT / "artifacts/predictor2.1ac1009"))

from fasterwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fasterwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fasterwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from experiments.libero import eval_libero_single as native
from experiments.libero.libero_utils import get_libero_dummy_action, get_libero_env, quat2axisangle
from libero.libero import benchmark
from fastwam_ar2_eval import ARRanker

CKPT = str(SANDBOX / "checkpoints/libero/step_021700.pt")
STATS = str(SANDBOX / "checkpoints/libero/dataset_stats.json")
AR2_CKPT = str(PACT_ROOT / "artifacts/ar2_counterfactual_20261123/ar2_cf_best.pt")

def save_json(name, val):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(val, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(p)

def status(stage, **kw):
    val = dict(stage=stage, pid=os.getpid(), time=time.strftime("%F %T"), **kw)
    save_json("status.json", val)
    print("FW_CF_STATUS", json.dumps(val, ensure_ascii=False), flush=True)

def gpu_mem():
    mib = 2 ** 20
    return dict(
        alloc_mib=round(torch.cuda.memory_allocated() / mib, 1),
        peak_mib=round(torch.cuda.max_memory_allocated() / mib, 1),
    )

def state8_from_obs(obs):
    return np.concatenate((
        obs["robot0_eef_pos"],
        quat2axisangle(obs["robot0_eef_quat"].copy()),
        obs["robot0_gripper_qpos"],
    )).astype(np.float32)

def denorm_to_env_action(norm_a, processor):
    action = native._denormalize_action(norm_a, processor)
    if action.ndim == 2:
        action = action[None]
    action = action.copy()
    action[..., -1] = action[..., -1] * 2 - 1
    action = native.invert_gripper_action(action)
    action[..., -1] = np.sign(action[..., -1])
    return action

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

def agentview_224(obs):
    imgs = native.get_libero_image(obs)
    return Image.fromarray(native._center_crop_resize(imgs["image"], width=224, height=224))

def make_8_branches(nominal_a, rng):
    branches = [nominal_a.copy()]
    for axis in (0, 1, 2):
        for sign in (+1.0, -1.0):
            amp = float(rng.uniform(0.20, 0.55))
            b = nominal_a.copy()
            b[:, axis] = np.clip(b[:, axis] + sign * amp, -1.0, 1.0)
            branches.append(b)
    b7 = nominal_a.copy()
    d_xyz = rng.uniform(-0.45, 0.45, size=(1, 3))
    d_rot = rng.uniform(-0.25, 0.25, size=(1, 3))
    b7[:, :3] = np.clip(b7[:, :3] + d_xyz, -1.0, 1.0)
    b7[:, 3:6] = np.clip(b7[:, 3:6] + d_rot, -1.0, 1.0)
    if rng.random() < 0.5:
        b7[:, 6] = -b7[:, 6]
    branches.append(b7.astype(np.float32))
    return np.stack(branches, axis=0)

@torch.inference_mode()
def encode_state_and_branches(ac_ranker, curr_img, f4_list, f8_list, device):
    with torch.autocast("cuda", enabled=False):
        x0 = ac_ranker.pixels(curr_img)[None].to(device=device, dtype=torch.bfloat16)
        z0 = ac_ranker.encoder(x0)[0].to(dtype=torch.bfloat16).cpu()
        pairs = []
        for f4, f8 in zip(f4_list, f8_list):
            pairs.append([curr_img, f4])
            pairs.append([f4, f8])
        outs = []
        for i in range(0, len(pairs), 4):
            sub = pairs[i : i + 4]
            batch = torch.stack([torch.stack([ac_ranker.pixels(f) for f in pr]) for pr in sub]).to(
                device=device, dtype=torch.bfloat16
            )
            reps = ac_ranker.encoder.encode_pair(batch).reshape(len(sub), 576, 1024).to(dtype=torch.bfloat16).cpu()
            outs.append(reps)
        y = torch.cat(outs, dim=0).view(len(f4_list), 2, 576, 1024)
    return z0, y

def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    status("COLLECT_LOADING")

    with initialize_config_dir(version_base="1.3", config_dir=str(FASTERWAM_ROOT / "configs")):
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

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    tasks = [(tid, suite.get_task(tid).name, suite.get_task(tid).language.strip()) for tid in range(suite.n_tasks)]

    prompt_cache = {}
    if hasattr(model, "text_encoder") and model.text_encoder is not None:
        model.text_encoder.to("cuda")
    model.device = "cuda"
    with torch.no_grad():
        for _, _, desc in tasks:
            if desc not in prompt_cache:
                pr = DEFAULT_PROMPT.format(task=desc)
                ctx, msk = model.encode_prompt(pr)
                prompt_cache[desc] = (ctx.detach().cpu(), msk.detach().cpu())
    if hasattr(model, "text_encoder") and model.text_encoder is not None:
        model.text_encoder.to("cpu")
        model.text_encoder = None
    torch.cuda.empty_cache()
    for name, mod in model.named_children():
        if name != "text_encoder":
            mod.to("cuda")
    torch.cuda.empty_cache()

    ac_ranker = ARRanker(AR2_CKPT, device="cpu", dtype=torch.float32)
    ac_ranker.predictor = None
    ac_ranker.encoder.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    torch.cuda.synchronize()
    status("COLLECT_READY", tasks=len(tasks), **gpu_mem())

    train_per_task = int(os.environ.get("CF_TRAIN_PER_TASK", "30"))
    val_per_task = int(os.environ.get("CF_VAL_PER_TASK", "6"))
    rng = np.random.default_rng(20261214)

    manifest_rows = []
    started = time.monotonic()
    total_target = len(tasks) * (train_per_task + val_per_task)
    total_done = 0

    for tid, base_name, clean_desc in tasks:
        task = suite.get_task(tid)
        init_states = suite.get_task_init_states(tid)
        ctx_gpu = prompt_cache[clean_desc][0].to(device, dtype=model.torch_dtype)
        mask_gpu = prompt_cache[clean_desc][1].to(device, dtype=torch.bool)

        for split, n_target, init_indices, base_seed in [
            ("train", train_per_task, [0, 1, 2, 3], 101),
            ("val", val_per_task, [4, 5], 201),
        ]:
            shard_path = OUT / "data" / f"{split}_{base_name}.pt"
            if shard_path.exists():
                existing = torch.load(shard_path, map_location="cpu", weights_only=False)
                n_have = len(existing["states"])
                if n_have >= n_target:
                    total_done += n_have
                    manifest_rows.append(dict(split=split, task=tid, base_task=base_name, file=str(shard_path), count=n_have))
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
                for rp in range(55):
                    if done or len(z0_list) >= n_target:
                        break
                    input_image, proprio, imgs = native._obs_to_model_input(
                        obs, cfg=cfg, processor=processor, width=448, height=224, device="cuda", dtype=model.torch_dtype
                    )
                    with torch.no_grad():
                        pred = model.infer_joint(
                            prompt=None, context=ctx_gpu, context_mask=mask_gpu,
                            input_image=input_image, action_horizon=32, num_video_frames=9,
                            proprio=proprio, num_inference_steps=10, seed=seed_ep + rp,
                            rand_device="cpu", tiled=False,
                        )
                    norm_a0 = pred["action"].detach().cpu().float()
                    if norm_a0.ndim == 2:
                        norm_a0 = norm_a0[None]
                    nom_a = denorm_to_env_action(norm_a0, processor)[0][:8].astype(np.float32)

                    if rp >= 1 and (rp % 2 == 1):
                        snap = snapshot_env(env)
                        state8 = state8_from_obs(obs)
                        curr_img = Image.fromarray(native._center_crop_resize(imgs["image"], width=224, height=224))
                        branches = make_8_branches(nom_a, rng)

                        f4_list, f8_list, disps = [], [], []
                        eef0 = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
                        for k in range(8):
                            obs_k = restore_env(env, snap)
                            f4 = f8 = None
                            for s_idx in range(8):
                                obs_k, _, _, _ = env.step(branches[k, s_idx].tolist())
                                if s_idx == 3:
                                    f4 = agentview_224(obs_k)
                                if s_idx == 7:
                                    f8 = agentview_224(obs_k)
                            disps.append(round(float(np.linalg.norm(np.asarray(obs_k["robot0_eef_pos"]) - eef0) * 1000.0), 2))
                            f4_list.append(f4)
                            f8_list.append(f8)
                        obs = restore_env(env, snap)
                        z0, y = encode_state_and_branches(ac_ranker, curr_img, f4_list, f8_list, device)
                        z0_list.append(z0)
                        y_list.append(y)
                        a_list.append(torch.from_numpy(branches))
                        s_list.append(torch.from_numpy(state8))
                        meta_list.append(dict(task=tid, base_task=base_name, split=split, ep=ep_idx, replan=rp, disps_mm=disps))
                        total_done += 1
                        if total_done in (1, 2, 5) or total_done % 15 == 0:
                            status(
                                "COLLECTING",
                                completed_states=total_done,
                                total_states=total_target,
                                split=split,
                                base_task=base_name,
                                last_disps_mm=disps,
                                elapsed_s=round(time.monotonic() - started, 1),
                                **gpu_mem(),
                            )

                    exec_a = nom_a.copy()
                    if split == "train" and ep_idx >= 2 and rng.random() < 0.25:
                        exec_a[:, :3] = np.clip(exec_a[:, :3] + rng.uniform(-0.20, 0.20, size=(1, 3)), -1.0, 1.0)
                    for s_idx in range(8):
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
            manifest_rows.append(dict(split=split, task=tid, base_task=base_name, file=str(shard_path), count=len(z0_list)))
            save_json("data/index.json", dict(
                completed_states=total_done,
                total_target=total_target,
                elapsed_s=round(time.monotonic() - started, 1),
                shards=manifest_rows,
            ))

    status("COLLECT_COMPLETE", total_states=total_done, elapsed_s=round(time.monotonic() - started, 1), **gpu_mem())

if __name__ == "__main__":
    try:
        main()
    except BaseException:
        save_json("collect_failure.json", dict(traceback=traceback.format_exc(), time=time.strftime("%F %T")))
        status("COLLECT_FAILED")
        raise
