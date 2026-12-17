import os
if os.environ.get("FW_ASSETS") == "plus":
    from wand.api import library as _wand_library  # noqa: F401

import sys, json, re, time, random, hashlib, argparse, functools
from pathlib import Path

FW_REPO = Path("/data/pxchen/gate0_repos/FasterWAM")
sys.path.insert(0, str(FW_REPO / "src"))
sys.path.insert(0, str(FW_REPO))
sys.path.insert(0, str(FW_REPO / "experiments/libero"))

import numpy as np
import torch
from PIL import Image, ImageDraw
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from omegaconf import OmegaConf
from fasterwam.utils.pytorch_utils import set_global_seed
from fasterwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fasterwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fasterwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from experiments.libero import eval_libero_single as native
from experiments.libero.libero_utils import get_libero_dummy_action, get_libero_env, get_libero_image
from libero.libero import benchmark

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
    "robotinit45": Path("/data/pxchen/PACT-WAM/evaluate_results/probe_robotinit45_20261216/manifest_strat_robotinit45.json"),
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


def save_strip(pred_frames, exec_frames, out_path: Path, title: str):
    # pred_frames & exec_frames: lists of RGB uint8 arrays (224, 448, 3)
    k = min(len(pred_frames), len(exec_frames), 5)
    h, w = pred_frames[0].shape[:2]
    pad = 4
    hdr = 22
    canvas = Image.new("RGB", (k * (w + pad), 2 * h + hdr + pad), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 3), title, fill=(255, 255, 255))
    for col in range(k):
        pf = np.asarray(pred_frames[col], dtype=np.uint8)
        ef = np.asarray(exec_frames[col], dtype=np.uint8)
        canvas.paste(Image.fromarray(pf), (col * (w + pad), hdr))
        canvas.paste(Image.fromarray(ef), (col * (w + pad), hdr + h + pad))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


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
    # Move ONLY text_encoder to GPU to encode all unique prompts (~11.4 GiB peak), then offload & move model to GPU!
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
    # Move everything except text_encoder to GPU
    for name, mod in model.named_children():
        if name != "text_encoder":
            mod.to("cuda")
    torch.cuda.empty_cache()
    print("PREENCODE_DONE", json.dumps(mem_stats()), flush=True)
    return cache


@torch.no_grad()
def run_episode(cfg, model, processor, prompt_cache, suite, case, args, diag_dir=None):
    tid = int(case["task"])
    task = suite.get_task(tid)
    desc = re.sub(r"\s+(?:light|table|tb)\s+\d+\s*$", "", task.language.strip(), flags=re.I)
    assert task.name.startswith(case["base_task"]), (tid, task.name, case["base_task"])

    seed_all(SEED)
    t_ep = time.perf_counter()
    env, _ = get_libero_env(task, 256, SEED)
    replan_steps = args.replan
    action_horizon = 32
    num_video_frames = 9
    ctx_cpu, mask_cpu = prompt_cache[desc]
    ctx_gpu = ctx_cpu.to("cuda", dtype=torch.bfloat16)
    mask_gpu = mask_cpu.to("cuda", dtype=torch.bool)

    try:
        env.seed(SEED)
        env.reset()
        obs = env.set_init_state(suite.get_task_init_states(tid)[0])
        for _ in range(WAIT):
            obs, _, _, _ = env.step(get_libero_dummy_action())

        steps = replans = 0
        infer_times = []
        done = False
        action_digest = hashlib.sha256()
        saved_diag = []

        while steps < STOP and not done:
            input_image, proprio, imgs = native._obs_to_model_input(
                obs, cfg=cfg, processor=processor, width=448, height=224, device="cuda", dtype=model.torch_dtype
            )

            kw = dict(
                prompt=None,
                context=ctx_gpu,
                context_mask=mask_gpu,
                input_image=input_image,
                action_horizon=action_horizon,
                num_video_frames=num_video_frames,
                proprio=proprio,
                num_inference_steps=args.infer_steps,
                seed=SEED,
                rand_device="cpu",
                tiled=False,
            )
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred_vid = None
            if args.mode == "joint":
                pred = model.infer_joint(**kw)
                pred_vid = [np.asarray(f, dtype=np.uint8) for f in pred["video"]]
            else:
                pred = model.infer_action_one_pass_future_cache(**kw)
            torch.cuda.synchronize()
            infer_times.append(time.perf_counter() - t0)

            action = native._denormalize_action(pred["action"], processor)[0]
            action[..., -1] = action[..., -1] * 2 - 1
            action = native.invert_gripper_action(action)
            action[..., -1] = np.sign(action[..., -1])
            exec_a = action[:replan_steps].astype(np.float32)
            action_digest.update(exec_a.tobytes())

            # Optionally save diag snapshot inputs (very cheap) for failed episodes
            want_snap = (args.diagnose or args.diag_on_fail) and diag_dir is not None and (replans in (4, 12, 20, 30, 40, 50))
            if want_snap:
                f0_now = native._frame_to_rgb_array(imgs)
                if f0_now.shape[:2] != (224, 448):
                    f0_now = np.asarray(Image.fromarray(f0_now).resize((448, 224)), dtype=np.uint8)
                exec_snaps = [f0_now]
                kw_snap = dict(
                    input_image=input_image.detach().cpu(),
                    proprio=None if proprio is None else proprio.detach().cpu(),
                )
            else:
                exec_snaps = None

            for j, act in enumerate(exec_a[:STOP - steps]):
                obs, _, done, _ = env.step(act.tolist())
                steps += 1
                if want_snap and ((j + 1) % 4 == 0):
                    _, _, imgs_j = native._obs_to_model_input(
                        obs, cfg=cfg, processor=processor, width=448, height=224, device="cuda", dtype=model.torch_dtype
                    )
                    fj = native._frame_to_rgb_array(imgs_j)
                    if fj.shape[:2] != (224, 448):
                        fj = np.asarray(Image.fromarray(fj).resize((448, 224)), dtype=np.uint8)
                    exec_snaps.append(fj)
                if done:
                    break

            if want_snap:
                if args.diagnose:
                    if pred_vid is None:
                        pred_j = model.infer_joint(**kw)
                        pred_vid = [np.asarray(f, dtype=np.uint8) for f in pred_j["video"]]
                    save_strip(pred_vid, exec_snaps, diag_dir / f"task{tid}_rp{replans:02d}_st{steps:03d}.png", f"task{tid} rp={replans} st={steps} mode={args.mode}")
                elif args.diag_on_fail:
                    saved_diag.append((replans, steps, pred_vid, exec_snaps, kw_snap))

            replans += 1

        if args.diag_on_fail and (not done) and diag_dir is not None and saved_diag:
            for rp_i, st_i, pvid, esnaps, kws in saved_diag:
                if pvid is None:
                    pred_j = model.infer_joint(
                        prompt=None, context=ctx_gpu, context_mask=mask_gpu,
                        input_image=kws["input_image"].to("cuda"),
                        action_horizon=action_horizon, num_video_frames=num_video_frames,
                        proprio=None if kws["proprio"] is None else kws["proprio"].to("cuda"),
                        num_inference_steps=args.infer_steps, seed=SEED, rand_device="cpu", tiled=False,
                    )
                    pvid = [np.asarray(f, dtype=np.uint8) for f in pred_j["video"]]
                save_strip(pvid, esnaps, diag_dir / f"fail_task{tid}_rp{rp_i:02d}_st{st_i:03d}.png", f"FAIL task{tid} rp={rp_i} st={st_i} mode={args.mode}")

        return {
            "task": tid,
            "base_task": case["base_task"],
            "language": desc,
            "seed": SEED,
            "mode": args.mode,
            "replan_steps": replan_steps,
            "success": bool(done),
            "steps": steps,
            "replans": replans,
            "mean_infer_ms": round(float(np.mean(infer_times) * 1000.0), 1) if infer_times else None,
            "wall_s": round(time.perf_counter() - t_ep, 2),
            "action_sha256": action_digest.hexdigest(),
        }
    finally:
        env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["smoke", "id10", "light45", "bg45", "bg289", "light274", "robotinit45"])
    ap.add_argument("--mode", choices=["one_pass", "joint"], default="one_pass")
    ap.add_argument("--replan", type=int, default=8)
    ap.add_argument("--infer-steps", type=int, default=10)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--diagnose", action="store_true")
    ap.add_argument("--diag-on-fail", action="store_true")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    tag = args.tag or f"{args.group}_{args.mode}_rp{args.replan}"
    out_dir = OUT_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    suite = benchmark.get_benchmark_dict()["libero_10"]()
    all_cases = load_cases(args.group)
    cases = all_cases[args.shard_idx::args.num_shards]
    cfg, model, processor = build_model()
    prompt_cache = preencode_prompts(model, suite, cases)

    rows = []
    for idx, case in enumerate(cases):
        tid = int(case["task"])
        pt_file = out_dir / "per_task" / f"task{tid}_seed{SEED}.json"
        if pt_file.exists() and not args.diagnose:
            rows.append(json.loads(pt_file.read_text()))
            continue
        print(f"START {tag} [{idx+1}/{len(cases)}] tid={tid}", flush=True)
        row = run_episode(cfg, model, processor, prompt_cache, suite, case, args, diag_dir=(out_dir / "diag_strips"))
        atomic_json(pt_file, row)
        rows.append(row)
        n_ok = sum(r["success"] for r in rows)
        sr = n_ok / len(rows)
        r_ok, r_st, r_rp, r_inf, r_w = row["success"], row["steps"], row["replans"], row["mean_infer_ms"], row["wall_s"]
        print(
            f"DONE {tag} [{len(rows)}/{len(cases)}] tid={tid} ok={r_ok} st={r_st} rp={r_rp} "
            f"inf={r_inf}ms wall={r_w}s cum_sr={n_ok}/{len(rows)} ({sr*100:.1f}%)",
            flush=True,
        )
        summary = {
            "tag": tag,
            "group": args.group,
            "mode": args.mode,
            "replan_steps": args.replan,
            "completed": len(rows),
            "total": len(cases),
            "successes": n_ok,
            "sr": round(sr, 4),
            "avg_wall_s": round(float(np.mean([r["wall_s"] for r in rows])), 2),
            "mean_infer_ms": round(float(np.mean([r["mean_infer_ms"] for r in rows if r["mean_infer_ms"]])), 1),
            "failed_tasks": [r["task"] for r in rows if not r["success"]],
            **mem_stats(),
        }
        sum_name = f"summary_shard{args.shard_idx}.json" if args.num_shards > 1 else "summary.json"
        atomic_json(out_dir / sum_name, summary)

    print("ALL_DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
