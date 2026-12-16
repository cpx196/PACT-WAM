"""Stage 4 (2-GPU DDP): Counterfactual fine-tuning of ARPredictor16 (2x8 = 16 step, action_shift=1).

Exact mathematical equivalence to 1-GPU train_cf_16step.py:
  - Rank 0: CF state #1 (8 branches) + 4 aligned demo windows
  - Rank 1: CF state #2 (8 branches) + 4 aligned demo windows
  - DDP averages gradients across 2 ranks:
      0.5 * (grad(CF1) + 0.5*grad(demo4_a)) + 0.5 * (grad(CF2) + 0.5*grad(demo4_b))
    = 0.5 * grad(CF1) + 0.5 * grad(CF2) + 0.5 * grad(demo8)
"""
import argparse, json, math, os, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from scipy.stats import spearmanr

ROOT = Path("/data/pxchen/PACT-WAM")
CF_DIR = Path("/data/pxchen/PACT-WAM/artifacts/ar2_16step_counterfactual_20261204")
CACHE16 = ROOT / "artifacts/fastwam_predictor21_ar2_16step_stride20_20261204"
DDP16 = ROOT / "artifacts/fastwam_predictor21_ar2_16step_full10_2gpu_20261204"
sys.path[:0] = [str(DDP16), str(CACHE16), str(ROOT / "artifacts/predictor2.1ac1009"), "/data/pxchen/vjepa2"]

from prepare_fastwam_ar2_16step import ARPredictor16
from train_ar2_16step_ddp import AR2Rollout16, CacheWindows16
from vectorized_ac_attention import enable_vectorized


def save_json(path, obj):
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(p)


def fg_motion_weights(z, y, alpha=4.0, max_rel=5.0):
    motion = (y - z.unsqueeze(1)).abs().mean(dim=-1)
    rel = motion / motion.mean(dim=-1, keepdim=True).clamp_min(1e-6)
    w = 1.0 + alpha * rel.clamp(max=max_rel)
    return w / w.mean(dim=-1, keepdim=True).clamp_min(1e-6)


def load_cf_split(split):
    idx = json.loads((CF_DIR / "data/index.json").read_text())
    z0s, ys, acts, sts = [], [], [], []
    for sh in idx["shards"]:
        if sh["split"] != split:
            continue
        d = torch.load(sh["file"], map_location="cpu", weights_only=False)
        assert d["actions"].shape[1:] == (8, 16, 7), d["actions"].shape
        z0s.append(d["z0"]); ys.append(d["y"]); acts.append(d["actions"]); sts.append(d["states"])
    return dict(
        z0=torch.cat(z0s, dim=0),
        y=torch.cat(ys, dim=0),
        actions=torch.cat(acts, dim=0),
        states=torch.cat(sts, dim=0),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--base-ckpt", type=str, default=str(DDP16 / "best.pt"))
    ap.add_argument("--out-dir", type=str, default=str(CF_DIR / "train_cf16_2gpu"))
    opts = ap.parse_args()

    os.environ["CHECKPOINT_MODE"] = "nonreentrant"
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=device)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert world_size == 2, f"Expected 2 GPUs, got {world_size}"

    out = Path(opts.out_dir)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    if (out / "train_summary.json").exists():
        if rank == 0:
            print("CF16_DDP_ALREADY_COMPLETE", flush=True)
        dist.destroy_process_group()
        return

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    torch.manual_seed(7)
    np.random.seed(7)
    torch.cuda.reset_peak_memory_stats(device)

    cf_train = load_cf_split("train")
    cf_val = load_cf_split("val") if rank == 0 else None
    assert cf_train["z0"].shape[0] == 300

    rows = json.loads((CACHE16 / "index.json").read_text())
    demo_train = CacheWindows16([r for r in rows if r["split"] == "train"])
    assert len(demo_train) == 31495

    stats_raw = json.loads((CACHE16 / "train_only_stats.json").read_text())
    assert stats_raw.get("action_shift") == 1, "Expected action_shift=1 stats"
    am = torch.tensor(stats_raw["action"]["mean"], device=device, dtype=torch.float32)
    asd = torch.tensor(stats_raw["action"]["std"], device=device, dtype=torch.float32).clamp_min(1e-6)
    sm = torch.tensor(stats_raw["state"]["mean"], device=device, dtype=torch.float32)
    ssd = torch.tensor(stats_raw["state"]["std"], device=device, dtype=torch.float32).clamp_min(1e-6)

    ck = torch.load(opts.base_ckpt, map_location="cpu", weights_only=False)
    pred_model = ARPredictor16().to(device)
    pred_model.load_state_dict(ck["model"], strict=True)
    if hasattr(pred_model.backbone, "extrinsics_encoder") and pred_model.backbone.extrinsics_encoder is not None:
        pred_model.backbone.extrinsics_encoder.requires_grad_(False)
    enable_vectorized(pred_model)
    base_step = int(ck.get("step", -1))
    del ck

    rollout = AR2Rollout16(pred_model)
    ddp_model = DDP(rollout, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    optimizer = torch.optim.AdamW([p for p in ddp_model.parameters() if p.requires_grad], lr=opts.lr, weight_decay=0.04)

    pair_i, pair_j = torch.triu_indices(8, 8, offset=1, device=device)

    def norm_inputs(z, a, s):
        return z.float(), (a.float() - am) / asd, (s.float() - sm) / ssd

    @torch.no_grad()
    def evaluate():
        if rank != 0:
            dist.barrier()
            return None
        pred_model.eval()
        cos_t1, cos_t2, nr_t1, nr_t2, rel_t1, rel_t2 = [], [], [], [], [], []
        rhos, top1s, best_ranks = [], [], []
        n_val = cf_val["z0"].shape[0]
        for idx in range(n_val):
            z = cf_val["z0"][idx].unsqueeze(0).expand(8, -1, -1).to(device)
            y = cf_val["y"][idx].float().to(device)
            a = cf_val["actions"][idx].to(device)
            s = cf_val["states"][idx].unsqueeze(0).expand(8, -1).to(device)
            zn, an, sn = norm_inputs(z, a, s)
            with torch.autocast("cuda", enabled=False):
                p1 = pred_model(zn, an[:, :8], sn, 0)
                p2 = pred_model(p1, an[:, 8:16], sn, 1)
                p = torch.stack((p1, p2), dim=1).float()

            dp = (p[pair_i] - p[pair_j]).flatten(2)
            dy = (y[pair_i] - y[pair_j]).flatten(2)
            dy_norm_raw = dy.norm(dim=-1)
            dy_norm = dy_norm_raw.clamp_min(1e-6)
            dp_norm = dp.norm(dim=-1)
            c = F.cosine_similarity(dp, dy, dim=-1)
            nr = dp_norm / dy_norm
            re_ = (dp - dy).norm(dim=-1) / dy_norm
            m1 = (dy_norm_raw[:, 0] > 1.0).cpu()
            m2 = (dy_norm_raw[:, 1] > 1.0).cpu()
            cos_t1.extend(c[:, 0].cpu()[m1].tolist()); cos_t2.extend(c[:, 1].cpu()[m2].tolist())
            nr_t1.extend(nr[:, 0].cpu()[m1].tolist()); nr_t2.extend(nr[:, 1].cpu()[m2].tolist())
            rel_t1.extend(re_[:, 0].cpu()[m1].tolist()); rel_t2.extend(re_[:, 1].cpu()[m2].tolist())

            for tgt_k in range(8):
                yt = y[tgt_k].unsqueeze(0)
                pred_d = (p - yt).abs().mean(dim=(1, 2, 3)).cpu().numpy()
                true_d = (y - yt).abs().mean(dim=(1, 2, 3)).cpu().numpy()
                rho = spearmanr(pred_d, true_d).statistic
                if np.isfinite(rho):
                    rhos.append(float(rho))
                order = np.argsort(pred_d)
                top1s.append(float(order[0] == tgt_k))
                best_ranks.append(float(np.where(order == tgt_k)[0][0] + 1))

        pred_model.train()
        dist.barrier()
        return dict(
            cf_val_states=n_val,
            cf_pair_cos_med=[round(float(np.median(cos_t1)), 4), round(float(np.median(cos_t2)), 4)],
            cf_pair_norm_ratio_med=[round(float(np.median(nr_t1)), 4), round(float(np.median(nr_t2)), 4)],
            cf_pair_rel_err_med=[round(float(np.median(rel_t1)), 4), round(float(np.median(rel_t2)), 4)],
            cf_8way_spearman=round(float(np.mean(rhos)), 4),
            cf_8way_top1_acc=round(float(np.mean(top1s)), 4),
            cf_8way_mean_true_rank=round(float(np.mean(best_ranks)), 2),
        )

    # Pre-generate exact global deterministic schedule (shared by both ranks)
    rng = np.random.default_rng(7)
    n_cf_train = cf_train["z0"].shape[0]
    n_demo_train = len(demo_train)
    schedule = []
    for _ in range(opts.steps):
        cf_ids = rng.choice(n_cf_train, size=2, replace=False).tolist()
        d_ids = rng.choice(n_demo_train, size=8, replace=False).tolist()
        schedule.append((cf_ids, d_ids))

    # Optional resume from latest_ddp.pt
    start_step = 0
    best_score = -1e9
    best_step = 0
    history = []
    latest_p = out / "latest_ddp.pt"
    if latest_p.exists():
        ck_r = torch.load(latest_p, map_location="cpu", weights_only=False)
        pred_model.load_state_dict(ck_r["model"], strict=True)
        optimizer.load_state_dict(ck_r["optimizer"])
        start_step = int(ck_r["step"])
        best_score = float(ck_r.get("best_score", -1e9))
        best_step = int(ck_r.get("best_step", 0))
        if rank == 0 and (out / "train_history.json").exists():
            history = json.loads((out / "train_history.json").read_text())
            print(f"CF16_DDP_RESUMED start_step={start_step} best_step={best_step}", flush=True)
        dist.barrier()

    base_ev = evaluate() if start_step == 0 else (history[0] if (rank == 0 and history) else None)
    if rank == 0 and start_step == 0:
        history.append(dict(step=0, base_step=base_step, **base_ev))
        save_json(out / "train_history.json", history)
        print("CF16_DDP_EVAL step=0", json.dumps(base_ev), flush=True)

    started = time.monotonic()
    for step in range(start_step + 1, opts.steps + 1):
        t0 = time.perf_counter()
        if step <= 80:
            lr_cur = opts.lr * (step / 80.0)
        else:
            prog = (step - 80) / max(1, opts.steps - 80)
            lr_cur = opts.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_cur

        ddp_model.train()
        optimizer.zero_grad(set_to_none=True)

        cf_ids, d_ids = schedule[step - 1]
        cid = cf_ids[rank]
        my_d_ids = d_ids[:4] if rank == 0 else d_ids[4:]

        # Micro-batch 1 (no_sync): 1 CF state x 8 branches per rank (unscaled -> DDP 0.5 average matches 1-GPU 0.5 weight!)
        z = cf_train["z0"][cid].unsqueeze(0).expand(8, -1, -1).to(device)
        y = cf_train["y"][cid].float().to(device)
        a = cf_train["actions"][cid].to(device)
        s = cf_train["states"][cid].unsqueeze(0).expand(8, -1).to(device)
        zn, an, sn = norm_inputs(z, a, s)
        with ddp_model.no_sync():
            p = ddp_model(zn, an, sn)
            w_fg = fg_motion_weights(z.float(), y)
            l_state = ((p - y).abs().mean(dim=-1) * w_fg).mean()
            dp = p[pair_i] - p[pair_j]
            dy = y[pair_i] - y[pair_j]
            l_diff_l1 = (dp - dy).abs().mean()
            dp_f = dp.flatten(2)
            dy_f = dy.flatten(2)
            dy_norm = dy_f.norm(dim=-1)
            # Only compute cosine loss on active pairs (skip identical step-1 half-only pairs where dp==0 & dy==0)
            active = dy_norm > 1.0
            if active.any():
                dp_a = dp_f[active]
                dy_a = dy_f[active]
                dp_n = (dp_a.square().sum(dim=-1) + 1e-2).sqrt()
                dy_n = dy_a.norm(dim=-1).clamp_min(1e-2)
                cos_val = (dp_a * dy_a).sum(dim=-1) / (dp_n * dy_n)
                l_diff_cos = (1.0 - cos_val).mean()
            else:
                l_diff_cos = dp.sum() * 0.0
            loss_cf = 0.5 * l_state + 2.5 * l_diff_l1 + 0.5 * l_diff_cos
            assert torch.isfinite(loss_cf), f"Non-finite loss_cf at step {step}"
            loss_cf.backward()

        # Micro-batch 2 (synced all-reduce): 4 aligned demo samples per rank (0.5 weight -> DDP avg matches 1-GPU 0.5*demo8!)
        samples = [demo_train[int(j)] for j in my_d_ids]
        zd = torch.stack([x["z"] for x in samples]).to(device)
        ad = torch.stack([x["a"] for x in samples]).to(device)
        sd = torch.stack([x["s"] for x in samples]).to(device)
        yd = torch.stack([x["y"] for x in samples]).float().to(device)
        zdn, adn, sdn = norm_inputs(zd, ad, sd)
        pd = ddp_model(zdn, adn, sdn)
        wd = fg_motion_weights(zd, yd)
        loss_demo = 0.5 * ((pd - yd).abs().mean(dim=-1) * wd).mean()
        assert torch.isfinite(loss_demo), f"Non-finite loss_demo at step {step}"
        loss_demo.backward()

        gnorm = float(torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0, error_if_nonfinite=True))
        optimizer.step()

        with torch.no_grad():
            st_t = torch.stack([loss_cf.detach(), loss_demo.detach()])
            dist.all_reduce(st_t, op=dist.ReduceOp.AVG)

        if rank == 0 and (step in (1, 2, 5) or step % 25 == 0 or step == opts.steps):
            elapsed = time.monotonic() - started
            done = step - start_step
            avg_s = elapsed / max(done, 1)
            st = dict(
                stage="TRAINING",
                step=step,
                total=opts.steps,
                lr=round(lr_cur, 7),
                loss_cf=round(float(st_t[0]), 5),
                loss_demo=round(float(st_t[1]), 5),
                gnorm=round(gnorm, 4),
                avg_step_s=round(avg_s, 3),
                eta_s=round(avg_s * (opts.steps - step), 1),
                peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
                elapsed_s=round(elapsed, 1),
                time=time.strftime("%F %T"),
            )
            save_json(out / "status.json", st)
            print("CF16_DDP_STATUS", json.dumps(st), flush=True)

        if step % 250 == 0 or step == opts.steps:
            ev = evaluate()
            if rank == 0:
                history.append(dict(step=step, elapsed_s=round(time.monotonic() - started, 1), **ev))
                save_json(out / "train_history.json", history)
                print(f"CF16_DDP_EVAL step={step}", json.dumps(ev), flush=True)
                score = ev["cf_pair_cos_med"][0] + ev["cf_pair_cos_med"][1] + ev["cf_8way_top1_acc"] + ev["cf_8way_spearman"]
                if score > best_score:
                    best_score = score
                    best_step = step
                    btmp = out / "ar2_16step_cf_best.pt.tmp"
                    torch.save(dict(
                        model={k: v.cpu() for k, v in pred_model.state_dict().items()},
                        step=step,
                        base_step=base_step,
                        base_ckpt=opts.base_ckpt,
                        action_steps=16,
                        action_shift=1,
                        eval=ev,
                    ), btmp)
                    btmp.replace(out / "ar2_16step_cf_best.pt")
                    print(f"CF16_DDP_NEW_BEST step={step} score={best_score:.4f}", flush=True)
                ltmp = out / "latest_ddp.pt.tmp"
                torch.save(dict(
                    model={k: v.cpu() for k, v in pred_model.state_dict().items()},
                    optimizer=optimizer.state_dict(),
                    step=step,
                    best_score=best_score,
                    best_step=best_step,
                ), ltmp)
                ltmp.replace(out / "latest_ddp.pt")
            dist.barrier()

    if rank == 0:
        summary = dict(
            complete=True,
            best_step=best_step,
            best_score=round(best_score, 4),
            elapsed_s=round(time.monotonic() - started, 1),
            baseline=base_ev,
            best=next(h for h in history if h["step"] == best_step),
            history=history,
        )
        save_json(out / "train_summary.json", summary)
        save_json(out / "status.json", dict(stage="COMPLETE", best_step=best_step, best_score=summary["best_score"], elapsed_s=summary["elapsed_s"], time=time.strftime("%F %T")))
        print("CF16_DDP_COMPLETE", json.dumps(dict(best_step=best_step, best_score=summary["best_score"])), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        out = Path("/data/pxchen/PACT-WAM/artifacts/ar2_16step_counterfactual_20261204/train_cf16_2gpu")
        out.mkdir(parents=True, exist_ok=True)
        save_json(out / ("failure_rank%s.json" % os.environ.get("RANK", "0")), dict(traceback=traceback.format_exc()))
        raise
