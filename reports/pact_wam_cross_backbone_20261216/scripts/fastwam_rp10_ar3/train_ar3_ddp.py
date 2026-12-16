"""Stage 2 (4-GPU DDP): Warm-start AR3Predictor (t+4, t+8, t+12) from ar2_cf_best.pt."""
import argparse, glob, json, math, os, sys, time, traceback
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from scipy.stats import spearmanr

ROOT = Path("/data/pxchen/PACT-WAM")
OUT = Path(os.environ["CF_OUTPUT"])
sys.path[:0] = [str(OUT), str(ROOT / "scripts"), str(ROOT / "artifacts/predictor2.1ac1009")]

from fastwam_ar3_eval import load_ar3_warmstart_from_ar2
from train_fastwam_ar2_full10 import CACHE, DATA, CacheWindows, enable_vectorized


class DemoWindows(CacheWindows):
    def __getitem__(self, index):
        i, j = self.items[index]
        row = self.rows[i]
        source, target = DATA / row["file"], CACHE / row["target_file"]
        so, to = self.offsets(source), self.offsets(target)

        def read(f, offset, shape):
            n = math.prod(shape)
            f.seek(offset + j * n * 4)
            buf = f.read(n * 4)
            return torch.from_numpy(np.frombuffer(buf, dtype=np.float32).copy().reshape(shape))

        with source.open("rb") as f:
            z, a, s = (read(f, so[k], shape) for k, shape in [(0, (576, 1024)), (2, (20, 7)), (3, (8,))])
        with target.open("rb") as f:
            y = read(f, to[0], (2, 576, 1024))
        return dict(z=z, a=a, s=s, y=y)


def load_cf_split(split):
    files = sorted(glob.glob(str(OUT / "data" / f"{split}_*.pt")))
    assert files, f"No shards for {split}"
    z0s, ys, acts, sts = [], [], [], []
    for fp in files:
        d = torch.load(fp, map_location="cpu", weights_only=False)
        z0s.append(d["z0"]); ys.append(d["y"]); acts.append(d["actions"]); sts.append(d["states"])
    return dict(
        z0=torch.cat(z0s, dim=0),
        y=torch.cat(ys, dim=0),
        actions=torch.cat(acts, dim=0),
        states=torch.cat(sts, dim=0),
    )


def fg_motion_weights(z, y, alpha=4.0, max_rel=5.0):
    motion = (y - z.unsqueeze(1)).abs().mean(dim=-1)
    rel = motion / motion.mean(dim=-1, keepdim=True).clamp_min(1e-6)
    w = 1.0 + alpha * rel.clamp(max=max_rel)
    return w / w.mean(dim=-1, keepdim=True).clamp_min(1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--init-ckpt", default=str(ROOT / "artifacts/ar2_counterfactual_20261123/ar2_cf_best.pt"))
    opts = ap.parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    def save_json(name, val):
        if rank != 0:
            return
        p = OUT / name
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(val, indent=2, ensure_ascii=False, allow_nan=False))
        tmp.replace(p)

    def log_status(stage, **kw):
        if rank != 0:
            return
        val = dict(stage=stage, time=time.strftime("%F %T"), **kw)
        save_json("train_status.json", val)
        print("AR3_TRAIN", json.dumps(val, ensure_ascii=False), flush=True)

    cf_train = load_cf_split("train")
    cf_val = load_cf_split("val") if rank == 0 else None
    demo_rows = json.loads((CACHE / "index.json").read_text())
    demo_train = DemoWindows([r for r in demo_rows if r["split"] == "train"])

    raw_model = load_ar3_warmstart_from_ar2(opts.init_ckpt).to(device)
    enable_vectorized(raw_model)
    model = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=True)

    stats = {
        k: tuple(torch.tensor(v[z], device=device, dtype=torch.float32) for z in ("mean", "std"))
        for k, v in json.loads((CACHE / "train_only_stats.json").read_text()).items()
    }
    pair_i, pair_j = torch.triu_indices(8, 8, offset=1, device=device)

    def forward3(m, z, a, s, amp):
        am, asd = stats["action"]
        sm, ssd = stats["state"]
        z_f = z.float()
        a_n = (a.float() - am) / asd
        s_n = (s.float() - sm) / ssd
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            p1 = m(z_f, a_n[:, 0:4], s_n, 0)
            p2 = m(p1, a_n[:, 4:8], s_n, 1)
            p3 = m(p2, a_n[:, 8:12], s_n, 2)
        return torch.stack((p1, p2, p3), dim=1).float()

    def forward2(m, z, a, s, amp):
        am, asd = stats["action"]
        sm, ssd = stats["state"]
        z_f = z.float()
        a_n = (a.float() - am) / asd
        s_n = (s.float() - sm) / ssd
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            p1 = m(z_f, a_n[:, 0:4], s_n, 0)
            p2 = m(p1, a_n[:, 4:8], s_n, 1)
        return torch.stack((p1, p2), dim=1).float()

    @torch.no_grad()
    def evaluate():
        raw_model.eval()
        cos_h = [[], [], []]
        rel_h = [[], [], []]
        rhos, top1s, top1_h3 = [], [], []
        n_val = cf_val["z0"].shape[0]
        for idx in range(n_val):
            z = cf_val["z0"][idx].unsqueeze(0).expand(8, -1, -1).to(device)
            y = cf_val["y"][idx].float().to(device)
            a = cf_val["actions"][idx].to(device)
            s = cf_val["states"][idx].unsqueeze(0).expand(8, -1).to(device)
            p = forward3(raw_model, z, a, s, False)  # [8, 3, 576, 1024]
            dp = (p[pair_i] - p[pair_j]).flatten(2)
            dy = (y[pair_i] - y[pair_j]).flatten(2)
            dy_n = dy.norm(dim=-1).clamp_min(1e-6)
            c = F.cosine_similarity(dp, dy, dim=-1)  # [28, 3]
            re_ = (dp - dy).norm(dim=-1) / dy_n
            for h in range(3):
                cos_h[h].extend(c[:, h].cpu().tolist())
                rel_h[h].extend(re_[:, h].cpu().tolist())
            for g in range(8):
                goal = y[g].unsqueeze(0)
                t_mse = ((y - goal) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
                p_mse = ((p - goal) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
                r, _ = spearmanr(p_mse, t_mse)
                if r is not None and not math.isnan(r):
                    rhos.append(float(r))
                top1s.append(int(int(np.argmin(p_mse)) == g))
                # Hop-3 (t+12) standalone top1
                p_mse3 = ((p[:, 2] - goal[:, 2]) ** 2).mean(dim=(1, 2)).cpu().numpy()
                top1_h3.append(int(int(np.argmin(p_mse3)) == g))
        return dict(
            cf_val_states=n_val,
            cf_pair_cos_med=[round(float(np.median(cos_h[h])), 4) for h in range(3)],
            cf_pair_rel_err_med=[round(float(np.median(rel_h[h])), 4) for h in range(3)],
            cf_8way_spearman=round(float(np.mean(rhos)), 4),
            cf_8way_top1_acc=round(float(np.mean(top1s)), 4),
            cf_hop3_top1_acc=round(float(np.mean(top1_h3)), 4),
        )

    history = []
    best_score = -1e9
    best_step = 0
    if rank == 0:
        ev0 = evaluate()
        history.append(dict(step=0, **ev0))
        save_json("train_history.json", history)
        print("AR3_EVAL step=0", json.dumps(ev0), flush=True)
    dist.barrier()

    optimizer = torch.optim.AdamW(model.parameters(), lr=opts.lr, weight_decay=0.04)
    rng = np.random.default_rng(7 + rank * 1009)
    n_cf = cf_train["z0"].shape[0]
    n_demo = len(demo_train)
    started = time.monotonic()

    for step in range(1, opts.steps + 1):
        if step <= 40:
            lr_cur = opts.lr * (step / 40.0)
        else:
            prog = (step - 40) / max(1, opts.steps - 40)
            lr_cur = opts.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_cur

        model.train()
        optimizer.zero_grad(set_to_none=True)

        # 1 CF state (8 branches x 3 hops) per GPU => 4 CF states global batch
        cid = int(rng.integers(0, n_cf))
        z = cf_train["z0"][cid].unsqueeze(0).expand(8, -1, -1).to(device)
        y = cf_train["y"][cid].float().to(device)
        a = cf_train["actions"][cid].to(device)
        s = cf_train["states"][cid].unsqueeze(0).expand(8, -1).to(device)
        with model.no_sync():
            p = forward3(model, z, a, s, True)

            # Slightly higher weight on hop-3 (t+12) so it converges fast alongside hops 1-2
            hop_w = torch.tensor([1.0, 1.0, 1.4], device=device).view(1, 3)
            w_fg = fg_motion_weights(z.float(), y)
            l_state = (((p - y).abs().mean(dim=-1) * w_fg).mean(dim=-1) * hop_w).mean()

            dp = p[pair_i] - p[pair_j]
            dy = y[pair_i] - y[pair_j]
            l_diff_l1 = ((dp - dy).abs().mean(dim=(2, 3)) * hop_w).mean()
            l_diff_cos = ((1.0 - F.cosine_similarity(dp.flatten(2), dy.flatten(2), dim=-1)) * hop_w).mean()
            loss_cf = 0.5 * l_state + 2.5 * l_diff_l1 + 0.5 * l_diff_cos
            loss_cf.backward()

        # 4 aligned demo samples per GPU (16 global) to anchor hops 1-2
        d_ids = rng.choice(n_demo, size=4, replace=False)
        samples = [demo_train[int(j)] for j in d_ids]
        zd = torch.stack([x["z"] for x in samples]).to(device)
        ad = torch.stack([x["a"][1:9] for x in samples]).to(device)
        sd = torch.stack([x["s"] for x in samples]).to(device)
        yd = torch.stack([x["y"] for x in samples]).to(device)
        pd = forward2(model, zd, ad, sd, True)
        wd = fg_motion_weights(zd, yd)
        loss_demo = 0.4 * ((pd - yd).abs().mean(dim=-1) * wd).mean()
        loss_demo.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

        if step in (1, 10) or step % 50 == 0 or step == opts.steps:
            log_status("TRAINING", step=step, total=opts.steps, lr=round(lr_cur, 7),
                       loss_cf=round(float(loss_cf.item()), 4), loss_demo=round(float(loss_demo.item()), 4),
                       elapsed_s=round(time.monotonic() - started, 1),
                       peak_mib=round(torch.cuda.max_memory_allocated(device)/2**20, 1))

        if step % 150 == 0 or step == opts.steps:
            dist.barrier()
            if rank == 0:
                ev = evaluate()
                history.append(dict(step=step, elapsed_s=round(time.monotonic() - started, 1), **ev))
                save_json("train_history.json", history)
                print(f"AR3_EVAL step={step}", json.dumps(ev), flush=True)
                score = ev["cf_8way_spearman"] + ev["cf_8way_top1_acc"] + 0.5 * ev["cf_hop3_top1_acc"] + 0.35 * sum(ev["cf_pair_cos_med"])
                if score > best_score:
                    best_score = score
                    best_step = step
                    tmp = OUT / "ar3_cf_best.pt.tmp"
                    torch.save(dict(
                        model={k: v.cpu() for k, v in raw_model.state_dict().items()},
                        step=step, cf_eval=ev, init_ckpt=opts.init_ckpt,
                    ), tmp)
                    tmp.replace(OUT / "ar3_cf_best.pt")
            dist.barrier()

    if rank == 0:
        save_json("train_summary.json", dict(
            complete=True, best_step=best_step, best_score=round(best_score, 4),
            elapsed_s=round(time.monotonic() - started, 1), history=history,
        ))
        log_status("TRAIN_COMPLETE", best_step=best_step, elapsed_s=round(time.monotonic() - started, 1))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
