"""Lightweight 2-minute offline checkup for ARPredictor16:
  Tier 1: 60 unseen CF val states x 8 branches (pair_cos, rel_err, 8-way top1/Spearman, half-horizon causality)
  Tier 2: Offline M5+M6 gradient pullback test + FP32 vs BF16 x K=5/10/15 x Probe 6/3/0 latency & accuracy table.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path("/data/pxchen/PACT-WAM")
CF_DIR = Path("/data/pxchen/PACT-WAM/artifacts/ar2_16step_counterfactual_20261204")
CACHE16 = ROOT / "artifacts/fastwam_predictor21_ar2_16step_stride20_20261204"
DDP16 = ROOT / "artifacts/fastwam_predictor21_ar2_16step_full10_2gpu_20261204"
sys.path[:0] = [str(DDP16), str(CACHE16), str(ROOT / "artifacts/predictor2.1ac1009"), "/data/pxchen/vjepa2"]

from prepare_fastwam_ar2_16step import ARPredictor16
from vectorized_ac_attention import enable_vectorized


def load_val():
    idx = json.loads((CF_DIR / "data/index.json").read_text())
    z0s, ys, acts, sts = [], [], [], []
    for sh in idx["shards"]:
        if sh["split"] != "val":
            continue
        d = torch.load(sh["file"], map_location="cpu", weights_only=False)
        z0s.append(d["z0"]); ys.append(d["y"]); acts.append(d["actions"]); sts.append(d["states"])
    return dict(z0=torch.cat(z0s), y=torch.cat(ys), actions=torch.cat(acts), states=torch.cat(sts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--pullback-n", type=int, default=30)
    opts = ap.parse_args()

    device = torch.device(f"cuda:{opts.gpu}")
    torch.cuda.set_device(device)
    stats_raw = json.loads((CACHE16 / "train_only_stats.json").read_text())
    am = torch.tensor(stats_raw["action"]["mean"], device=device, dtype=torch.float32)
    asd = torch.tensor(stats_raw["action"]["std"], device=device, dtype=torch.float32).clamp_min(1e-6)
    sm = torch.tensor(stats_raw["state"]["mean"], device=device, dtype=torch.float32)
    ssd = torch.tensor(stats_raw["state"]["std"], device=device, dtype=torch.float32).clamp_min(1e-6)

    ck = torch.load(opts.ckpt, map_location="cpu", weights_only=False)
    model = ARPredictor16().to(device).eval().requires_grad_(False)
    model.load_state_dict(ck["model"], strict=True)
    enable_vectorized(model)

    val = load_val()
    pair_i, pair_j = torch.triu_indices(8, 8, offset=1, device=device)

    def pred(fn, z, a, s, use_bf16=False):
        an = (a.float() - am) / asd
        sn = (s.float() - sm) / ssd
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            p1 = fn(z.float(), an[:, :8], sn, 0)
            p2 = fn(p1, an[:, 8:16], sn, 1)
        return torch.stack((p1, p2), dim=1).float()

    # Tier 1: 60 unseen states x 8 branches + half-horizon causality
    cos1, cos2, rel1, rel2, rhos, top1s, ranks = [], [], [], [], [], [], []
    half2_leak, half2_resp = [], []
    with torch.no_grad():
        for i in range(len(val["z0"])):
            z = val["z0"][i].unsqueeze(0).expand(8, -1, -1).to(device)
            y = val["y"][i].float().to(device)
            a = val["actions"][i].to(device)
            s = val["states"][i].unsqueeze(0).expand(8, -1).to(device)
            p = pred(model, z, a, s, False)
            dp = (p[pair_i] - p[pair_j]).flatten(2)
            dy = (y[pair_i] - y[pair_j]).flatten(2)
            dn = dy.norm(dim=-1).clamp_min(1e-6)
            c = F.cosine_similarity(dp, dy, dim=-1)
            re_ = (dp - dy).norm(dim=-1) / dn
            cos1.extend(c[:, 0].cpu().tolist()); cos2.extend(c[:, 1].cpu().tolist())
            rel1.extend(re_[:, 0].cpu().tolist()); rel2.extend(re_[:, 1].cpu().tolist())
            for k in range(8):
                yt = y[k].unsqueeze(0)
                pd = (p - yt).abs().mean(dim=(1, 2, 3)).cpu().numpy()
                td = (y - yt).abs().mean(dim=(1, 2, 3)).cpu().numpy()
                rho = spearmanr(pd, td).statistic
                if np.isfinite(rho): rhos.append(float(rho))
                ord_ = np.argsort(pd)
                top1s.append(float(ord_[0] == k))
                ranks.append(float(np.where(ord_ == k)[0][0] + 1))
            # Check second-half-only perturbations (a[k,:8]==a[0,:8], a[k,8:]!=a[0,8:])
            for k in range(1, 7):
                d1 = float((a[k, :8] - a[0, :8]).abs().max())
                d2 = float((a[k, 8:] - a[0, 8:]).abs().max())
                if d1 < 1e-6 and d2 > 0.05:
                    half2_leak.append(float((p[k, 0] - p[0, 0]).abs().max()))
                    half2_resp.append(float(F.cosine_similarity((p[k, 1] - p[0, 1]).flatten(), (y[k, 1] - y[0, 1]).flatten(), dim=0)))

    tier1 = dict(
        ckpt=opts.ckpt,
        val_states=len(val["z0"]),
        pair_cos_med=[round(float(np.median(cos1)), 4), round(float(np.median(cos2)), 4)],
        pair_rel_err_med=[round(float(np.median(rel1)), 4), round(float(np.median(rel2)), 4)],
        spearman_8way=round(float(np.mean(rhos)), 4),
        top1_8way=round(float(np.mean(top1s)), 4),
        mean_rank_8way=round(float(np.mean(ranks)), 2),
        half2_only_n=len(half2_leak),
        half2_step1_max_leak=round(max(half2_leak), 7) if half2_leak else None,
        half2_step2_cos_med=round(float(np.median(half2_resp)), 4) if half2_resp else None,
    )
    print("TIER1:", json.dumps(tier1, indent=2), flush=True)

    # Tier 2: Offline gradient pullback + speed bench (FP32 vs BF16 x K=5/15 x probe 6/3/0)
    pred_c = torch.compile(model, mode="default", dynamic=True)
    configs = [
        ("fp32_k15_lr004_p6", False, 15, 0.04, 6),
        ("fp32_k5_lr008_p6",  False,  5, 0.08, 6),
        ("fp32_k5_lr008_p3",  False,  5, 0.08, 3),
        ("fp32_k5_lr008_p0",  False,  5, 0.08, 0),
        ("bf16_k5_lr008_p3",  True,   5, 0.08, 3),
    ]
    tier2 = {}
    for cname, use_bf16, K, lr0, n_probe in configs:
        # Warmup compile
        z_w = val["z0"][0:1].to(device); s_w = val["states"][0:1].to(device); a_w = val["actions"][0, 0:1].to(device)
        with torch.no_grad():
            _ = pred(pred_c, z_w, a_w, s_w, use_bf16)
        torch.cuda.synchronize(device)

        closer, reductions, times_ms = [], [], []
        for idx in range(min(opts.pullback_n, len(val["z0"]))):
            z0 = val["z0"][idx:idx+1].to(device)
            s0 = val["states"][idx:idx+1].to(device)
            a_true = val["actions"][idx, 0].to(device)   # nominal true action
            y_true = val["y"][idx, 0].float().to(device) # nominal true future
            # Use branch 1 (+x perturb) as bad starting action
            a_bad = val["actions"][idx, 1].to(device)
            init_dist = float((a_bad[:, :6] - a_true[:, :6]).norm())
            if init_dist < 1e-4:
                continue

            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                p0 = pred(pred_c, z0, a_bad.unsqueeze(0), s0, use_bf16)[0]
                if n_probe == 6:
                    probes = []
                    for ax in range(3):
                        for sgn in (+1.0, -1.0):
                            pr = a_bad.clone(); pr[:, ax] = (pr[:, ax] + sgn * 0.35).clamp(-1.0, 1.0)
                            probes.append(pr)
                    pp = pred(pred_c, z0.expand(6, -1, -1), torch.stack(probes), s0.expand(6, -1), use_bf16)
                    vt = pp.var(dim=0, unbiased=False).mean(dim=-1)
                elif n_probe == 3:
                    probes = []
                    for ax in range(3):
                        pr = a_bad.clone(); pr[:, ax] = (pr[:, ax] + 0.35).clamp(-1.0, 1.0)
                        probes.append(pr)
                    pp = pred(pred_c, z0.expand(3, -1, -1), torch.stack(probes), s0.expand(3, -1), use_bf16)
                    vt = (pp - p0.unsqueeze(0)).square().mean(dim=(0, -1))
                else:
                    vt = (y_true - z0[0].unsqueeze(0)).abs().mean(dim=-1)
                q80 = torch.quantile(vt, 0.80, dim=-1, keepdim=True)
                w = torch.where(vt >= q80, vt, torch.zeros_like(vt))
                w = w / w.mean(dim=-1, keepdim=True).clamp_min(1e-8)

            cur = a_bad.clone()
            g_fix = a_bad[:, 6:7].clone()
            def loss_fn(ax):
                ax_full = torch.cat([ax[:, :6], g_fix], dim=-1).unsqueeze(0)
                pp = pred(pred_c, z0, ax_full, s0, use_bf16)[0]
                return ((pp - y_true).square().mean(dim=-1) * w).mean()

            with torch.no_grad():
                cur_l = float(loss_fn(cur))
            lr = lr0
            for _ in range(K):
                x = cur.detach().clone().requires_grad_(True)
                with torch.enable_grad():
                    lv = loss_fn(x)
                    g = torch.autograd.grad(lv, x, only_inputs=True)[0]
                gs = g[:, :6]
                grms = gs.square().mean().sqrt().clamp_min(1e-8)
                ok = False
                for _bt in range(3):
                    cand = cur.clone()
                    cand[:, :6] = cand[:, :6] - lr * (gs / grms)
                    d = cand[:, :6] - a_bad[:, :6]
                    drms = d.square().mean().sqrt()
                    if float(drms) > 0.35:
                        cand[:, :6] = a_bad[:, :6] + d * (0.35 / drms)
                    cand[:, :6] = cand[:, :6].clamp(-1.0, 1.0)
                    with torch.no_grad():
                        cl = float(loss_fn(cand))
                    if cl < cur_l:
                        cur, cur_l, ok = cand, cl, True
                        break
                    lr *= 0.5
                if not ok:
                    break
            torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            end_dist = float((cur[:, :6] - a_true[:, :6]).norm())
            closer.append(float(end_dist < init_dist))
            reductions.append((init_dist - end_dist) / init_dist)

        tier2[cname] = dict(
            pullback_win_rate=round(100.0 * float(np.mean(closer)), 1),
            mean_dist_reduction_pct=round(100.0 * float(np.mean(reductions)), 1),
            median_ms=round(float(np.median(times_ms)), 1),
        )
        print("TIER2", cname, json.dumps(tier2[cname]), flush=True)

    out_p = Path(opts.ckpt).with_suffix(".offline_checkup.json")
    out_p.write_text(json.dumps(dict(tier1=tier1, tier2=tier2), indent=2))
    print("SAVED:", out_p)


if __name__ == "__main__":
    main()
