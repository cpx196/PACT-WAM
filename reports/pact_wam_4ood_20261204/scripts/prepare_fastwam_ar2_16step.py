"""Resume-safe 2x8=16-step target cache builder ([0,8], [8,16]) in BF16 (~82 GB) + ARPredictor16 smoke test.
Supports multi-GPU sharding via --shard-id / --num-shards and --finalize.
"""
import argparse, fcntl, json, os, sys, time, traceback, types
from pathlib import Path
import h5py, numpy as np, torch
from PIL import Image

sys.path[:0] = ["/data/pxchen/PACT-WAM/artifacts/predictor2.1ac1009", "/data/pxchen/vjepa2"]
from smoke_joint_predictor import JointPredictor, DATA
from vectorized_ac_attention import enable_vectorized

for package in ["prismatic", "prismatic.models", "prismatic.models.backbones", "prismatic.models.backbones.vision"]:
    if package not in sys.modules:
        module = types.ModuleType(package)
        module.__path__ = ["/data/pxchen/JEPA_WAM/" + package.replace(".", "/")]
        sys.modules[package] = module
from prismatic.models.backbones.vision.vjepa_vit import VJEPA21ViTBackbone

OUT = Path("/data/pxchen/PACT-WAM/artifacts/fastwam_predictor21_ar2_16step_stride20_20261204")
CKPT = "/data/pxchen/PACT-WAM/checkpoints/jepa_wam_assets_20261009/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt"


def save(name, x):
    p = OUT / name
    q = p.with_suffix(p.suffix + ".tmp")
    q.write_text(json.dumps(x, indent=2))
    q.replace(p)


def emit(event, **kw):
    print(json.dumps(dict(event=event, time=time.strftime("%F %T"), **kw)), flush=True)


class ARPredictor16(JointPredictor):
    def __init__(self):
        super().__init__(action_steps=20)
        self.action_steps = 8
        self.action_position = torch.nn.Parameter(self.action_position[:, :8].detach().clone())
        self.phase = torch.nn.Embedding(2, 1024)
        torch.nn.init.trunc_normal_(self.phase.weight, std=0.02)

    def forward(self, z, a, s, phase):
        return super().forward(z + self.phase.weight[phase][None, None], a, s)


def ensure_config_and_stats(rows):
    config = dict(
        base_cache=str(DATA),
        windows=34995,
        train_windows=31495,
        val_windows=3500,
        encoder=CKPT,
        encoder_frozen=True,
        targets=[[0, 8], [8, 16]],
        action_steps_per_call=8,
        action_prefix=16,
        state="XYZ + rotvec + two finger qpos",
        actions="raw controls; no integration or Euler conversion",
        view="main only",
        rotation="HDF5 rot180 once; upright JEPA input",
        image_transform="native PIL bicubic384 + ImageNet normalization",
        target_shape=[2, 576, 1024],
        storage_dtype="bfloat16",
        stride=20,
        compile=False,
    )
    if (OUT / "config.json").exists():
        assert json.loads((OUT / "config.json").read_text()) == config
    else:
        save("config.json", config)

    if not (OUT / "train_only_stats.json").exists():
        accum = {k: dict(n=0, total=np.zeros(d), sq=np.zeros(d)) for k, d in [("action", 7), ("state", 8)]}
        emit("TRAIN_ONLY_STATS_START")
        for row in rows:
            if row["split"] != "train":
                continue
            d = torch.load(DATA / row["file"], map_location="cpu", weights_only=False, mmap=True)
            assert d["raw_actions"].shape[1] >= 16, d["raw_actions"].shape
            for key, vals in [("action", d["raw_actions"][:, 1:17].reshape(-1, 7)), ("state", d["state"])]:
                v = vals.numpy().astype(np.float64)
                q = accum[key]
                q["n"] += len(v)
                q["total"] += v.sum(0)
                q["sq"] += (v * v).sum(0)
        stats = {}
        for key, q in accum.items():
            mean = q["total"] / q["n"]
            std = np.sqrt(np.maximum(q["sq"] / q["n"] - mean * mean, 0.0))
            stats[key] = dict(mean=mean.tolist(), std=std.tolist(), count=q["n"])
        save("train_only_stats.json", stats)
        emit("TRAIN_ONLY_STATS_COMPLETE")


def run_smoke(rows, stats):
    if (OUT / "smoke_summary.json").exists():
        return
    torch.manual_seed(713)
    np.random.seed(713)

    def batch(split):
        selected = [r for r in rows if r["split"] == split][:2]
        assert len(selected) == 2
        items = []
        for row in selected:
            base = torch.load(DATA / row["file"], map_location="cpu", weights_only=False, mmap=True)
            labels = torch.load(OUT / row["target_file"], map_location="cpu", weights_only=False, mmap=True)
            items.append((
                base["current_latent"][0].float(),
                base["raw_actions"][0, :16],
                base["state"][0],
                labels["targets"][0].float(),
            ))
        z, a, s, y = [torch.stack([x[k] for x in items]).cuda() for k in range(4)]
        def norm(x, key):
            return (x - x.new_tensor(stats[key]["mean"])) / x.new_tensor(stats[key]["std"]).clamp_min(1e-6)
        return z, norm(a, "action"), norm(s, "state"), y

    train = batch("train")
    val = batch("val")
    m = ARPredictor16().cuda()
    enable_vectorized(m)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.04)

    def forward(b):
        z, a, s, y = b
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p1 = m(z, a[:, :8], s, 0)
            p2 = m(p1, a[:, 8:16], s, 1)
        l1 = (p1.float() - y[:, 0]).abs().mean()
        l2 = (p2.float() - y[:, 1]).abs().mean()
        return (l1 + l2) * 0.5, l1, l2, p1, p2

    m.eval()
    with torch.no_grad():
        before = float(forward(val)[0])
    m.train()
    tick = time.perf_counter()
    for step in range(5):
        opt.zero_grad(set_to_none=True)
        loss, l1, l2, p1, p2 = forward(train)
        assert p1.shape == p2.shape == (2, 576, 1024) and torch.isfinite(loss)
        cross = torch.autograd.grad(l2, p1, retain_graph=True)[0]
        assert torch.isfinite(cross).all() and float(cross.float().norm()) > 0
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True))
        opt.step()
        torch.cuda.synchronize()
    m.eval()
    with torch.no_grad():
        after = float(forward(val)[0])
    result = dict(
        status="passed",
        action_steps_per_call=8,
        action_steps_total=16,
        parameters=sum(p.numel() for p in m.parameters()),
        val_loss_before=before,
        val_loss_after=after,
        elapsed_s=round(time.perf_counter() - tick, 2),
        peak_allocated_mib=round(torch.cuda.max_memory_allocated() / (2 ** 20), 1),
    )
    save("smoke_summary.json", result)
    emit("SMOKE_PASSED", **result)


def run_shard(shard_id, num_shards):
    torch.set_num_threads(4)
    rows = json.loads((DATA / "index.json").read_text())
    assert len(rows) == 5000
    my_indices = [i for i in range(len(rows)) if i % num_shards == shard_id]
    tot_win = sum(rows[i]["windows"] for i in my_indices)

    encoder = VJEPA21ViTBackbone("vjepa2_1-vit-l-384px", "resize-naive", checkpoint_path=CKPT).cuda().eval().requires_grad_(False)
    assert all(not p.requires_grad for p in encoder.parameters())

    def transform(a):
        return encoder.image_transform(Image.fromarray(np.ascontiguousarray(a[::-1, ::-1])).convert("RGB"))

    start = time.perf_counter()
    done_win = 0
    new_win = 0
    for k, i in enumerate(my_indices, 1):
        row = rows[i]
        target_file = "shards/" + Path(row["file"]).name
        p = OUT / target_file
        if p.exists():
            cached = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
            assert cached["source_shard"] == row["file"] and cached["targets"].shape == (row["windows"], 2, 576, 1024)
            del cached
        else:
            base = torch.load(DATA / row["file"], map_location="cpu", weights_only=False, mmap=True)
            src_p = Path(base["source"])
            if not src_p.exists():
                cand = Path("/data/pxchen/libero-suite/LIBERO/datasets/libero_10") / src_p.name
                assert cand.exists(), "Missing HDF5: %s and %s" % (src_p, cand)
                src_p = cand
            with h5py.File(str(src_p), "r") as f:
                rgb = f["data"][base["demo"]]["obs/agentview_rgb"]
                starts_list = [int(t) for t in base["starts"]]
                needed = sorted({t + o for t in starts_list for o in (0, 8, 16)})
                assert needed[-1] < len(rgb), "OOB: %d >= %d in %s" % (needed[-1], len(rgb), base["source"])
                frames = {j: transform(np.asarray(rgb[j])) for j in needed}

            pairs_list = []
            for t in starts_list:
                pairs_list.append(torch.stack([frames[t], frames[t + 8]]))
                pairs_list.append(torch.stack([frames[t + 8], frames[t + 16]]))
            pairs_batch = torch.stack(pairs_list)  # (2*W, 2, 3, 384, 384)

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                if shard_id == 0 and k == 1:
                    z = encoder(frames[starts_list[0]][None].cuda()).float().cpu()
                    mismatch = float((z - base["current_latent"][0:1].float()).abs().max())
                    assert mismatch < 0.001, mismatch
                    # Verify batched encode_pair matches single-pair encode_pair
                    y_single = encoder.encode_pair(pairs_batch[0:1].cuda()).reshape(576, 1024).float().cpu()
                    y_batched = encoder.encode_pair(pairs_batch.cuda()).reshape(len(pairs_list), 576, 1024).float().cpu()
                    b_mean = float((y_single - y_batched[0]).abs().mean())
                    b_cos = float(torch.nn.functional.cosine_similarity(y_single.flatten(), y_batched[0].flatten(), dim=0))
                    assert b_mean < 0.05 and b_cos > 0.999, "batched mean=%f cos=%f" % (b_mean, b_cos)
                    save("encoder_smoke.json", dict(status="passed", current_cache_max_abs=mismatch, batch_vs_single_mean_abs=b_mean, batch_vs_single_cos=b_cos, frozen=True))
                # Encode in chunks of up to 16 pairs to bound VRAM well under 8 GiB
                outs = []
                for s0 in range(0, len(pairs_list), 16):
                    yb = encoder.encode_pair(pairs_batch[s0:s0 + 16].cuda())
                    yb = yb.reshape(-1, 576, 1024).to(torch.bfloat16).cpu().contiguous()
                    assert torch.isfinite(yb).all()
                    outs.append(yb)
                targets = torch.cat(outs, dim=0).view(len(starts_list), 2, 576, 1024).contiguous()

            tmp = p.with_suffix(".tmp")
            torch.save(dict(
                targets=targets,
                starts=base["starts"],
                source_shard=row["file"],
                source=base["source"],
                demo=base["demo"],
                split=base["split"],
            ), tmp)
            tmp.replace(p)
            new_win += row["windows"]

        done_win += row["windows"]
        elapsed = time.perf_counter() - start
        if k <= 3 or k % 25 == 0 or k == len(my_indices):
            rate = new_win / max(elapsed, 1e-6)
            rem_s = (tot_win - done_win) / max(rate, 1e-6) if new_win > 0 else 0.0
            prog = dict(
                shard_id=shard_id,
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                done_traj=k,
                total_traj=len(my_indices),
                done_win=done_win,
                total_win=tot_win,
                new_win=new_win,
                elapsed_s=round(elapsed, 1),
                eta_s=round(rem_s, 1),
            )
            save("progress_shard%d.json" % shard_id, prog)
            emit("SHARD_PROGRESS", **prog)

    save("shard%d_done.json" % shard_id, dict(status="complete", shard_id=shard_id, done_win=done_win, elapsed_s=round(time.perf_counter() - start, 1)))
    emit("SHARD_COMPLETE", shard_id=shard_id, done_win=done_win)


def run_finalize():
    rows = json.loads((DATA / "index.json").read_text())
    assert len(rows) == 5000
    stats = json.loads((OUT / "train_only_stats.json").read_text())
    manifest = []
    tot_win = 0
    tot_bytes = 0
    for row in rows:
        tf = "shards/" + Path(row["file"]).name
        p = OUT / tf
        assert p.exists(), "Missing shard %s" % tf
        tot_bytes += p.stat().st_size
        tot_win += row["windows"]
        manifest.append(dict(**row, target_file=tf))
    assert tot_win == 34995
    run_smoke(manifest, stats)
    save("index.json", manifest)
    save("summary.json", dict(
        status="complete",
        windows=tot_win,
        bytes=tot_bytes,
        gib=round(tot_bytes / (2 ** 30), 2),
        smoke_passed=True,
    ))
    emit("ALL_COMPLETE", windows=tot_win, gib=round(tot_bytes / (2 ** 30), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-only", action="store_true")
    ap.add_argument("--shard-id", type=int, default=None)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--finalize", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "shards").mkdir(exist_ok=True)
    rows = json.loads((DATA / "index.json").read_text())
    if args.init_only:
        ensure_config_and_stats(rows)
        return
    if args.finalize:
        run_finalize()
        return
    assert args.shard_id is not None
    run_shard(args.shard_id, args.num_shards)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        save("failure_%s.json" % os.getpid(), dict(traceback=traceback.format_exc()))
        raise
