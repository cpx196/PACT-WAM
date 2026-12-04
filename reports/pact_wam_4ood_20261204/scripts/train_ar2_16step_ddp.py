"""2-GPU DDP 10-epoch base training for ARPredictor16 (2x8 = 16 step).
Exact hyperparameter parity with train_fastwam_ar2_full10.py:
  global_bs=16 (8/GPU x 2 GPUs), epochs=10, steps=19690, warmup=296, anchor=3750,
  original_end=5907, lr_floor=1e-5, wd=0.04, clip=1.0, equal 2-step AR latent L1.
"""
import json, math, os, random, struct, sys, time, traceback, zipfile
from collections import OrderedDict
from pathlib import Path
import h5py
import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader

sys.path[:0] = [
    "/data/pxchen/PACT-WAM/artifacts/fastwam_predictor21_ar2_16step_stride20_20261204",
    "/data/pxchen/PACT-WAM/artifacts/predictor2.1ac1009",
    "/data/pxchen/vjepa2",
]
from prepare_fastwam_ar2_16step import ARPredictor16, DATA, OUT as CACHE
from vectorized_ac_attention import enable_vectorized

OUT = Path("/data/pxchen/PACT-WAM/artifacts/fastwam_predictor21_ar2_16step_full10_2gpu_20261204")
HISTORY = Path("/data/pxchen/PACT-WAM/artifacts/predictor21_joint20_train10epoch_bs16_gpu3_20261011/config.json")
TOTAL = 19690
ANCHOR = 3750
WARMUP = 296
ORIGINAL_END = 5907
GLOBAL_BS = 16


def save_json(name, obj):
    p = OUT / name
    q = p.with_suffix(p.suffix + ".tmp")
    q.write_text(json.dumps(obj, indent=2))
    q.replace(p)


def emit(event, **kw):
    print(json.dumps(dict(event=event, time=time.strftime("%F %T"), **kw)), flush=True)


class CacheWindows16(Dataset):
    """Fast direct-offset reader: FP32 source (z, a[:16], s) + BF16 target (y: [2, 576, 1024])."""
    def __init__(self, rows):
        self.rows = rows
        self.items = [(i, j) for i, r in enumerate(rows) for j in range(r["windows"])]
        self.lru = OrderedDict()

    def __len__(self):
        return len(self.items)

    def offsets(self, path):
        name = str(path)
        if name not in self.lru:
            result = []
            with zipfile.ZipFile(path) as archive, open(path, "rb") as f:
                n_stor = 4 if path.parent.parent == DATA else 1
                for storage in range(n_stor):
                    item = next(x for x in archive.infolist() if x.filename.endswith("/data/" + str(storage)))
                    assert item.compress_type == zipfile.ZIP_STORED
                    f.seek(item.header_offset + 26)
                    fn, extra = struct.unpack("<HH", f.read(4))
                    result.append(item.header_offset + 30 + fn + extra)
            self.lru[name] = result
            if len(self.lru) > 32:
                self.lru.popitem(last=False)
        self.lru.move_to_end(name)
        return self.lru[name]

    def __getitem__(self, index):
        i, j = self.items[index]
        row = self.rows[i]
        source = DATA / row["file"]
        target = CACHE / row["target_file"]
        so = self.offsets(source)
        to = self.offsets(target)

        def read_f32(f, offset, shape):
            n = int(np.prod(shape))
            f.seek(offset + j * n * 4)
            buf = f.read(n * 4)
            assert len(buf) == n * 4
            return torch.from_numpy(np.frombuffer(buf, dtype=np.float32).copy().reshape(shape))

        def read_bf16(f, offset, shape):
            n = int(np.prod(shape))
            f.seek(offset + j * n * 2)
            buf = f.read(n * 2)
            assert len(buf) == n * 2
            return torch.frombuffer(bytearray(buf), dtype=torch.bfloat16).reshape(shape)

        with open(source, "rb") as f:
            z = read_f32(f, so[0], (576, 1024))
            a = read_f32(f, so[2], (20, 7))[1:17]
            s = read_f32(f, so[3], (8,))
        with open(target, "rb") as f:
            y = read_bf16(f, to[0], (2, 576, 1024))
        return dict(z=z, a=a, s=s, y=y)


class AR2Rollout16(nn.Module):
    """Wraps two-step AR rollout in a single forward pass for clean DDP synchronization."""
    def __init__(self, predictor):
        super().__init__()
        self.predictor = predictor

    def forward(self, z, a, s):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p1 = self.predictor(z, a[:, :8], s, 0)
            p2 = self.predictor(p1, a[:, 8:16], s, 1)
        return torch.stack((p1, p2), dim=1).float()


def lr_at(step, anchor_lr):
    if step < ANCHOR:
        if step < WARMUP:
            return 1e-4 * (step + 1) / WARMUP
        return max(1e-5, 1e-4 * 0.5 * (1.0 + math.cos(math.pi * (step - WARMUP) / (ORIGINAL_END - WARMUP))))
    phase = min(1.0, max(0.0, (step - ANCHOR) / (TOTAL - ANCHOR)))
    return 1e-5 + (anchor_lr - 1e-5) * 0.5 * (1.0 + math.cos(math.pi * phase))


def main():
    os.environ["CHECKPOINT_MODE"] = "nonreentrant"
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl", device_id=device)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert world_size == 2 and GLOBAL_BS % world_size == 0
    per_gpu_bs = GLOBAL_BS // world_size

    if rank == 0:
        OUT.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    if (OUT / "summary.json").exists():
        if rank == 0:
            emit("ALREADY_COMPLETE")
        dist.destroy_process_group()
        return

    assert json.loads((CACHE / "summary.json").read_text())["status"] == "complete"
    assert json.loads((CACHE / "smoke_summary.json").read_text())["status"] == "passed"
    h = json.loads(HISTORY.read_text())
    anchor_lr = float(h["lr_anchor_value"])

    rows = json.loads((CACHE / "index.json").read_text())
    assert len(rows) == 5000
    ds = {split: CacheWindows16([r for r in rows if r["split"] == split]) for split in ["train", "val"]}
    assert len(ds["train"]) == 31495 and len(ds["val"]) == 3500

    torch.set_num_threads(2)
    torch.manual_seed(7)
    np.random.seed(7)
    random.seed(7)

    # Verify bounded reader on rank 0 against torch.load
    if rank == 0:
        for split in ["train", "val"]:
            for idx in [0, len(ds[split]) - 1]:
                sample = ds[split][idx]
                ri, j = ds[split].items[idx]
                r = ds[split].rows[ri]
                d = torch.load(DATA / r["file"], map_location="cpu", weights_only=False, mmap=True)
                y = torch.load(CACHE / r["target_file"], map_location="cpu", weights_only=False, mmap=True)
                assert torch.equal(sample["z"], d["current_latent"][j].float())
                assert torch.equal(sample["a"], d["raw_actions"][j, 1:17].float())
                assert torch.equal(sample["s"], d["state"][j].float())
                assert torch.equal(sample["y"], y["targets"][j])
                t = int(d["starts"][j])
                with h5py.File(d["source"], "r") as hf:
                    g = hf["data"][d["demo"]]
                    np.testing.assert_array_equal(sample["a"].numpy(), g["actions"][t + 1:t + 17].astype(np.float32))
                    np.testing.assert_array_equal(sample["s"][:3].numpy(), g["obs/ee_pos"][t].astype(np.float32))
        emit("READER_VERIFIED_EXACT")
    dist.barrier()

    # Exact 10-epoch global batch order, partitioned across 2 ranks cleanly
    global_batches = []
    for epoch in range(10):
        order = np.random.default_rng(7 + epoch).permutation(31495).tolist()
        for s0 in range(0, len(order), GLOBAL_BS):
            gb = order[s0:s0 + GLOBAL_BS]
            # Pad tail batch (7 items -> 8 items) only if smaller than world_size, or split cleanly
            if len(gb) < world_size:
                gb = gb + gb[:world_size - len(gb)]
            global_batches.append(gb)
    assert len(global_batches) == TOTAL

    # Each rank takes its slice of each global batch (handles tail batch of 7 cleanly: rank0 gets 4, rank1 gets 3)
    rank_batches = []
    for gb in global_batches:
        mid = (len(gb) + 1) // 2
        rank_batches.append(gb[:mid] if rank == 0 else gb[mid:])

    stats = json.loads((CACHE / "train_only_stats.json").read_text())
    am = torch.tensor(stats["action"]["mean"], device=device, dtype=torch.float32)
    ast = torch.tensor(stats["action"]["std"], device=device, dtype=torch.float32).clamp_min(1e-6)
    sm = torch.tensor(stats["state"]["mean"], device=device, dtype=torch.float32)
    sst = torch.tensor(stats["state"]["std"], device=device, dtype=torch.float32).clamp_min(1e-6)

    def prepare(cpu_b):
        return dict(
            z=cpu_b["z"].to(device, dtype=torch.float32, non_blocking=True),
            a=(cpu_b["a"].to(device, dtype=torch.float32, non_blocking=True) - am) / ast,
            s=(cpu_b["s"].to(device, dtype=torch.float32, non_blocking=True) - sm) / sst,
            y=cpu_b["y"].to(device, dtype=torch.float32, non_blocking=True),
        )

    pred_model = ARPredictor16().to(device)
    if hasattr(pred_model.backbone, "extrinsics_encoder") and pred_model.backbone.extrinsics_encoder is not None:
        pred_model.backbone.extrinsics_encoder.requires_grad_(False)
    enable_vectorized(pred_model)
    rollout = AR2Rollout16(pred_model)
    ddp_model = DDP(rollout, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    opt = torch.optim.AdamW([p for p in ddp_model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.04)

    config = dict(
        global_batch_size=GLOBAL_BS,
        per_gpu_batch_size=per_gpu_bs,
        world_size=world_size,
        epochs=10,
        steps=TOTAL,
        steps_per_epoch=1969,
        parameters=sum(p.numel() for p in pred_model.parameters()),
        seed=7,
        learning_rate=1e-4,
        weight_decay=0.04,
        clip=1.0,
        warmup=WARMUP,
        original_decay_end=ORIGINAL_END,
        lr_anchor_step=ANCHOR,
        lr_anchor_value=anchor_lr,
        lr_floor=1e-5,
        train_windows=31495,
        val_windows=3500,
        data_root=str(CACHE),
        base_cache=str(DATA),
        loss="equal two-step autoregressive latent L1 (2x8 = 16 step)",
        action_steps_per_call=8,
        action_steps_total=16,
        action_shift=1,
        action_slice="raw_actions[:, 1:17] == h5_actions[t+1:t+17]",
        state_dim=8,
        teacher_forcing=False,
        detach_between_steps=False,
        checkpoint_mode="nonreentrant",
        save_every_steps=2000,
    )

    start_step = 0
    best_val = float("inf")
    latest_ckpt = OUT / "latest.pt"
    if latest_ckpt.exists():
        ck = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        pred_model.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"])
        best_val = float(ck.get("best_val", float("inf")))
        if rank == 0:
            emit("RESUMED", start_step=start_step, best_val=best_val)
    elif rank == 0:
        save_json("config.json", config)

    # Validation batches on rank 0 (same 128 val indices as historical reference)
    val_loader = None
    if rank == 0:
        val_ids = h["validation_indices"]
        val_batches = [val_ids[i:i + 16] for i in range(0, len(val_ids), 16)]
        val_loader = list(DataLoader(ds["val"], batch_sampler=val_batches, num_workers=2))

    def evaluate(step):
        if rank != 0:
            dist.barrier()
            return None
        pred_model.eval()
        sums = {k: np.zeros(2) for k in ["normal", "shuffled_action", "mean_action", "copy_current"]}
        changes = 0.0
        with torch.no_grad():
            for cpu_b in val_loader:
                b = prepare(cpu_b)
                p = rollout(b["z"], b["a"], b["s"])
                sums["normal"] += (p - b["y"]).abs().mean((0, 2, 3)).cpu().numpy()
                a_shuf = torch.roll(b["a"], shifts=1, dims=0)
                p_shuf = rollout(b["z"], a_shuf, b["s"])
                sums["shuffled_action"] += (p_shuf - b["y"]).abs().mean((0, 2, 3)).cpu().numpy()
                changes += float((p_shuf - p).abs().mean())
                p_mean = rollout(b["z"], torch.zeros_like(b["a"]), b["s"])
                sums["mean_action"] += (p_mean - b["y"]).abs().mean((0, 2, 3)).cpu().numpy()
                sums["copy_current"] += (b["z"][:, None] - b["y"]).abs().mean((0, 2, 3)).cpu().numpy()
        n_vb = len(val_loader)
        res = dict(
            kind="validation",
            step=step,
            epoch=round(step / 1969.0, 4),
            **{k: round(float(v.mean() / n_vb), 6) for k, v in sums.items()},
            interval_l1={k: [round(float(x), 6) for x in (v / n_vb)] for k, v in sums.items()},
            action_output_change=round(changes / n_vb, 6),
        )
        with open(OUT / "metrics.jsonl", "a") as fh:
            fh.write(json.dumps(res) + "\n")
        emit("VALIDATION", **res)
        pred_model.train()
        dist.barrier()
        return res

    baseline = evaluate(start_step) if start_step == 0 else None
    last_val = baseline

    loader = DataLoader(
        ds["train"],
        batch_sampler=rank_batches[start_step:],
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    started = time.monotonic()
    clipped = 0
    for step, cpu_b in enumerate(loader, start_step + 1):
        t0 = time.perf_counter()
        b = prepare(cpu_b)
        opt.zero_grad(set_to_none=True)
        lr = lr_at(step - 1, anchor_lr)
        for group in opt.param_groups:
            group["lr"] = lr

        pred = ddp_model(b["z"], b["a"], b["s"])
        loss = (pred - b["y"]).abs().mean()
        assert torch.isfinite(loss), "Non-finite loss at step %d" % step
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0, error_if_nonfinite=True))
        opt.step()

        # Reduce loss across ranks for clean logging
        with torch.no_grad():
            s1 = (pred[:, 0] - b["y"][:, 0]).abs().mean()
            s2 = (pred[:, 1] - b["y"][:, 1]).abs().mean()
            stats_t = torch.stack([loss.detach(), s1, s2])
            dist.all_reduce(stats_t, op=dist.ReduceOp.AVG)

        if rank == 0:
            clipped += int(gnorm > 1.0)
            step_s = time.perf_counter() - t0
            rec = dict(
                kind="train",
                step=step,
                epoch=round(step / 1969.0, 4),
                loss=round(float(stats_t[0]), 6),
                step1_l1=round(float(stats_t[1]), 6),
                step2_l1=round(float(stats_t[2]), 6),
                gnorm=round(gnorm, 4),
                lr=lr,
                step_s=round(step_s, 4),
            )
            if step <= 5 or step % 20 == 0 or step == TOTAL:
                with open(OUT / "metrics.jsonl", "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                emit("STEP", **rec)
                elapsed = time.monotonic() - started
                done = step - start_step
                save_json("progress.json", dict(
                    status="running",
                    step=step,
                    total_steps=TOTAL,
                    epoch=round(step / 1969.0, 3),
                    elapsed_s=round(elapsed, 1),
                    eta_s=round(elapsed / max(done, 1) * (TOTAL - step), 1),
                    avg_step_s=round(elapsed / max(done, 1), 3),
                    last_loss=rec["loss"],
                    step1_l1=rec["step1_l1"],
                    step2_l1=rec["step2_l1"],
                    best_val=best_val if best_val < 1e9 else None,
                    validation=last_val,
                    clip_rate=round(clipped / max(done, 1), 4),
                    peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / (2 ** 20), 1),
                ))

        if step % 2000 == 0 or step == TOTAL:
            val_res = evaluate(step)
            if rank == 0:
                last_val = val_res
                payload = dict(
                    model=pred_model.state_dict(),
                    optimizer=opt.state_dict(),
                    step=step,
                    epoch=step / 1969.0,
                    best_val=min(best_val, val_res["normal"]),
                    validation=val_res,
                    config=config,
                )
                tmp = (OUT / "latest.pt").with_suffix(".tmp")
                torch.save(payload, tmp)
                tmp.replace(OUT / "latest.pt")
                if val_res["normal"] < best_val:
                    best_val = val_res["normal"]
                    btmp = (OUT / "best.pt").with_suffix(".tmp")
                    torch.save(dict(model=pred_model.state_dict(), step=step, validation=val_res, config=config), btmp)
                    btmp.replace(OUT / "best.pt")
                    emit("NEW_BEST", step=step, normal_l1=best_val)
                if step == TOTAL:
                    mp = OUT / ("step%05d.pt" % step)
                    mtmp = mp.with_suffix(".tmp")
                    torch.save(dict(model=pred_model.state_dict(), step=step, validation=val_res, config=config), mtmp)
                    mtmp.replace(mp)
                    emit("FINAL_SAVED", step=step, path=str(mp))
            dist.barrier()

    if rank == 0:
        elapsed = time.monotonic() - started
        save_json("summary.json", dict(
            status="complete",
            steps=TOTAL,
            epochs=10,
            best_val=best_val,
            baseline=baseline,
            final_validation=last_val,
            elapsed_s=round(elapsed, 1),
            peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / (2 ** 20), 1),
        ))
        save_json("progress.json", dict(status="complete", step=TOTAL, total_steps=TOTAL, epoch=10, best_val=best_val))
        emit("TRAINING_COMPLETE", best_val=best_val, elapsed_s=round(elapsed, 1))
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT.mkdir(parents=True, exist_ok=True)
        save_json("failure_rank%s.json" % os.environ.get("RANK", "0"), dict(traceback=traceback.format_exc()))
        raise
