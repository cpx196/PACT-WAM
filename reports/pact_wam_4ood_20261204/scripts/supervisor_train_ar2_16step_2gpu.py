"""2-GPU DDP watchdog for ARPredictor16 10-epoch base training.
Preferred GPUs: [4, 5], failover pool: [4, 5, 2, 3, 6, 7] (MIN_FREE_MIB=20000, never touches GPU 0/1).
"""
import json, os, signal, subprocess, sys, time
from pathlib import Path

OUT = Path("/data/pxchen/PACT-WAM/artifacts/fastwam_predictor21_ar2_16step_full10_2gpu_20261204")
ORIG = Path("/data/pxchen/PACT-WAM/evaluate_results/compiled_plana_20261130")
TORCHRUN = "/data/pxchen/envs/jepa-wam/bin/torchrun"
SCRIPT = str(OUT / "train_ar2_16step_ddp.py")
ALLOWED_GPUS = [4, 5, 2, 3, 6, 7]
PREF_GPUS = [4, 5]
MIN_FREE_MIB = 20000
POLL_SEC = 30
MAX_RESTARTS = 10

sys.path.insert(0, str(ORIG))
from supervisor_3gpu import query_gpus

def log(msg):
    line = "[%s] %s" % (time.strftime("%F %T"), msg)
    print(line, flush=True)
    with open(OUT / "supervisor.log", "a") as fh:
        fh.write(line + "\n")

def pick_2_gpus():
    info = query_gpus()
    if all(g in info and info[g][1] >= MIN_FREE_MIB for g in PREF_GPUS):
        return list(PREF_GPUS)
    cands = sorted([(info[g][1], g) for g in ALLOWED_GPUS if g in info and info[g][1] >= MIN_FREE_MIB], reverse=True)
    if len(cands) < 2:
        return None
    return [cands[0][1], cands[1][1]]

def main():
    started = time.monotonic()
    p = fh = None
    gpus = None
    restarts = 0
    last_err = None

    def save_st(overall):
        pr = json.loads((OUT / "progress.json").read_text()) if (OUT / "progress.json").exists() else {}
        tmp = OUT / "supervisor_status.json.tmp"
        tmp.write_text(json.dumps(dict(
            overall=overall, pid=os.getpid(), child_pid=(p.pid if p else None),
            gpus=gpus, restarts=restarts, last_error=last_err,
            time=time.strftime("%F %T"), elapsed_s=round(time.monotonic() - started, 1),
            step=pr.get("step", 0), total_steps=pr.get("total_steps", 19690),
            epoch=pr.get("epoch", 0), last_loss=pr.get("last_loss"),
            best_val=pr.get("best_val"), eta_s=pr.get("eta_s"),
        ), indent=2))
        tmp.replace(OUT / "supervisor_status.json")

    def on_sig(s, f):
        log("SIGNAL %d received; terminating torchrun." % s)
        if p and p.poll() is None:
            p.terminate()
        save_st("STOPPED")
        sys.exit(0)
    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)

    while True:
        if (OUT / "summary.json").exists():
            log("TRAINING ALREADY COMPLETE.")
            save_st("COMPLETE")
            break
        if p is not None:
            rc = p.poll()
            if rc is not None:
                fh.close(); p = None; old_g = gpus; gpus = None
                if (OUT / "summary.json").exists():
                    log("COMPLETE (freed GPUs %s)" % old_g)
                    save_st("COMPLETE")
                    break
                restarts += 1
                last_err = "rc=%d on gpus=%s" % (rc, old_g)
                log("CRASH %s, restart #%d" % (last_err, restarts))
                if restarts > MAX_RESTARTS:
                    save_st("FAILED")
                    break
        if p is None:
            g2 = pick_2_gpus()
            if g2 is not None:
                gpus = g2
                env = os.environ.copy()
                env.update(
                    CUDA_VISIBLE_DEVICES="%d,%d" % (g2[0], g2[1]),
                    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                    PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                    OMP_NUM_THREADS="2",
                    NCCL_DEBUG="WARN",
                    LD_LIBRARY_PATH="/data/pxchen/envs/jepa-wam/lib:" + env.get("LD_LIBRARY_PATH", ""),
                )
                fh = open(OUT / "train.log", "a")
                p = subprocess.Popen(
                    [TORCHRUN, "--standalone", "--nproc_per_node=2", "--master_port=29616", SCRIPT],
                    env=env, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                )
                log("LAUNCH 2-GPU DDP on GPUs %s (pid=%d)" % (g2, p.pid))
        save_st("RUNNING" if p else "WAITING_FOR_2_GPUS")
        time.sleep(POLL_SEC)

if __name__ == "__main__":
    main()
