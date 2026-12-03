"""Pure-CPU 1-GPU watchdog for bg289_planA_v5_q90 (pref GPU 1, failover [1, 0, 4, 7], never touches GPU 2/3)."""
import json, os, signal, subprocess, sys, time
from pathlib import Path

R = Path("/data/pxchen/PACT-WAM")
BASE = R / "evaluate_results/clean_eager_v5_q90_20261202"
ORIG = R / "evaluate_results/compiled_plana_20261130"
PY = "/data/pxchen/envs/jepa-wam/bin/python"

ARM = dict(name="bg289_planA_v5_q90", mode="planA_v5_q90", manifest=BASE / "manifest_bg289.json", pref_gpu=1, total=289)
ALLOWED_GPUS = [1, 0, 4, 7]
MIN_FREE_MIB = 19000
POLL_SEC = 45
MAX_RESTARTS = 12

sys.path.insert(0, str(ORIG))
from supervisor_3gpu import query_gpus, build_hydra_args

def log(msg):
    line = "[%s] %s" % (time.strftime("%F %T"), msg)
    print(line, flush=True)
    with open(BASE / "supervisor_bg.log", "a") as fh:
        fh.write(line + "\n")

def pick_gpu():
    info = query_gpus()
    if ARM["pref_gpu"] in info and info[ARM["pref_gpu"]][1] >= MIN_FREE_MIB:
        return ARM["pref_gpu"]
    cands = [(info[g][1], g) for g in ALLOWED_GPUS if g in info and info[g][1] >= MIN_FREE_MIB]
    if not cands:
        return None
    cands.sort(reverse=True)
    return cands[0][1]

def launch(g):
    out = BASE / ARM["name"]
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        CP_BASE=str(BASE), CP_OUT=str(out), CP_MANIFEST=str(ARM["manifest"]),
        CP_MODE=ARM["mode"], CP_GPU=str(g),
        PYTHONPATH=":".join(map(str, [BASE, R, R / "src", "/data/pxchen/LIBERO-plus"])),
        LIBERO_CONFIG_PATH="/data/pxchen/FastWAM/.libero_plus_config",
        DIFFSYNTH_MODEL_BASE_PATH="/data/pxchen/FastWAM/checkpoints",
        DIFFSYNTH_SKIP_DOWNLOAD="true", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        LD_LIBRARY_PATH="/data/pxchen/envs/jepa-wam/lib:" + env.get("LD_LIBRARY_PATH", ""),
    )
    fh = open(out / "worker.log", "a")
    p = subprocess.Popen([PY, "-u", str(BASE / "worker_clean_v5_q90.py"), *build_hydra_args(out)],
                         cwd=str(R), env=env, stdout=fh, stderr=subprocess.STDOUT)
    log("LAUNCH %s on GPU %d (pid=%d)" % (ARM["name"], g, p.pid))
    return p, fh

def main():
    started = time.monotonic()
    st = dict(pid=None, gpu=None, restarts=0, state="pending", completed=0, total=ARM["total"], last_error=None)
    p = fh = None

    def save(overall):
        pt = BASE / ARM["name"] / "per_task"
        st["completed"] = len(list(pt.glob("task*_seed7.json"))) if pt.exists() else 0
        tmp = BASE / "supervisor_bg_status.json.tmp"
        tmp.write_text(json.dumps(dict(overall=overall, pid=os.getpid(), time=time.strftime("%F %T"),
                                       elapsed_s=round(time.monotonic()-started, 1), arm=st), indent=2))
        tmp.replace(BASE / "supervisor_bg_status.json")

    def on_sig(s, f):
        if p and p.poll() is None:
            p.terminate()
        save("STOPPED")
        sys.exit(0)
    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)

    while True:
        if p is not None:
            rc = p.poll()
            if rc is not None:
                fh.close(); p = None
                old_g = st["gpu"]; st["pid"] = None; st["gpu"] = None
                if (BASE / ARM["name"] / "summary.json").exists():
                    st["state"] = "complete"
                    log("COMPLETE %s (freed GPU %s)" % (ARM["name"], old_g))
                    save("COMPLETE")
                    break
                st["restarts"] += 1
                st["last_error"] = "rc=%d on gpu=%s" % (rc, old_g)
                if st["restarts"] > MAX_RESTARTS:
                    st["state"] = "failed_max_restarts"
                    save("FAILED")
                    break
                st["state"] = "restarting"
                log("CRASH %s (%s), restart #%d" % (ARM["name"], st["last_error"], st["restarts"]))
        if st["state"] in ("pending", "restarting", "waiting_for_idle_gpu"):
            g = pick_gpu()
            if g is not None:
                p, fh = launch(g)
                st["pid"] = p.pid; st["gpu"] = g; st["state"] = "running"
            else:
                st["state"] = "waiting_for_idle_gpu"
        save("RUNNING")
        time.sleep(POLL_SEC)

if __name__ == "__main__":
    main()
