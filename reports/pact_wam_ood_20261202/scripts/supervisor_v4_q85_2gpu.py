"""Pure-CPU 2-GPU watchdog for clean_eager_v4_q85_20261202: Light274 (GPU 5) + BG289 (GPU 7)."""
import json, os, signal, subprocess, sys, time
from pathlib import Path

R = Path("/data/pxchen/PACT-WAM")
BASE = R / "evaluate_results/clean_eager_v4_q85_20261202"
ORIG = R / "evaluate_results/compiled_plana_20261130"
PY = "/data/pxchen/envs/jepa-wam/bin/python"

ARMS = [
    dict(name="light274_planA_v4_q85", mode="planA_v4_q85", manifest=BASE / "manifest_light274.json", pref_gpu=1, total=274),
    dict(name="bg289_planA_v4_q85",    mode="planA_v4_q85", manifest=BASE / "manifest_bg289.json",    pref_gpu=2, total=289),
]
ALLOWED_GPUS = [1, 2, 3, 4, 7, 0, 5, 6]
MIN_FREE_MIB = 19000
POLL_SEC = 45
MAX_RESTARTS = 12

sys.path.insert(0, str(ORIG))
from supervisor_3gpu import query_gpus, build_hydra_args

def log(msg):
    line = "[%s] %s" % (time.strftime("%F %T"), msg)
    print(line, flush=True)
    with open(BASE / "supervisor.log", "a") as fh:
        fh.write(line + "\n")

def pick_gpu(pref_gpu, used_by_us):
    info = query_gpus()
    if pref_gpu not in used_by_us and pref_gpu in info and info[pref_gpu][1] >= MIN_FREE_MIB:
        return pref_gpu
    cands = [(info[g][1], g) for g in ALLOWED_GPUS if g not in used_by_us and g in info and info[g][1] >= MIN_FREE_MIB]
    if not cands:
        return None
    cands.sort(reverse=True)
    return cands[0][1]

def launch(arm, g):
    out = BASE / arm["name"]
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        CP_BASE=str(BASE), CP_OUT=str(out), CP_MANIFEST=str(arm["manifest"]),
        CP_MODE=arm["mode"], CP_GPU=str(g),
        PYTHONPATH=":".join(map(str, [BASE, R, R / "src", "/data/pxchen/LIBERO-plus"])),
        LIBERO_CONFIG_PATH="/data/pxchen/FastWAM/.libero_plus_config",
        DIFFSYNTH_MODEL_BASE_PATH="/data/pxchen/FastWAM/checkpoints",
        DIFFSYNTH_SKIP_DOWNLOAD="true", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        LD_LIBRARY_PATH="/data/pxchen/envs/jepa-wam/lib:" + env.get("LD_LIBRARY_PATH", ""),
    )
    fh = open(out / "worker.log", "a")
    p = subprocess.Popen([PY, "-u", str(BASE / "worker_clean_v4_q85.py"), *build_hydra_args(out)],
                         cwd=str(R), env=env, stdout=fh, stderr=subprocess.STDOUT)
    log("LAUNCH %s on GPU %d (pid=%d)" % (arm["name"], g, p.pid))
    return p, fh

def main():
    started = time.monotonic()
    state = {a["name"]: dict(pid=None, gpu=None, restarts=0, state="pending", completed=0, total=a["total"], last_error=None) for a in ARMS}
    procs = {}
    fhs = {}

    def save(overall):
        for a in ARMS:
            nm = a["name"]
            pt = BASE / nm / "per_task"
            state[nm]["completed"] = len(list(pt.glob("task*_seed7.json"))) if pt.exists() else 0
        tmp = BASE / "supervisor_status.json.tmp"
        tmp.write_text(json.dumps(dict(overall=overall, pid=os.getpid(), time=time.strftime("%F %T"),
                                       elapsed_s=round(time.monotonic()-started, 1), arms=state), indent=2))
        tmp.replace(BASE / "supervisor_status.json")

    def on_sig(s, f):
        for p in procs.values():
            if p and p.poll() is None:
                p.terminate()
        save("STOPPED")
        sys.exit(0)
    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)

    while True:
        # 1. Poll running arms
        for a in ARMS:
            nm = a["name"]
            p = procs.get(nm)
            if p is not None:
                rc = p.poll()
                if rc is not None:
                    fhs[nm].close()
                    del procs[nm]; del fhs[nm]
                    old_g = state[nm]["gpu"]
                    state[nm]["pid"] = None; state[nm]["gpu"] = None
                    if (BASE / nm / "summary.json").exists():
                        state[nm]["state"] = "complete"
                        log("COMPLETE %s (freed GPU %s)" % (nm, old_g))
                    else:
                        state[nm]["restarts"] += 1
                        state[nm]["last_error"] = "rc=%d on gpu=%s" % (rc, old_g)
                        if state[nm]["restarts"] > MAX_RESTARTS:
                            state[nm]["state"] = "failed_max_restarts"
                            log("FAILED_MAX_RESTARTS %s" % nm)
                        else:
                            state[nm]["state"] = "restarting"
                            log("CRASH %s (%s), restart #%d" % (nm, state[nm]["last_error"], state[nm]["restarts"]))

        # 2. Launch pending / restarting arms
        used_by_us = {state[nm]["gpu"] for nm in state if state[nm]["gpu"] is not None}
        for a in ARMS:
            nm = a["name"]
            if (BASE / nm / "summary.json").exists():
                state[nm]["state"] = "complete"
                continue
            if state[nm]["state"] in ("pending", "restarting", "waiting_for_idle_gpu"):
                g = pick_gpu(a["pref_gpu"], used_by_us)
                if g is not None:
                    p, fh = launch(a, g)
                    procs[nm] = p; fhs[nm] = fh
                    state[nm]["pid"] = p.pid; state[nm]["gpu"] = g; state[nm]["state"] = "running"
                    used_by_us.add(g)
                else:
                    state[nm]["state"] = "waiting_for_idle_gpu"
                    log("WAIT_IDLE_GPU %s (no GPU >= %d MiB free)" % (nm, MIN_FREE_MIB))

        all_done = all(state[a["name"]]["state"] == "complete" for a in ARMS)
        any_failed = any(state[a["name"]]["state"] == "failed_max_restarts" for a in ARMS)
        if all_done:
            save("COMPLETE")
            log("ALL_ARMS_COMPLETE")
            break
        if any_failed and not procs:
            save("FAILED")
            break
        save("RUNNING")
        time.sleep(POLL_SEC)

if __name__ == "__main__":
    main()
