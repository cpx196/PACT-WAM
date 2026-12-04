import json, os, signal, subprocess, sys, time
from pathlib import Path

R = Path("/data/pxchen/PACT-WAM")
BASE = R / "evaluate_results/clean_eager_v5_q90_ood34_20261203"
ORIG = R / "evaluate_results/compiled_plana_20261130"
PY = "/data/pxchen/envs/jepa-wam/bin/python"

ARMS = [
    dict(name="sensor449_baseline",     mode="baseline",     manifest=BASE / "manifest_sensor449.json", pref_gpu=1, total=449),
    dict(name="sensor449_planA_v5_q90", mode="planA_v5_q90", manifest=BASE / "manifest_sensor449.json", pref_gpu=3, total=449),
]
ALLOWED_GPUS = [1, 3, 4, 7, 0, 2]
MIN_FREE_MIB = 19000
POLL_SEC = 45
MAX_RESTARTS = 12

sys.path.insert(0, str(ORIG))
from supervisor_3gpu import query_gpus, build_hydra_args

def log(msg):
    line = "[%s] %s" % (time.strftime("%F %T"), msg)
    print(line, flush=True)
    with open(BASE / "supervisor_sensor.log", "a") as fh:
        fh.write(line + "\n")

def pick_gpu(pref_gpu, used_by_us):
    info = query_gpus()
    if pref_gpu in info and pref_gpu not in used_by_us and info[pref_gpu][1] >= MIN_FREE_MIB:
        return pref_gpu
    cands = [(info[g][1], g) for g in ALLOWED_GPUS if g in info and g not in used_by_us and info[g][1] >= MIN_FREE_MIB]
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
        MAGICK_THREAD_LIMIT="1",
        PYTHONPATH=":".join(map(str, [BASE, R, R / "src", "/data/pxchen/LIBERO-plus"])),
        LIBERO_CONFIG_PATH="/data/pxchen/FastWAM/.libero_plus_config",
        DIFFSYNTH_MODEL_BASE_PATH="/data/pxchen/FastWAM/checkpoints",
        DIFFSYNTH_SKIP_DOWNLOAD="true", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        LD_LIBRARY_PATH="/data/pxchen/envs/jepa-wam/lib:" + env.get("LD_LIBRARY_PATH", ""),
    )
    fh = open(out / "worker.log", "a")
    p = subprocess.Popen(
        [PY, "-u", str(BASE / "worker_clean_v5_q90_sensor_optA.py"), *build_hydra_args(out)],
        cwd=str(R), env=env, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
    )
    log("LAUNCH %s on GPU %d (pid=%d)" % (arm["name"], g, p.pid))
    return p, fh

def main():
    started = time.monotonic()
    states, procs, fhs = {}, {}, {}
    for a in ARMS:
        nm = a["name"]
        done_already = (BASE / nm / "summary.json").exists()
        states[nm] = dict(
            pid=None, gpu=None, restarts=0,
            state="complete" if done_already else "pending",
            completed=a["total"] if done_already else 0,
            total=a["total"], last_error=None,
        )

    def save(overall):
        for a in ARMS:
            nm = a["name"]
            pt = BASE / nm / "per_task"
            states[nm]["completed"] = len(list(pt.glob("task*_seed7.json"))) if pt.exists() else 0
            pp = BASE / nm / "progress.json"
            if pp.exists():
                try:
                    pr = json.loads(pp.read_text())
                    states[nm]["successes"] = pr.get("successes")
                    states[nm]["success_rate"] = pr.get("success_rate")
                    states[nm]["trigger_rate"] = pr.get("trigger_rate")
                    states[nm]["thr"] = pr.get("thr")
                except Exception:
                    pass
        tmp = BASE / "supervisor_sensor_status.json.tmp"
        tmp.write_text(json.dumps(dict(overall=overall, pid=os.getpid(), time=time.strftime("%F %T"),
                                       elapsed_s=round(time.monotonic()-started, 1), arms=states), indent=2))
        tmp.replace(BASE / "supervisor_sensor_status.json")

    def on_sig(s, f):
        log("SIGNAL %d received; terminating sensor workers." % s)
        for nm, p in list(procs.items()):
            if p and p.poll() is None:
                p.terminate()
        save("STOPPED")
        sys.exit(0)
    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)

    while True:
        for a in ARMS:
            nm = a["name"]
            p = procs.get(nm)
            if p is not None:
                rc = p.poll()
                if rc is not None:
                    fhs[nm].close(); del fhs[nm]; del procs[nm]
                    old_g = states[nm]["gpu"]
                    states[nm]["pid"] = None; states[nm]["gpu"] = None
                    if (BASE / nm / "summary.json").exists():
                        states[nm]["state"] = "complete"
                        log("COMPLETE %s (freed GPU %s)" % (nm, old_g))
                    else:
                        states[nm]["restarts"] += 1
                        states[nm]["last_error"] = "rc=%d on gpu=%s" % (rc, old_g)
                        if states[nm]["restarts"] > MAX_RESTARTS:
                            states[nm]["state"] = "failed_max_restarts"
                            log("FAILED %s max restarts exceeded" % nm)
                        else:
                            states[nm]["state"] = "restarting"
                            log("CRASH %s (%s), restart #%d" % (nm, states[nm]["last_error"], states[nm]["restarts"]))
        used_by_us = {states[a["name"]]["gpu"] for a in ARMS if states[a["name"]]["gpu"] is not None}
        for a in ARMS:
            nm = a["name"]
            if states[nm]["state"] in ("pending", "restarting", "waiting_for_idle_gpu"):
                g = pick_gpu(a["pref_gpu"], used_by_us)
                if g is not None:
                    p, fh = launch(a, g)
                    procs[nm] = p; fhs[nm] = fh
                    states[nm]["pid"] = p.pid; states[nm]["gpu"] = g; states[nm]["state"] = "running"
                    used_by_us.add(g)
                    time.sleep(3)
                else:
                    states[nm]["state"] = "waiting_for_idle_gpu"
        if all(states[a["name"]]["state"] == "complete" for a in ARMS):
            save("COMPLETE")
            log("ALL SENSOR ARMS COMPLETE. Exiting.")
            break
        save("RUNNING")
        time.sleep(POLL_SEC)

if __name__ == "__main__":
    main()
