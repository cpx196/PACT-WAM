import json, os, signal, subprocess, sys, time
from pathlib import Path

R = Path("/data/pxchen/PACT-WAM")
BASE = R / "evaluate_results/clean_eager_v5_q90_ood34_20261203"
ORIG = R / "evaluate_results/compiled_plana_20261130"
PY = "/data/pxchen/envs/jepa-wam/bin/python"

ARMS = [
    dict(name="robotinit393_baseline",     mode="baseline",     manifest=BASE / "manifest_robotinit393.json", pref_gpu=0, total=393, adopt_pid=2064728),
    dict(name="robotinit393_planA_v5_q90", mode="planA_v5_q90", manifest=BASE / "manifest_robotinit393.json", pref_gpu=2, total=393, adopt_pid=2065630),
]
ALLOWED_GPUS = [0, 2, 1, 3, 4, 7]
MIN_FREE_MIB = 19000
POLL_SEC = 45
MAX_RESTARTS = 12

sys.path.insert(0, str(ORIG))
from supervisor_3gpu import query_gpus, build_hydra_args

def log(msg):
    line = "[%s] %s" % (time.strftime("%F %T"), msg)
    print(line, flush=True)
    with open(BASE / "supervisor_robotinit.log", "a") as fh:
        fh.write(line + "\n")

def pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        # check not zombie
        st = Path("/proc/%d/stat" % pid).read_text().split()
        return st[2] != "Z"
    except Exception:
        return False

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
        [PY, "-u", str(BASE / "worker_clean_v5_q90_ood34.py"), *build_hydra_args(out)],
        cwd=str(R), env=env, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
    )
    log("LAUNCH %s on GPU %d (pid=%d)" % (arm["name"], g, p.pid))
    return p, fh

def main():
    started = time.monotonic()
    states, procs, fhs = {}, {}, {}
    for a in ARMS:
        nm = a["name"]
        if (BASE / nm / "summary.json").exists():
            states[nm] = dict(pid=None, gpu=None, restarts=0, state="complete", completed=a["total"], total=a["total"], last_error=None)
        elif pid_alive(a["adopt_pid"]):
            states[nm] = dict(pid=a["adopt_pid"], gpu=a["pref_gpu"], restarts=0, state="running", completed=0, total=a["total"], last_error=None)
            log("ADOPT %s live pid=%d on GPU %d" % (nm, a["adopt_pid"], a["pref_gpu"]))
        else:
            states[nm] = dict(pid=None, gpu=None, restarts=0, state="pending", completed=0, total=a["total"], last_error=None)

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
        tmp = BASE / "supervisor_robotinit_status.json.tmp"
        tmp.write_text(json.dumps(dict(overall=overall, pid=os.getpid(), time=time.strftime("%F %T"),
                                       elapsed_s=round(time.monotonic()-started, 1), arms=states), indent=2))
        tmp.replace(BASE / "supervisor_robotinit_status.json")

    def on_sig(s, f):
        log("SIGNAL %d received; terminating active workers." % s)
        for nm in list(states):
            pid = states[nm]["pid"]
            if pid and pid_alive(pid):
                try: os.kill(pid, signal.SIGTERM)
                except Exception: pass
        save("STOPPED")
        sys.exit(0)
    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)

    while True:
        for a in ARMS:
            nm = a["name"]
            if states[nm]["state"] == "running":
                p = procs.get(nm)
                exited = (p.poll() is not None) if p is not None else (not pid_alive(states[nm]["pid"]))
                if exited:
                    rc = p.returncode if p is not None else -1
                    if nm in fhs:
                        fhs[nm].close(); del fhs[nm]; del procs[nm]
                    old_g = states[nm]["gpu"]
                    states[nm]["pid"] = None; states[nm]["gpu"] = None
                    if (BASE / nm / "summary.json").exists():
                        states[nm]["state"] = "complete"
                        log("COMPLETE %s (freed GPU %s)" % (nm, old_g))
                    else:
                        states[nm]["restarts"] += 1
                        states[nm]["last_error"] = "rc=%s on gpu=%s" % (rc, old_g)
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
            log("ALL ROBOTINIT ARMS COMPLETE. Exiting.")
            break
        save("RUNNING")
        time.sleep(POLL_SEC)

if __name__ == "__main__":
    main()
