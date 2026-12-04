"""Persistent setsid watchdog supervisor for Stage 3 16-step counterfactual data collection."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/data/pxchen/PACT-WAM")
OUT = Path("/data/pxchen/PACT-WAM/artifacts/ar2_16step_counterfactual_20261204")
PYTHON = "/data/pxchen/envs/jepa-wam/bin/python"
SCRIPT = str(OUT / "collect_cf_16step.py")
PREFERRED_GPUS = [2, 3, 0, 1]
MIN_FREE_MIB = 21000
MAX_RESTARTS = 8


def build_hydra_args():
    base_cmd = json.loads((ROOT / "evaluate_results/final025_closedloop_resume_gpu0_20261118/command.json").read_text())
    overrides = {
        "EVALUATION.output_dir": str(OUT / "native"),
        "EVALUATION.task_id": "2395",
        "seed": "7",
        "EVALUATION.vjepa2_ac.enabled": "true",
        "EVALUATION.vjepa2_ac.device": "cpu",
        "EVALUATION.vjepa2_ac.dtype": "float32",
        "EVALUATION.vjepa2_ac.repo_path": "/data/pxchen/vjepa2",
        "EVALUATION.vjepa2_ac.checkpoint_path": "/dev/null",
        "EVALUATION.vjepa2_ac.guidance.enabled": "false",
        "EVALUATION.visualize_future_video": "true",
        "EVALUATION.offload_text_encoder": "true",
        "model.load_text_encoder": "true",
    }
    args, seen = [], set()
    for a in base_cmd[3:]:
        k = a.split("=", 1)[0]
        if k in overrides:
            args.append(f"{k}={overrides[k]}")
            seen.add(k)
        else:
            args.append(a)
    for k, v in overrides.items():
        if k not in seen:
            args.append(f"{k}={v}")
    return args


def log(msg):
    line = "[%s] %s\n" % (time.strftime("%F %T"), msg)
    with open(OUT / "supervisor.log", "a") as f:
        f.write(line)
    print(line, end="", flush=True)


def save_status(obj):
    p = OUT / "supervisor_status.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(p)


def pick_gpu():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], text=True
    )
    free_map = {}
    for line in out.splitlines():
        idx, free = map(int, [x.strip() for x in line.split(",")])
        free_map[idx] = free
    for g in PREFERRED_GPUS:
        if free_map.get(g, 0) >= MIN_FREE_MIB:
            return g
    return None


def is_complete():
    st = OUT / "status.json"
    if not st.exists():
        return False
    try:
        return json.loads(st.read_text()).get("stage") == "COLLECT_COMPLETE"
    except Exception:
        return False


def main():
    child = None
    restarts = 0
    started = time.monotonic()
    hydra_args = build_hydra_args()

    def handle_sig(signum, frame):
        log("SIGNAL %d, terminating child" % signum)
        if child and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except Exception:
                child.kill()
        sys.exit(0)

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)

    while not is_complete():
        gpu = pick_gpu()
        if gpu is None:
            log("WAITING for free GPU (>=%d MiB)" % MIN_FREE_MIB)
            save_status(dict(overall="WAITING_GPU", pid=os.getpid(), restarts=restarts, time=time.strftime("%F %T")))
            time.sleep(30)
            continue

        env = os.environ.copy()
        env.pop("MUJOCO_EGL_DEVICE_ID", None)
        env.update(
            CF_OUTPUT=str(OUT),
            CF_GPU=str(gpu),
            CF_PREFERRED_GPUS="2,3,0,1",
            CF_TRAIN_PER_TASK="30",
            CF_VAL_PER_TASK="6",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
            MUJOCO_GL="egl",
            PYOPENGL_PLATFORM="egl",
            TZ="Asia/Shanghai",
            PYTHONUNBUFFERED="1",
            OMP_NUM_THREADS="4",
            TOKENIZERS_PARALLELISM="false",
            LIBERO_CONFIG_PATH="/data/pxchen/FastWAM/.libero_plus_config",
            DIFFSYNTH_MODEL_BASE_PATH="/data/pxchen/FastWAM/checkpoints",
            DIFFSYNTH_SKIP_DOWNLOAD="true",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            PYTHONPATH=":".join(map(str, [
                OUT, ROOT, ROOT / "src", "/data/pxchen/LIBERO-plus",
                ROOT / "artifacts/jepawam_deploy_smoke_20261009/python_deps",
            ])),
            LD_LIBRARY_PATH="/data/pxchen/envs/jepa-wam/lib:" + env.get("LD_LIBRARY_PATH", ""),
        )

        lf = open(OUT / "collect.log", "a")
        child = subprocess.Popen(
            [PYTHON, "-u", SCRIPT] + hydra_args,
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
        log("LAUNCH Stage 3 CF-16 collector on GPU %d (pid=%d)" % (gpu, child.pid))
        while child.poll() is None:
            st = {}
            if (OUT / "status.json").exists():
                try:
                    st = json.loads((OUT / "status.json").read_text())
                except Exception:
                    pass
            save_status(dict(
                overall="RUNNING",
                pid=os.getpid(),
                child_pid=child.pid,
                gpu=gpu,
                restarts=restarts,
                time=time.strftime("%F %T"),
                elapsed_s=round(time.monotonic() - started, 1),
                stage=st.get("stage"),
                completed_states=st.get("completed_states", 0),
                total_states=st.get("total_states", 360),
            ))
            time.sleep(20)
        rc = child.returncode
        lf.close()
        if is_complete():
            break
        restarts += 1
        log("CRASH rc=%d on GPU %d, restart #%d" % (rc, gpu, restarts))
        if restarts > MAX_RESTARTS:
            save_status(dict(overall="FAILED", restarts=restarts, last_rc=rc, time=time.strftime("%F %T")))
            sys.exit(1)
        time.sleep(10)

    log("ALL_COMPLETE")
    save_status(dict(overall="COMPLETE", pid=os.getpid(), restarts=restarts, elapsed_s=round(time.monotonic() - started, 1), time=time.strftime("%F %T")))


if __name__ == "__main__":
    main()
