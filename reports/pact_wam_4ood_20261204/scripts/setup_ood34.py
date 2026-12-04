import json, re, random, shutil
from pathlib import Path
from libero.libero import benchmark

OLD = Path("/data/pxchen/PACT-WAM/evaluate_results/clean_eager_v5_q90_20261202")
NEW = Path("/data/pxchen/PACT-WAM/evaluate_results/clean_eager_v5_q90_ood34_20261203")
shutil.copy2(OLD / "egl_map.json", NEW / "egl_map.json")
shutil.copy2(OLD / "fastwam_ar2_eval.py", NEW / "fastwam_ar2_eval.py")
shutil.copy2(OLD / "worker_clean_v5_q90.py", NEW / "worker_clean_v5_q90_ood34.py")

wp = NEW / "worker_clean_v5_q90_ood34.py"
txt = wp.read_text()
old_fn = (
    "def clean_ood_description(desc):\n"
    "    return re.sub(r\"\\s+(?:light|table|tb)\\s+\\d+\\s*$\", \"\", str(desc).strip(), flags=re.I)"
)
new_fn = (
    "def clean_ood_description(desc):\n"
    "    s = str(desc).strip()\n"
    "    s = re.sub(r\"\\s+view(?:\\s+[-+]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)){5}\\s+initstate\\s+\\d+(?:\\s+noise\\s+\\d+)?\\s*$\", \"\", s, flags=re.I)\n"
    "    s = re.sub(r\"\\s+(?:light|table|tb)\\s+\\d+\\s*$\", \"\", s, flags=re.I)\n"
    "    return s.strip()"
)
assert old_fn in txt, "old clean_ood_description not found!"
wp.write_text(txt.replace(old_fn, new_fn, 1))
print("Patched worker_clean_v5_q90_ood34.py OK.")

def clean_ood_description(desc):
    s = str(desc).strip()
    s = re.sub(r"\s+view(?:\s+[-+]?(?:\d+(?:\.\d*)?|\.\d+)){5}\s+initstate\s+\d+(?:\s+noise\s+\d+)?\s*$", "", s, flags=re.I)
    s = re.sub(r"\s+(?:light|table|tb)\s+\d+\s*$", "", s, flags=re.I)
    return s.strip()

DEFAULT_PROMPT = "A video recorded from a robot\x27s point of view executing the following instruction: {task}"
t5_path = "/data/pxchen/PACT-WAM/evaluate_results/demo_sixarm_diag_20261118/all_task_contexts_manifest.json"
t5_man = json.loads(Path(t5_path).read_text())
cached = set(t5_man["reused_prompts"] + t5_man["new_gpu_prompts"])

cls = json.loads(Path("/data/pxchen/LIBERO-plus/libero/libero/benchmark/task_classification.json").read_text())["libero_10"]
suite = benchmark.get_benchmark_dict()["libero_10"]()

def build_manifest(cat_name, out_name):
    cases = []
    for tid, it in enumerate(cls):
        if it["category"] != cat_name:
            continue
        t = suite.get_task(tid)
        cleaned = clean_ood_description(t.language)
        full_prompt = DEFAULT_PROMPT.format(task=cleaned)
        assert full_prompt in cached, "MISSING PROMPT for tid=%d: %r -> %r" % (tid, t.language, full_prompt)
        base_task = re.sub(r"_view_.*$", "", it["name"])
        cases.append({
            "task": tid,
            "name": it["name"],
            "base_task": base_task,
            "category": cat_name,
            "difficulty_level": it.get("difficulty_level"),
        })
    rng = random.Random(7)
    rng.shuffle(cases)
    man = {
        "seed": 7,
        "category": cat_name,
        "total": len(cases),
        "t5_cache_manifest": t5_path,
        "cases": cases,
    }
    (NEW / out_name).write_text(json.dumps(man, indent=2))
    print("Wrote %s: total=%d, 100%% T5 cache verified, first3=%s" % (out_name, len(cases), [c["task"] for c in cases[:3]]))

build_manifest("Sensor Noise", "manifest_sensor449.json")
build_manifest("Robot Initial States", "manifest_robotinit393.json")
