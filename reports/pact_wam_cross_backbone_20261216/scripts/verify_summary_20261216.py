#!/usr/bin/env python3
"""Recompute and verify all 2026-12-16 cross-backbone & long-horizon PACT-WAM metrics directly from per_task JSONs."""
import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def mcnemar_exact(g: int, l: int) -> float:
    n = g + l
    if n == 0:
        return 1.0
    k = min(g, l)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, p), 6)


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def load_tasks(dirs, pool: ThreadPoolExecutor):
    if isinstance(dirs, (str, Path)):
        dirs = [dirs]
    files = []
    for d in dirs:
        d = Path(d)
        pt = d / "per_task"
        files.extend(sorted(pt.glob("*.json")) if pt.exists() else sorted(d.glob("task_*.json")))
    tasks = {}
    for rec in pool.map(_read_json, files):
        if not rec:
            continue
        tid = rec.get("task", rec.get("task_id"))
        if tid is not None:
            tasks[int(tid)] = rec
    return tasks


def is_succ(rec) -> bool:
    return bool(rec.get("success", False))


def get_wall(rec):
    for k in ("wall_s", "seconds", "elapsed_s", "time_s", "episode_wall_s"):
        if k in rec and rec[k] is not None:
            return float(rec[k])
    return None


def get_trig_stats(rec):
    rp = rec.get("replans", rec.get("n_replans"))
    tr = rec.get("trigger_count", rec.get("n_triggers", rec.get("triggers")))
    acc = rec.get("accepted_count", rec.get("n_accepted", rec.get("accepted")))
    rb = rec.get("rollback_count", rec.get("n_rollbacks", rec.get("rollbacks")))
    if tr is None and acc is not None and rb is not None:
        tr = acc + rb
    return rp, tr, acc, rb


def summarize_pair(name, base_dirs, pact_dirs, pool, check_sha=False, per_scene=False):
    b = load_tasks(base_dirs, pool)
    p = load_tasks(pact_dirs, pool)
    tids = sorted(set(b.keys()) & set(p.keys()))
    assert len(tids) > 0, f"No paired tasks for {name}: base={len(b)}, pact={len(p)}"
    b_ok = sum(1 for t in tids if is_succ(b[t]))
    p_ok = sum(1 for t in tids if is_succ(p[t]))
    gains = [t for t in tids if (not is_succ(b[t])) and is_succ(p[t])]
    losses = [t for t in tids if is_succ(b[t]) and (not is_succ(p[t]))]
    b_walls = [w for t in tids if (w := get_wall(b[t])) is not None]
    p_walls = [w for t in tids if (w := get_wall(p[t])) is not None]
    tot_rp = tot_tr = tot_acc = tot_rb = 0
    t0_tot = t0_flip = 0
    t0_sha_match = t0_sha_tot = 0
    for t in tids:
        rp, tr, acc, rb = get_trig_stats(p[t])
        if rp is not None:
            tot_rp += int(rp)
        if tr is not None:
            tot_tr += int(tr)
        if acc is not None:
            tot_acc += int(acc)
        if rb is not None:
            tot_rb += int(rb)
        if tr == 0:
            t0_tot += 1
            if is_succ(b[t]) != is_succ(p[t]):
                t0_flip += 1
            if check_sha:
                bsha = b[t].get("action_sha256")
                psha = p[t].get("action_sha256")
                if bsha and psha:
                    t0_sha_tot += 1
                    if bsha == psha:
                        t0_sha_match += 1
    n = len(tids)
    res = {
        "n_paired": n,
        "base_success": b_ok,
        "base_sr_pct": round(100.0 * b_ok / n, 2),
        "pact_success": p_ok,
        "pact_sr_pct": round(100.0 * p_ok / n, 2),
        "delta_pp": round(100.0 * (p_ok - b_ok) / n, 2),
        "gains": len(gains),
        "losses": len(losses),
        "net": len(gains) - len(losses),
        "mcnemar_p": mcnemar_exact(len(gains), len(losses)),
        "gain_tids": gains,
        "loss_tids": losses,
        "base_avg_wall_s": round(sum(b_walls) / len(b_walls), 2) if b_walls else None,
        "pact_avg_wall_s": round(sum(p_walls) / len(p_walls), 2) if p_walls else None,
        "trigger_rate_pct": round(100.0 * tot_tr / tot_rp, 2) if tot_rp else None,
        "total_replans": tot_rp or None,
        "total_triggers": tot_tr or None,
        "total_accepted": tot_acc or None,
        "total_rollbacks": tot_rb or None,
        "t0_tasks": t0_tot,
        "t0_flips": t0_flip,
    }
    if check_sha and t0_sha_tot:
        res["t0_sha_match"] = t0_sha_match
        res["t0_sha_total"] = t0_sha_tot
    if per_scene:
        scenes = {}
        for t in tids:
            sc = p[t].get("base_task") or b[t].get("base_task") or "UNKNOWN"
            st = scenes.setdefault(sc, {"n": 0, "base": 0, "pact": 0, "g": 0, "l": 0})
            st["n"] += 1
            bs, ps = is_succ(b[t]), is_succ(p[t])
            if bs:
                st["base"] += 1
            if ps:
                st["pact"] += 1
            if (not bs) and ps:
                st["g"] += 1
            if bs and (not ps):
                st["l"] += 1
        res["per_scene"] = dict(sorted(scenes.items()))
    sha_str = f" | sha={t0_sha_match}/{t0_sha_tot}" if (check_sha and t0_sha_tot) else ""
    tr_str = f" | tr={res['trigger_rate_pct']}%" if res["trigger_rate_pct"] is not None else ""
    print(
        f"{name:38s} | N={n:4d} | {b_ok:4d} ({res['base_sr_pct']:5.2f}%) -> "
        f"{p_ok:4d} ({res['pact_sr_pct']:5.2f}%) | +{len(gains):2d}/-{len(losses):2d} "
        f"({res['delta_pp']:+6.2f} pp) | p={res['mcnemar_p']:.5f} | t0={t0_flip}/{t0_tot}{sha_str}{tr_str}"
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data/pxchen/PACT-WAM")
    ap.add_argument("--fasterwam-root", default="/data/pxchen/fasterwam_sandbox")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "summary_20261216.json"))
    args = ap.parse_args()

    er = Path(args.root) / "evaluate_results"
    fwr = Path(args.fasterwam_root) / "results"

    with ThreadPoolExecutor(max_workers=24) as pool:
        summary = {
            "generated_date": "2026-12-16",
            "protocol": {
                "seed": 7,
                "wait_steps": 30,
                "max_steps": 700,
                "allow_tf32": False,
                "unified_v61_gate": {
                    "stall_rp": 4,
                    "stall_tr_mm": 10.0,
                    "stall_rot_deg": 5.0,
                    "stall_grip_delta": 0.015,
                    "stall_q": [0.85, 0.15],
                    "mov_q": [0.90, 0.10],
                    "mov_streak": 2,
                    "online_win": 400,
                    "online_min": 50,
                    "post_k": 15,
                    "lr": 0.04,
                    "r_stall": 0.35,
                    "r_mov": 0.18,
                    "margin_drop": 0.05,
                    "dcos_min": 0.0,
                },
            },
            "replan8_fastwam": {
                "bg289_v61": summarize_pair(
                    "FastWAM rp8 BG289 v6.1",
                    er / "bg289_clean_eager_20261130/bg289_baseline_eager",
                    er / "overnight_rp8_v61_20261216/fastwam_bg289_v61",
                    pool,
                ),
                "bg289_v5": summarize_pair(
                    "FastWAM rp8 BG289 v5 (q90/q10)",
                    er / "bg289_clean_eager_20261130/bg289_baseline_eager",
                    er / "clean_eager_v5_q90_20261202/bg289_planA_v5_q90",
                    pool,
                ),
                "bg289_v4": summarize_pair(
                    "FastWAM rp8 BG289 v4 (q85/q15)",
                    er / "bg289_clean_eager_20261130/bg289_baseline_eager",
                    er / "clean_eager_v4_q85_20261202/bg289_planA_v4_q85",
                    pool,
                ),
                "light274_v61": summarize_pair(
                    "FastWAM rp8 Light274 v6.1",
                    er / "light274_full_diag_20261129/arm0_baseline",
                    [
                        er / "overnight_rp8_v61_20261216/fastwam_light274_v61_shardA",
                        er / "overnight_rp8_v61_20261216/fastwam_light274_v61_shardB",
                    ],
                    pool,
                ),
                "light274_v5": summarize_pair(
                    "FastWAM rp8 Light274 v5 (q90/q10)",
                    er / "light274_full_diag_20261129/arm0_baseline",
                    er / "clean_eager_v5_q90_20261202/light274_planA_v5_q90",
                    pool,
                ),
                "light274_v4": summarize_pair(
                    "FastWAM rp8 Light274 v4 (q85/q15)",
                    er / "light274_full_diag_20261129/arm0_baseline",
                    er / "clean_eager_v4_q85_20261202/light274_planA_v4_q85",
                    pool,
                ),
            },
            "replan8_fasterwam_joint": {
                "bg289_v61": summarize_pair(
                    "Faster-WAM joint rp8 BG289 v6.1",
                    fwr / "bg289_joint_rp8",
                    fwr / "overnight_fw_bg289_joint_v61",
                    pool,
                    check_sha=True,
                ),
                "bg289_joint_stall_ablation": summarize_pair(
                    "Faster-WAM joint rp8 BG289 stall_abl",
                    fwr / "bg289_joint_rp8",
                    fwr / "pact_bg289_joint_stall_fwcf",
                    pool,
                    check_sha=True,
                ),
                "light274_v61": summarize_pair(
                    "Faster-WAM joint rp8 Light274 v6.1",
                    fwr / "light274_joint_rp8",
                    fwr / "overnight_fw_light274_joint_v61",
                    pool,
                    check_sha=True,
                    per_scene=True,
                ),
            },
            "replan16_fastwam_ar16": {
                "light274_k15_lr004": summarize_pair(
                    "FastWAM rp16 Light274 AR16 v6.1 K15",
                    er / "eval16_v61_20261204/light274_base_rp16",
                    [
                        er / "eval16_v61_20261204/light274_k15_lr004_a",
                        er / "eval16_v61_20261204/light274_k15_lr004_b",
                    ],
                    pool,
                ),
                "bg289_k15_lr004": summarize_pair(
                    "FastWAM rp16 BG289 AR16 v6.1 K15",
                    er / "eval16_v61_20261204/bg289_base_rp16",
                    [
                        er / "eval16_v61_20261204/bg289_k15_lr004_a",
                        er / "eval16_v61_20261204/bg289_k15_lr004_b",
                    ],
                    pool,
                ),
                "bg289_k8_lr008": summarize_pair(
                    "FastWAM rp16 BG289 AR16 v6.1 K8",
                    er / "eval16_v61_20261204/bg289_base_rp16",
                    [
                        er / "eval16_v61_20261204/bg289_k8_lr008_a",
                        er / "eval16_v61_20261204/bg289_k8_lr008_b",
                    ],
                    pool,
                ),
                "sn449_v61": summarize_pair(
                    "FastWAM rp16 SN449 AR16 v6.1",
                    [
                        er / "eval16_ol_sn_20261206/sn449_base_3a",
                        er / "eval16_ol_sn_20261206/sn449_base_3b",
                        er / "eval16_ol_sn_20261206/sn449_base_3c",
                    ],
                    [
                        er / "eval16_ol_sn_20261206/sn449_v61_3a",
                        er / "eval16_ol_sn_20261206/sn449_v61_3b",
                        er / "eval16_ol_sn_20261206/sn449_v61_3c",
                    ],
                    pool,
                ),
                "ol312_v61": summarize_pair(
                    "FastWAM rp16 OL312 AR16 v6.1",
                    [
                        er / "eval16_ol_sn_20261206/ol312_base_3a",
                        er / "eval16_ol_sn_20261206/ol312_base_3b",
                        er / "eval16_ol_sn_20261206/ol312_base_3c",
                    ],
                    [
                        er / "eval16_ol_sn_20261206/ol312_v61_3a",
                        er / "eval16_ol_sn_20261206/ol312_v61_3b",
                        er / "eval16_ol_sn_20261206/ol312_v61_3c",
                    ],
                    pool,
                ),
            },
            "replan16_cross_suite_1655": {
                "spatial_bg258": summarize_pair(
                    "CrossSuite Spatial BG258",
                    er / "eval16_crosssuite_20261206/spatial_bg258_base",
                    er / "eval16_crosssuite_20261206/spatial_bg258_v61",
                    pool,
                ),
                "spatial_light292": summarize_pair(
                    "CrossSuite Spatial Light292",
                    er / "eval16_crosssuite_20261206/spatial_light292_base",
                    er / "eval16_crosssuite_20261206/spatial_light292_v61",
                    pool,
                ),
                "object_bg248": summarize_pair(
                    "CrossSuite Object BG248",
                    er / "eval16_crosssuite_20261206/object_bg248_base",
                    er / "eval16_crosssuite_20261206/object_bg248_v61",
                    pool,
                ),
                "object_light297": summarize_pair(
                    "CrossSuite Object Light297",
                    er / "eval16_crosssuite_20261206/object_light297_base",
                    er / "eval16_crosssuite_20261206/object_light297_v61",
                    pool,
                ),
                "goal_bg281": summarize_pair(
                    "CrossSuite Goal BG281",
                    er / "eval16_crosssuite_20261206/goal_bg281_base",
                    er / "eval16_crosssuite_20261206/goal_bg281_v61",
                    pool,
                ),
                "goal_light279": summarize_pair(
                    "CrossSuite Goal Light279",
                    er / "eval16_crosssuite_20261206/goal_light279_base",
                    er / "eval16_crosssuite_20261206/goal_light279_v61",
                    pool,
                ),
            },
            "replan10_sanity_45": {
                "fastwam_bg45_ar3_m02": summarize_pair(
                    "FastWAM rp10 BG45 AR3 m02",
                    er / "replan_sweep_20261209/bg45_rp10",
                    er / "iter_gate_20261215/r1_fwam_rp10_ar3_m02_bg45",
                    pool,
                ),
                "fastwam_light45_ar3_m02": summarize_pair(
                    "FastWAM rp10 Light45 AR3 m02",
                    er / "replan_sweep_20261209/lt45_rp10",
                    er / "iter_gate_20261215/r1_fwam_rp10_ar3_m02_lt45",
                    pool,
                ),
                "fasterwam_bg45_joint_rp10": summarize_pair(
                    "Faster-WAM joint rp10 BG45",
                    fwr / "bg45_joint_rp10",
                    fwr / "r2_fw_rp10_v62_bg45",
                    pool,
                ),
                "fasterwam_bg45_onepass_stall": summarize_pair(
                    "Faster-WAM onepass_stall rp8 BG45",
                    fwr / "bg45_onepass_rp8",
                    fwr / "pact_bg45_onepass_stall",
                    pool,
                ),
            },
        }

    cs = summary["replan16_cross_suite_1655"]
    cs_n = sum(v["n_paired"] for v in cs.values())
    cs_b = sum(v["base_success"] for v in cs.values())
    cs_p = sum(v["pact_success"] for v in cs.values())
    cs_g = sum(v["gains"] for v in cs.values())
    cs_l = sum(v["losses"] for v in cs.values())
    summary["replan16_cross_suite_1655"]["total_1655"] = {
        "n_paired": cs_n,
        "base_success": cs_b,
        "base_sr_pct": round(100.0 * cs_b / cs_n, 2),
        "pact_success": cs_p,
        "pact_sr_pct": round(100.0 * cs_p / cs_n, 2),
        "delta_pp": round(100.0 * (cs_p - cs_b) / cs_n, 2),
        "gains": cs_g,
        "losses": cs_l,
        "net": cs_g - cs_l,
    }
    print(
        f"{'CrossSuite TOTAL':38s} | N={cs_n:4d} | {cs_b:4d} ({100*cs_b/cs_n:5.2f}%) -> "
        f"{cs_p:4d} ({100*cs_p/cs_n:5.2f}%) | +{cs_g:2d}/-{cs_l:2d} ({100*(cs_p-cs_b)/cs_n:+6.2f} pp)"
    )

    out_path = Path(args.out)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("Wrote:", out_path, f"({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
