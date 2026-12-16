# PACT-WAM Cross-Backbone & Long-Horizon Report (2026-12-16)

This report consolidates all verified PACT-WAM evaluations completed between **2026-12-04 and 2026-12-16**, spanning:
1. **Cross-backbone unified `replan=8` (`v6.1`)** across **FastWAM** and **Faster-WAM** (`AAAI 2027 SparseMoT`, pure `infer_joint`, `1,126` paired episodes), plus operating-point sensitivity (`v4 / v5 / v6.1`) and rotation-aware stall ablation (`rot<5°`).
2. **Edge long-horizon `replan=16` (`AR16`, `v6.1`)** across LIBERO-10 (`Light274`, `BG289`, `SN449`, `OL312`) and **1,655 cross-suite tasks** (`LIBERO-Spatial / Object / Goal`, zero degradation).
3. **Official `replan=10` sanity checks** (`AR3` 12-step counterfactual predictor on `FastWAM` and `ar2_cf_fasterwam` on `Faster-WAM`).
4. **5-backbone architectural scope study** (`FastWAM`, `Faster-WAM` vs shared-trunk `Cosmos Policy`, `SANA-Robot`, `LingBot-VA`).

All numbers are recomputed directly from per-task JSON records via [`scripts/verify_summary_20261216.py`](scripts/verify_summary_20261216.py) and archived in [`summary_20261216.json`](summary_20261216.json).

---

## 1. Unified `replan=8` Cross-Backbone Results (1,126 Episodes)

**Strict Zero-OOD-Leakage Protocol**: `seed=7`, `WAIT=30`, `STOP=700`, `allow_tf32=False`, exact paired task IDs and initial states. Predictors are fine-tuned strictly on vanilla LIBERO-10 ID trajectories with 8-way counterfactual perturbations (zero OOD environments). Unified `v6.1` gate: `STALL_RP=4`, `tr<10mm`, `rot<5°`, `!grip_chg`, `STALL_Q=0.85/0.15`, `MOV_Q=0.90/0.10`, `MOV_STREAK=2`, `ONLINE_WIN=400`, `ONLINE_MIN=50`, `K=15`, `lr=0.04`, `r_stall=0.35`, `r_mov=0.18`, `margin_drop=0.05`, `dcos_min=0.0`.

### 1.1 FastWAM (Cascaded IDM, `ar2_cf_best.pt`)

| Benchmark (N) | Config / Operating Point | Base SR | + PACT SR | Paired Flips (Net) | Delta | McNemar `p` | Trigger Rate | `t0_flip` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **BG289 (289)** | **`v6.1` (unified)** | `38.41% (111)` | **`42.21% (122)`** | `+16 / -5 (+11)` | **`+3.81 pp`** | **`0.0266`** | `25.07%` | `0/119` |
| **BG289 (289)** | `v5` (`q90/q10, r=0.35`) | `38.41% (111)` | `42.56% (123)` | `+15 / -3 (+12)` | `+4.15 pp` | `0.0075` | `22.81%` | `0/125` |
| **BG289 (289)** | `v4` (aggressive `q85/q15, r=0.35`) | `38.41% (111)` | **`43.94% (127)`** | **`+19 / -3 (+16)`** | **`+5.54 pp`** | **`0.00085`** | `29.83%` | `0/105` |
| **Light274 (274)** | **`v6.1` (unified)** | `83.58% (229)` | **`86.50% (237)`** | `+13 / -5 (+8)` | **`+2.92 pp`** | `0.0963` | `10.65%` | `0/130` |
| **Light274 (274)** | `v5` (`q90/q10, r=0.35`) | `83.58% (229)` | `86.50% (237)` | `+12 / -4 (+8)` | `+2.92 pp` | `0.0768` | `9.87%` | `0/117` |
| **Light274 (274)** | `v4` (aggressive `q85/q15, r=0.35`) | `83.58% (229)` | `83.94% (230)` | `+11 / -10 (+1)` | `+0.36 pp` | `1.0000` | `13.73%` | `0/80` |

### 1.2 Faster-WAM (AAAI 2027 `SparseMoT`, pure `infer_joint`, `ar2_cf_fasterwam`)

| Benchmark (N) | Config | Base SR | + PACT SR | Paired Flips (Net) | Delta | McNemar `p` | Trigger Rate | Parity |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **BG289 (289)** | **`v6.1` (unified)** | `26.64% (77)` | **`31.14% (90)`** | **`+16 / -3 (+13)`** | **`+4.50 pp`** | **`0.0044`** | `43.08%` | `t0_flip=0/52`, `sha=52/52` |
| **BG289 (289)** | Ablation: `joint_stall` (no `rot<5°`, loose OR) | `26.64% (77)` | `30.45% (88)` | `+17 / -6 (+11)` (`+16/-6` excl. 1 drift) | `+3.81 pp` (`+3.46 pp`) | `0.0347` | `32.83%` | `t0_flip=1/52`, `sha=51/52` |
| **Light274 (274)** | **`v6.1` (unified)** | `84.31% (231)` | `85.04% (233)` | `+7 / -5 (+2)` | `+0.73 pp` | `0.7744` | `16.92%` | `t0_flip=0/161` |

- **Peak GPU Memory (`Faster-WAM`)**: `13.1 GiB` baseline vs `14.9 GiB` with PACT (`+1.8 GiB`).
- **`Faster-WAM Light274` Per-Scene Diagnostic**: Across `8/10` scenes (`212/274 = 77.4%` of tasks), baseline SR is already **`97.2%` (`206/212`, 6 scenes at `100%`)** with **`+0/-0` zero regressions**. `86%` of baseline failures (`37/43`) occur in just two scenes: `KITCHEN_SCENE6` (microwave, `10->12/38`) and `KITCHEN_SCENE8` (dual moka pots, `15->15/24`).

---

## 2. Edge Long-Horizon Drift Recovery & Speedup (`FastWAM replan=8 -> 16`, `AR16`)

Extending `replan_steps` from `8` to `16` halves video diffusion frequency (`94.8 s -> 37.5 s`, `2.53x` base speedup) and mitigates replanning jitter under heavy background clutter (`BG289: 38.41% -> 53.98%`), but induces severe open-loop drift on `Light274` (`83.58% -> 78.10%, -5.48 pp`). Sparse on-demand PACT (`AR16`, `v6.1`) eliminates this drift at low amortized overhead:

| Benchmark (N) | `rp=8` Base | `rp=16` Base | `rp=16` + PACT (`v6.1`) | Gain vs `rp=16` | Gain vs `rp=8` | Wall-Time vs `rp=8` |
|---|---:|---:|---:|---:|---:|---:|
| **`Light274` (274)** | `83.58% (229)` (`94.8s`) | `78.10% (214)` (`37.5s`) | **`85.40% (234)`** (`44.8s`) | **`+7.30 pp`** (`+22/-2`, `p=4e-5`) | **`+1.82 pp`** | **`-52.7%` (`2.12x` faster)** |
| **`BG289` (289)** | `38.41% (111)` | `53.98% (156)` | `54.67% (158)` *(K=8: `55.36%`)* | `+0.69 pp` *(K=8: `+1.38 pp`)* | `+16.26 pp` | `~1.5x` faster |
| **`SN449` (449)** | — | `71.94% (323)` | **`73.05% (328)`** | **`+1.11 pp`** (`+6/-1`, `tr=16.1%`) | — | — |
| **`OL312` (312)** | — | `93.27% (291)` | `92.95% (290)` | `-0.32 pp` (`+0/-1`, `tr=4.4%`) | — | — |

### 2.1 Large-Scale Zero-Degradation Cross-Suite Verification (`1,655` Tasks, `rp=16`)

| Suite × Perturbation (N) | `rp=16` Base | `rp=16` + PACT (`v6.1`) | Flips | Delta |
|---|---:|---:|---:|---:|
| `LIBERO-Spatial` BG (`258`) | `87.98% (227)` | `88.37% (228)` | `+2/-1` | `+0.39 pp` |
| `LIBERO-Spatial` Light (`292`) | `98.97% (289)` | `98.97% (289)` | `+0/-0` | `0.00 pp` |
| `LIBERO-Object` BG (`248`) | `76.21% (189)` | `76.21% (189)` | `+0/-0` | `0.00 pp` |
| `LIBERO-Object` Light (`297`) | `85.86% (255)` | `85.86% (255)` | `+0/-0` | `0.00 pp` |
| `LIBERO-Goal` BG (`281`) | `82.92% (233)` | `82.56% (232)` | `+2/-3` | `-0.36 pp` |
| `LIBERO-Goal` Light (`279`) | `94.98% (265)` | `95.34% (266)` | `+1/-0` | `+0.36 pp` |
| **Total Cross-Suite (`1,655`)** | **`88.10% (1,458)`** | **`88.16% (1,459)`** | **`+5/-4`** | **`+0.06 pp`** |

---

## 3. Official `replan=10` Sanity Checks (Stratified 45-Task Splits)

- **`FastWAM rp=10` (`AR3` 12-step 3-hop, `opt=10, exec=10, margin=0.02, dcos=0.02`)**: `BG45` `23 -> 25 (+2/-0, +4.44 pp)`; `Light45` `35 -> 37 (+3/-1, +4.44 pp)`.
- **`Faster-WAM joint rp=10` (`ar2_cf_fasterwam`, `opt=8, exec=10`)**: `BG45` `13 -> 15 (+2/-0, +4.44 pp)`.
- **`Faster-WAM one_pass_stall` fast path (`rp=8`)**: `BG45` `one_pass` `14 -> 17 (+3/-0, +6.67 pp)`.

---

## 4. Five-Backbone Architectural Scope Boundary

| Backbone | Coupling Paradigm | Visual-Action Mismatch? | PACT Scope |
|---|---|---|---|
| **FastWAM** | Wan2.2-5B Video DiT + separate Action DiT (cascaded IDM) | **Yes** | Effective |
| **Faster-WAM** (AAAI'27) | Wan2.2-5B Video DiT + `28.6M` `SparseActionDiT` (unidirectional) | **Yes** | Effective |
| **Cosmos Policy** | Single shared diffusion trunk | No (`0/8` mismatch) | Co-error (out of scope) |
| **SANA-Robot** | Single shared linear-attention DiT | No (`0/23` mismatch) | Co-error (out of scope) |
| **LingBot-VA** | Shared 30-layer interleaved video-action Wan2.2-5B | No (`0/8` mismatch) | Co-error (out of scope) |

---

## 5. Directory Layout

```text
reports/pact_wam_cross_backbone_20261216/
├── README.md                              # This consolidated report
├── PAPER_DRAFT_HANDOFF.md                 # Paper writing handoff (MobiCom 2027)
├── summary_20261216.json                  # Verified ground-truth metrics & paired flip IDs
├── configs/                               # Offline counterfactual predictor training/eval summaries
│   ├── ar16_cf_*.json
│   ├── ar3_12step_train_*.json
│   └── fasterwam_ar2_train_*.json
└── scripts/
    ├── verify_summary_20261216.py         # Recomputes summary_20261216.json from disk JSONs
    ├── fastwam_rp8/                       # Unified v6.1 tunable worker & AR2 evaluator
    ├── fastwam_rp16/                      # AR16 counterfactual training + rp=16 LIBERO/cross-suite workers
    ├── fastwam_rp10_ar3/                  # 12-step AR3 counterfactual training + rp=10 worker
    └── fasterwam/                         # Faster-WAM pure-ID AR2 collection + joint/PACT workers
```
