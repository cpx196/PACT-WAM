> **Update (2026-12-04):** Full 4-OOD matrix (`1,405` tasks including `RobotInit393` & `Sensor449`) and `ARPredictor16 (2x8)` pipeline are documented in [`reports/pact_wam_4ood_20261204/README.md`](../pact_wam_4ood_20261204/README.md).

# PACT-WAM Multi-OOD Test-Time Action-Video Alignment Report (2026-12-03)

## 1. Experimental Design

### 1.1 Benchmarks & Strict Paired Protocol
- **Light274** (`LIBERO-Plus` illumination perturbations, `274` tasks across 10 base scenes, `seed=7`, `max_steps=700`, `replan_steps=8`).
- **BG289** (`LIBERO-Plus` background texture perturbations, `289` tasks across 10 base scenes, `seed=7`, `max_steps=700`, `replan_steps=8`). Dirty prompt suffixes (`table <N>` and `tb <N>`) stripped to match cached T5 embeddings.
- **Official Parity Rule**: FastWAM VideoDiT + ActionDiT run in **eager mode** (`compile_video_infer=False, compile_action_infer=False`, `allow_tf32=False`, constant `seed=7`, `set_global_seed(7)`), guaranteeing `100%` step-for-step parity with official `eval_libero_single.py` whenever `trigger_count == 0`.
- **V-JEPA2-AC Acceleration**: `ARPredictor` compiled in FP32 (`torch.compile(mode="default", dynamic=True)`), V-JEPA2 encoder resident on GPU in BF16 (no CPU offload). Reduces `postopt (K=15)` from `9052 ms` to `1526 ms` (`5.93x` speedup) without altering FastWAM outputs.

### 1.2 Zero-OOD-Calibration Online Gate (Plan A)
- **Motion State**: Over last 3 replans (24 env steps), `is_stalled = (not grip_changed) and (tr3 < 10.0 mm)`.
- **Unlabeled Sliding Window**: `ONLINE_WIN = 400`, `ONLINE_MIN = 50`.
  - Admission filter (exogenous only, never self-truncated): `20.0 <= tr3 < 900.0`, `e_rel_mean < 1.0`, `cos_t8 > 0.0`.
  - Dynamic anomaly check: `gate_b_raw = (e_rel_mean > q_hi(buf_e)) and (cos_t8 < q_lo(buf_c))`.
- **Dual Trigger Path**:
  - Moving (`not is_stalled`): requires 2 consecutive hits (`b_streak >= 2`).
  - Stalled (`is_stalled`): triggers on 1 hit (`gate_b_raw == True`).

### 1.3 Post-Optimization (M5 + M6)
- Applied **after** complete 10-step FastWAM denoising on clean action chunk `a_0` (`8 x 7`), preserving the denoised action distribution.
- **M5 (`cf_mask_top20`)**: Counterfactual `+/-0.35` probes on `x/y/z` through `ARPredictor` select the top-20% action-sensitive spatial patches.
- **M6 (6D Trust-Region GD)**: Gripper dim frozen; 6D pose optimized with `K=15`, `lr=0.04`, RMS trust-region `R=0.35`, backtracking `bt=3`.
- **Margin Verification**: Accept `a_opt` iff M5 energy drops `>= 5%` and `cos_t8` strictly increases (`dcos > 0`); otherwise roll back to `a_0`.

---

## 2. Complete Clean Eager 3-Quantile Ablation Matrix (`q95/q05`, `q90/q10`, `q85/q15`)

All 6 runs below use identical clean eager FastWAM + compiled FP32 `ARPredictor` code with zero OOD offline calibration (0 restarts):

| Benchmark (Baseline) | Quantile Setting | Test SR | Net Gain | Resc / Regr (`trig>0`) | `trig=0` Exact | Trig Rate | Avg s/ep | Final `thr` (`e_hi / cos_lo`) | `both_succ` Steps (`trig>0`) |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | --- | --- |
| **Light274** (`229/274`, `83.58%`, `104.2s`) | `v3 (q95/q05)` | `86.13%` (`236`) | `+2.55 pp` | `+12/-5` (`+11/-4`) | `125/166` | `6.63%` | `81.7s` | `0.9965 / 0.0934` | `-7.4` (`-22.2`, n=70) |
| | **`v5 (q90/q10)` [Best Unified]** | **`86.50%` (`237`)** | **`+2.92 pp`** | **`+12/-4` (`+12/-4`)** | `85/117` | `9.87%` | `86.7s` | `0.9959 / 0.0996` | `-9.1` (`-17.1`, n=113) |
| | `v4 (q85/q15)` | `83.94%` (`230`) | `+0.36 pp` | `+11/-10` (`+11/-10`) | `62/80` | `13.73%` | `89.0s` | `0.9930 / 0.1298` | `-14.5` (`-22.3`, n=143) |
| **BG289** (`111/289`, `38.41%`, `85.8s`) | `v3 (q95/q05)` | `41.87%` (`121`) | `+3.46 pp` | `+13/-3` (`+13/-3`) | **`146/146`** | `14.18%` | `136.6s` | `0.9995 / 0.0413` | `+0.5` (`+7.0`, n=7) |
| | **`v5 (q90/q10)` [Best Unified]** | **`42.56%` (`123`)** | **`+4.15 pp`** | **`+15/-3` (`+15/-3`)** | **`124/125`** | `22.81%` | `149.5s` | `0.9987 / 0.0877` | `+0.2` (`+2.2`, n=13) |
| | `v4 (q85/q15)` | **`43.94%` (`127`)** | **`+5.54 pp`** | **`+19/-3` (`+19/-3`)** | **`104/105`** | `29.83%` | `163.3s` | `0.9974 / 0.1082` | `+0.7` (`+3.1`, n=25) |

- **Combined Unified `v5 (q90/q10)` across 563 OOD tasks**: **`+27 / -7`** (`3.86 : 1` rescue-to-harm ratio), average gain **`+3.54 pp`** across Light274 (`+2.92 pp`) and BG289 (`+4.15 pp`).
- **Per-scene breakdown of `v5 (q90/q10)`**:
  - `Light274`: `LIVING_ROOM_SCENE6` `26/31 -> 31/31 (+5/-0)`, `KITCHEN_SCENE8` `14/24 -> 18/24 (+5/-1)`, `KITCHEN_SCENE4` `48/49 -> 49/49 (+1/-0)`, `KITCHEN_SCENE6` `15/38 -> 16/38 (+1/-0)`, `LIVING_ROOM_SCENE5` `31/33 -> 28/33 (+0/-3)` (3 of 4 regressions); remaining 5 scenes `+0/-0`.
  - `BG289`: `KITCHEN_SCENE4` `11/45 -> 24/45 (+13/-0)`, `KITCHEN_SCENE3` `14/33 -> 15/33 (+1/-0)`, `LIVING_ROOM_SCENE6` `7/39 -> 5/39 (+1/-3)` (all 3 regressions), `LIVING_ROOM_SCENE2_alphabet` `13/13 -> 13/13 (+0/-0)`; remaining 6 scenes `+0/-0`.

---

## 3. Historical / Diagnostic Reference Runs (`experiment_summary.json`)

| Run | Benchmark | Protocol / Gate | N | Base SR | Test SR | Net | Resc / Regr (`trig>0`) | Trig Rate | Avg s/ep |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `light274_arm1_geom_cos0` | Light274 | Uncompiled eager, Gate C + `cos<0` | 274 | `83.58%` (`229`) | `84.67%` (`232`) | `+1.09 pp` | `+8/-5` (`+7/-5`) | `15.87%` | `183.8s` |
| `light274_arm2_online_q05` | Light274 | Uncompiled eager, Gate C \| Gate B (`q95/q05, W=200`) | 274 | `83.58%` (`229`) | `84.31%` (`231`) | `+0.73 pp` | `+13/-11` (`+13/-11`) | `20.10%` | `210.8s` |
| `light274_v2_eager_ratchet_bug` | Light274 | Eager + `ARPredictor` compiled, `not gate_b_raw` bug | 274 | `83.58%` (`229`) | `82.85%` (`227`) | `-0.73 pp` | `+15/-17` (`+15/-17`) | `39.14%` | `109.6s` |
| `bg289_compiled_v2` | BG289 | Compiled FastWAM + TF32 + `seed+rp`, `q95/q05` | 289 | `45.33%` (`131`) | `51.21%` (`148`) | `+5.88 pp` | `+24/-7` (`+15/-6`) | `13.84%` | `81.6s` |
| `bg289_v2_clean_eager_ratchet_bug` | BG289 | Eager + `ARPredictor` compiled, `not gate_b_raw` bug | 289 | `38.41%` (`111`) | `46.71%` (`135`) | `+8.30 pp` | `+34/-10` (`+34/-10`) | `58.17%` | `193.7s` |

---

## 4. Key Findings

1. **Quantile Trade-off (`q95 -> q90 -> q85`)**:
   - On high-SR `Light274` (`83.58%`), `q90/q10` peaks at `+2.92 pp (+12/-4)`, whereas `q85/q15` over-triggers (`13.73%`, threshold dips to `0.9930 / 0.1298`), raising regressions to `-10` and dropping net gain to `+0.36 pp`.
   - On heavy-OOD `BG289` (`38.41%`), higher failure contamination saturates the 5% tail (`q95` reaches `0.9995 / 0.0413`); relaxing to `q90/q10` (`+4.15 pp, +15/-3`) and `q85/q15` (`+5.54 pp, +19/-3`) monotonically improves rescues while keeping regressions flat at `-3`.
2. **Light274 Theoretical Ceiling**: Out of 45 `arm0` failures, 26 violate the "WAM video is correct" assumption (23 `KITCHEN_SCENE6` microwave penetration/freeze + 3 `KITCHEN_SCENE3` extreme-purple video collapse). Hard ceiling under valid video is `+19/274 (+6.93%)`; `v5 (q90/q10)` rescues `11/19` valid failures (plus 1 microwave = `12` total).
3. **Rescue Mechanisms Verified via Frame Collages**:
   - `Light274 KITCHEN_SCENE8` (`tid=2384`): Breaks action mode collapse (`cmd 0.055 -> 0.103`, `dz=+0.03..+0.04`).
   - `BG289 KITCHEN_SCENE4` (`tid=36, 52`): Corrects lateral `+y` push bias (`d_y = -0.14..-0.24`), doubling inward `-x` drawer-closing force (`-0.05 -> -0.12`).
