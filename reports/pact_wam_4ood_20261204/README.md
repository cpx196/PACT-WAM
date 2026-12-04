# PACT-WAM Complete 4-OOD Full-Benchmark Report & 16-Step Pipeline (2026-12-04)

## 1. Complete 4-OOD Full-Benchmark Matrix (`1,405` LIBERO-Plus Tasks)

All 4 OOD suites were evaluated under the **identical unified zero-OOD-calibration configuration** (`v5 q90/q10`, official eager FastWAM + compiled FP32 `ARPredictor` `ar2_cf_best.pt`, `replan_steps=8`, `seed=7`, 0 restarts):

| OOD Suite | Tasks | Baseline SR | PACT-WAM (`v5 q90/q10`) | Net Gain | Resc / Regr | `trig=0` Exact | Trig Rate | Base / Test s/ep | Final Online `thr` (`e_hi / cos_lo`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **BG289** (Background Textures) | 289 | 38.41% (111) | **42.56%** (123) | **+4.15 pp** | +15 / -3 | 124/125 | 22.81% | 85.8s / 149.5s | `0.9987 / 0.0877` |
| **Light274** (Light Conditions) | 274 | 83.58% (229) | **86.50%** (237) | **+2.92 pp** | +12 / -4 | 85/117 | 9.87% | 104.2s / 86.7s | `0.9959 / 0.0996` |
| **RobotInit393** (Initial States) | 393 | 84.48% (332) | **84.73%** (333) | **+0.25 pp** | +5 / -4 | 221/222 | 14.29% | 53.6s / 86.3s | `0.9861 / 0.2061` |
| **Sensor449** (Sensor Noise) | 449 | 68.82% (309) | 68.60% (308) | -0.22 pp | +9 / -10 | 241/241 | 20.30% | 74.8s / 115.5s | `0.9965 / 0.0968` |
| **Combined (Micro / Macro)** | **1,405** | **69.82% (981)** / **68.82%** | **71.25% (1,001)** / **70.60%** | **+1.42 pp** / **+1.78 pp** | **+41 / -21** | — | — | — | Unified zero-OOD config |

### 1.1 RobotInit393 Key Observations
- Clean visual observations keep online buffer thresholds tighter (`q90_e = 0.9861`, `q10_c = 0.2061`, `trig = 14.29%`), while ~77% of failures occur at `level 4–5` extreme joint-limit initial poses.
- Non-zero per-scene deltas:
- `KITCHEN_SCENE4`: 37/44 -> 40/44 (`+3/-0`)
- `KITCHEN_SCENE6`: 30/42 -> 29/42 (`+0/-1`)
- `KITCHEN_SCENE8`: 23/34 -> 24/34 (`+1/-0`)
- `UNKNOWN`: 174/195 -> 172/195 (`+1/-3`)

### 1.2 Sensor449 Subtype Breakdown & Bit-Exact Option A Acceleration
- To eliminate LIBERO-Plus CPU bottlenecks (`glass_blur` Python triple loop `1,767 ms/cam` and `motion_blur` ImageMagick PNG roundtrip `274–1,687 ms/cam`, which would otherwise take ~67 h), `worker_clean_v5_q90_sensor_optA.py` applies verified bit-exact Option A acceleration without modifying the LIBERO-Plus repo:
  - C `libglass_swap.c` matching NumPy view-assignment `p1[c] = p2[c]` (`max_diff = 0.000000`, `167x` speedup);
  - PyTorch `F.interpolate(align_corners=True)` for `zoom_blur` (`max_diff = 0.0004`);
  - `MotionImage.from_array` (`max_diff = 0.000000`);
  - Skipping discarded non-replan camera renders (`87.5%` frames unused by FastWAM).
- Subtype breakdown (`449` tasks, `trig=0` exact `241/241`):

| Noise Subtype | Tasks | Baseline | PACT-WAM (`v5`) | Net | Resc / Regr |
| --- | ---: | ---: | ---: | ---: | ---: |
| `zoom_blur` | 88 | 67/88 (76.1%) | 69/88 (78.4%) | +2.3 pp | +3/-1 |
| `motion_blur` | 90 | 84/90 (93.3%) | 84/90 (93.3%) | +0.0 pp | +2/-2 |
| `glass_blur` | 93 | 60/93 (64.5%) | 60/93 (64.5%) | +0.0 pp | +4/-4 |
| `fog` | 89 | 67/89 (75.3%) | 66/89 (74.2%) | -1.1 pp | +0/-1 |
| `gaussian_blur` | 89 | 31/89 (34.8%) | 29/89 (32.6%) | -2.2 pp | +0/-2 |


- Heavy blur (`gaussian_blur`, `fog`) degrades high-frequency edges for both FastWAM video prediction and the frozen ViT-L verifier, defining the visual verifier boundary while margin rollback prevents collapse (`-0.22 pp`, `2139` rollbacks vs `2452` accepts).

---

## 2. `ARPredictor16 (2x8 = 16 step)` Causally Aligned Pipeline

To address the 8-step (`0.4 s`) short-horizon displacement limit in precision placement scenes and support multi-`replan_steps` operation (`exec=8` MPC lookahead, `exec=10` official FastWAM default, `exec=16` compute-saving mode):
1. **Complete 5,000-Trajectory Target Preprocessing (`completed`)**:
   - Encoded all `5,000` LIBERO trajectories (`34,995` windows: `31,495` train + `3,500` val) for target tubelet pairs `[[0, 8], [8, 16]]` in `bfloat16` (`76.9 GiB`, `encoder_smoke` `current_cache_max_abs = 0.0`, `batch_vs_single_cos = 0.99962`).
2. **Causal Action Timestamp Alignment (`action_shift = 1`)**:
   - Verified directly on LIBERO HDF5 trajectories (`obs[k]` is recorded *after* `actions[k]` is applied).
   - Training and normalization statistics use `raw_actions[:, 1:17] == h5_actions[t+1 : t+17]` with hard startup assertions against the raw HDF5 (`sample["a"] == h5["actions"][t+1:t+17]`, `sample["s"][:3] == h5["obs/ee_pos"][t]`).
3. **Training & Counterfactual Pipeline (`scripts/` & `configs_16step/`)**:
   - Stage 2: 2-GPU DDP 10-epoch base training (`train_ar2_16step_ddp.py`, `global_bs=16`, `19,690` steps, `save_every_steps=2000`, unused `extrinsics_encoder` frozen).
   - Stage 3: Vanilla 16-step counterfactual collection (`collect_cf_16step.py`, `360` states x `8` branches including full-horizon and half-horizon perturbations, strict zero OOD overlap).
