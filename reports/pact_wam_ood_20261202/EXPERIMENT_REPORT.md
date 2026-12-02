# PACT-WAM Multi-OOD Test-Time Action-Video Alignment Report (2026-12-02)

## 1. Experimental Design

### 1.1 Benchmarks & Strict Paired Protocol
- **Light274** (`LIBERO-Plus` illumination perturbations, `274` tasks across 10 base scenes, `seed=7`, `max_steps=700`, `replan_steps=8`).
- **BG289** (`LIBERO-Plus` background texture perturbations, `289` tasks across 10 base scenes, `seed=7`, `max_steps=700`, `replan_steps=8`). Note: stripped dirty prompt suffixes (`table <N>` and `tb <N>`) matching cached T5 embeddings.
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

## 2. Completed Results (`experiment_summary.json`)

| Run | Benchmark | Protocol / Gate | N | Base SR | Test SR | Net | Resc / Regr (`trig>0`) | `trig=0` Exact | Trig Rate | Avg s/ep | Final `thr` (`e / c`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |
| `light274_arm1_geom_cos0` | Light274 | Uncompiled eager, Gate C + `cos<0` | 274 | `83.58%` (`229`) | `84.67%` (`232`) | `+1.09 pp` | `+8/-5` (`+7/-5`) | `113/156` | `15.87%` | `183.8s` | — |
| `light274_arm2_online_q05` | Light274 | Uncompiled eager, Gate C \| Gate B (`q95/q05, W=200`) | 274 | `83.58%` (`229`) | `84.31%` (`231`) | `+0.73 pp` | `+13/-11` (`+13/-11`) | `61/82` | `20.10%` | `210.8s` | `~0.994 / 0.132` |
| `light274_v2_eager_ratchet_bug` | Light274 | Eager + `ARPredictor` compiled, `not gate_b_raw` bug | 274 | `83.58%` (`229`) | `82.85%` (`227`) | `-0.73 pp` | `+15/-17` (`+15/-17`) | `2/2` | `39.14%` | `109.6s` | `0.9448 / 0.3678` |
| **`light274_v3_eager_q95`** | Light274 | Eager + `ARPredictor` compiled, clean (`q95/q05, W=400`) | 274 | `83.58%` (`229`) | **`86.13%` (`236`)** | **`+2.55 pp`** | `+12/-5` (**`+11/-4`**) | `125/166` | `6.63%` | `81.7s` | `0.9965 / 0.0934` |
| `bg289_compiled_v2` | BG289 | Compiled FastWAM + TF32 + `seed+rp`, `q95/q05` | 289 | `45.33%` (`131`) | `51.21%` (`148`) | `+5.88 pp` | `+24/-7` (`+15/-6`) | `49/142` | `13.84%` | `81.6s` | `0.9981 / 0.0749` |
| **`bg289_v2_clean_eager`** | BG289 | Eager + `ARPredictor` compiled, `not gate_b_raw` bug | 289 | `38.41%` (`111`) | **`46.71%` (`135`)** | **`+8.30 pp`** | `+34/-10` (**`+34/-10`**) | `16/16` | `58.17%` | `193.7s` | `0.9596 / 0.3158` |
| **`bg289_v3_clean_eager_q95`** | BG289 | Eager + `ARPredictor` compiled, clean (`q95/q05, W=400`) | 289 | `38.41%` (`111`) | **`41.87%` (`121`)** | **`+3.46 pp`** | `+13/-3` (**`+13/-3`**) | **`146/146`** | `14.18%` | `136.6s` | `0.9995 / 0.0413` |

### Mutually Succeeded Step Counts
- `Light274 v3` vs `arm0`: All `both_succ` (`n=224`): `282.3 -> 275.0` (`-7.4` steps); triggered `both_succ` (`n=70`): `367.1 -> 344.9` (`-22.2` steps, `-6.0%`).
- `BG289 v3` vs `clean_base`: All `both_succ` (`n=108`): `252.0 -> 252.4` (`+0.5` steps); `trig=0` (`n=101`): `249.6 -> 249.6` (`0.0` steps).

---

## 3. Key Findings & Live `v4_q85` Snapshot

1. **Light274 Theoretical Ceiling**: Out of 45 `arm0` failures, 26 violate the "WAM video is correct" assumption (23 `KITCHEN_SCENE6` microwave penetration/freeze + 3 `KITCHEN_SCENE3` extreme-purple video collapse). Hard ceiling under valid video is `+19/274 (+6.93%)`.
2. **Rescue Mechanisms Verified via Frame Collages**:
   - `KITCHEN_SCENE8` (`tid=2384`): Breaks action mode collapse (`cmd 0.05 -> 0.10`, `dz=+0.03`).
   - `BG289 KITCHEN_SCENE4` (`tid=36, 52`): Corrects lateral `+y` push bias (`d_y = -0.14..-0.24`, increasing inward `-x` drawer-closing force).
3. **Live `v4_q85` (`q85/q15`, running at snapshot 2026-12-02 16:13)**:
   - `light274_planA_v4_q85`: `161/274`, `83.85% -> 83.85%` (`+7/-7`), `trig=13.20%`, `thr={n_buf: 400, q95_e: 0.9848, q05_c: 0.2061}`.
   - `bg289_planA_v4_q85`: `87/289`, `40.23% -> 49.43%` (`+9.20 pp`, `+9/-1`), `trig=33.48%`, `thr={n_buf: 400, q95_e: 0.9974, q05_c: 0.1086}`.
