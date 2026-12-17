# PACT-WAM Verified Experimental Results Archive (2026-12-17)

All numbers below are directly verified from the archived `per_task/*.json` files in this directory.
Constraints: zero OOD leakage (pure-ID predictors + online sliding-window gate), `post_k <= 15`, `seed=7`, `WAIT=30`, `STOP=700`, `allow_tf32=False`.

## 1. Main Table — Unified `replan=8` (`v6.1`, 1,126 episodes)

| Model | Benchmark | N | Baseline -> PACT (`v6.1`) | Flips (Net) | Delta | McNemar `p` | Trig Rate (`acc/rb`) | `t0_flip` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **FastWAM** | **`BG289`** | `289` | `38.41% (111) -> 42.21% (122)` | `+16 / -5 (+11)` | **`+3.81 pp`** | `0.02660` | `25.1% (4139/659)` | `0` |
| **FastWAM** | **`Light274`** | `274` | `83.58% (229) -> 86.50% (237)` | `+13 / -5 (+8)` | **`+2.92 pp`** | `0.09625` | `10.6% (1074/154)` | `0` |
| **Faster-WAM** | **`BG289`** | `289` | `26.64% (77) -> 31.14% (90)` | `+16 / -3 (+13)` | **`+4.50 pp`** | `0.00443` | `43.1% (7746/1255)` | `0` |
| **Faster-WAM** | **`Light274`** | `274` | `84.31% (231) -> 85.04% (233)` | `+7 / -5 (+2)` | **`+0.73 pp`** | `0.77441` | `16.9% (1577/230)` | `0` |

## 2. Long-Horizon Edge Efficiency & Zero-Degradation Benchmarks

- **FastWAM `replan=16` `Light274`** (`AR16, v6.1, K=15, lr=0.04`): `rp=8` base `83.58% (229/274)` -> `rp=16` base `78.10% (214/274)` -> `rp=16 + PACT` **`85.40% (234/274)`** (`+7.30 pp`, `+22/-2`, McNemar `p = 0.00004`).
- **FastWAM `replan=16` Cross-Suite (`Spatial / Object / Goal`, 6 subsets, 1,655 tasks)**: `88.10% (1,458/1,655)` -> **`88.16% (1,459/1,655)`** (`+0.06 pp`, zero degradation).
- **FastWAM `Robot Initial States` (45-task probe)**: `rp=8` `39/45` -> `rp=16` `41/45 (91.11%)` -> `rp=16 + PACT` **`42/45 (93.33%)`** (`+1/-0`, `t0_flip=0`).
- **FastWAM `Objects Layout` (45-task probe)**: `rp=8` `43/45` -> `rp=16` `42/45 (93.33%)` -> `rp=16 + PACT` **`42/45 (93.33%)`** (`+0/-0`, `t0_flip=0`).
- **Official `replan=10` 45-task parity**: FastWAM `BG45` `23->25 (+2/-0)`, `LT45` `35->37 (+3/-1)`; Faster-WAM `BG45` `13->15 (+2/-0)`.
- **Shared-Trunk Negative Controls**: Cosmos Policy (`0/8`), SANA-Robot (`0/23`), LingBot-VA (`0/8`) — synchronized video-action co-error.
