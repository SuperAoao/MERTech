# Fair level sweep (L ∈ {1…6}, then N×H around L* + L2)

**Status:** Phase-1 **complete** (2026-11-16). Phase-2 **running** in tmux `level_sweep_fair_p2` (started 2026-11-29; L2 N×H added same day). **L\*=1**, also sweep **L=2**.

## Protocol

Fair train/val/test · `use_pn_head: false` · learnable gate · ckpt=`ipt` · seed 42.

Primary report metric: **Prior event MA @ 0.5, TSOS off**.  
Secondary: Full OCER (decode-only).

## Phase-1 (L ∈ {1…6}, fixed N=1 H=8)

| id | action | run_dir | Prior MA | OCER MA |
|---|---|---|---:|---:|
| baseline | reuse | `runs/guzheng/2026-05-21_baseline` | 74.5 | 74.8 |
| flat L1/N3/H8 | reuse | `runs/guzheng/2026-10-19_fpt_flat_L1_N3_H8` | 69.7 | 72.4 |
| **L1** | train | `…/2026-11-09_fpt_level_L1_N1_H8_nopn` | **74.5** | **76.2** |
| L2 | train | `…/2026-11-09_fpt_level_L2_N1_H8_nopn` | 73.8 | 74.1 |
| L3 | train | `…/2026-11-09_fpt_level_L3_N1_H8_nopn` | 71.8 | 74.4 |
| L4 | reuse | `…/2026-10-23_fpt_hparam_L4_N1_H8` | 67.6 | 71.6 |
| L5 | train | `…/2026-11-09_fpt_level_L5_N1_H8_nopn` | 62.7 | 65.3 |
| L6 | train | `…/2026-11-09_fpt_level_L6_N1_H8_nopn` | 65.3 | 66.9 |

**L\* = L1** (ties baseline Prior MA; deeper L degrades). Marker: `runs/guzheng/_level_sweep_fair/PHASE1_DONE`.

## Phase-2 (N×H around L\*=1 **and** L=2)

Grid per L: **N ∈ {1,2,3} × H ∈ {4,8}**.  
L=2 included because older fair grid (with PN) favored L2/N2/H8; retrain under **no-PN** for a fair comparison.

### L=1

| id | action | run_dir |
|---|---|---|
| L1_N1_H4 | **train** | `runs/guzheng/2026-11-29_fpt_level_L1_N1_H4_nopn` |
| L1_N1_H8 | reuse (Phase-1) | `runs/guzheng/2026-11-09_fpt_level_L1_N1_H8_nopn` |
| L1_N2_H4 | **train** | `runs/guzheng/2026-11-29_fpt_level_L1_N2_H4_nopn` |
| L1_N2_H8 | **train** | `runs/guzheng/2026-11-29_fpt_level_L1_N2_H8_nopn` |
| L1_N3_H4 | **train** | `runs/guzheng/2026-11-29_fpt_level_L1_N3_H4_nopn` |
| L1_N3_H8 | reuse (flat) | `runs/guzheng/2026-10-19_fpt_flat_L1_N3_H8` |

### L=2

| id | action | run_dir |
|---|---|---|
| L2_N1_H4 | **train** | `runs/guzheng/2026-11-29_fpt_level_L2_N1_H4_nopn` |
| L2_N1_H8 | reuse (Phase-1) | `runs/guzheng/2026-11-09_fpt_level_L2_N1_H8_nopn` |
| L2_N2_H4 | **train** | `runs/guzheng/2026-11-29_fpt_level_L2_N2_H4_nopn` |
| L2_N2_H8 | **train** | `runs/guzheng/2026-11-29_fpt_level_L2_N2_H8_nopn` |
| L2_N3_H4 | **train** | `runs/guzheng/2026-11-29_fpt_level_L2_N3_H4_nopn` |
| L2_N3_H8 | **train** | `runs/guzheng/2026-11-29_fpt_level_L2_N3_H8_nopn` |

July 2026 L2 hparam runs (`2026-07-1{3..6}_fpt_hparam_L2_*`) had **PN head on** — not reused.

## Ops

```bash
tmux attach -t level_sweep_fair_p2
tail -f runs/guzheng/_level_sweep_fair_phase2.log
cat runs/guzheng/_level_sweep_fair_phase2/manifest.json
```

Configs: `configs/fpt_level_sweep_fair/`.  
Orchestrator: `scripts/run_level_sweep_fair_phase2.sh`.
