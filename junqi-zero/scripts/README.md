# Experiment & Utility Scripts

Standalone scripts backing the experiments documented in [../PAPER.md](../PAPER.md). Run from `junqi-zero/` with the `.venv` activated and `DYLD_LIBRARY_PATH` configured as in [../README.md](../README.md).

## Distillation & Architecture Ablations

| Script | Purpose | Key Output |
| :--- | :--- | :--- |
| `run_scaling_distill.py` | Initial logarithmic scaling curve (`~0.98M → 21K`) from `pg23_auto` | `runs/scaling_distill_pg23/` |
| `run_v4_teacher_distill.py` | Native `v4_pg12 (K=6)` teacher distillation (incl. native draw targets) | `runs/scaling_distill_v4pg12/` |
| `run_s4_pro_distill.py` | `S4-Pro` dual-grandmaster (`v4 + v3`) capacity reallocation (`<=61K`) | `runs/s4_pro_dual_distill/` |
| `run_s4_depth_ablation.py` | Depth vs width vs weight-sharing ablation (`<=59K`) | `runs/s4_depth_ablation/` |
| `run_s4_fixed_k_ablation.py` | `Fixed-K` (`K=3/4`) vs `Multi-K` (`K=1..4`) ablation on `58.7K` | `runs/s4_fixed_k_ablation/` |
| `run_s5_pro_distill.py` | `S5-Pro` (`<=21.5K`, no `draw_head`, `gf=32`) dual-teacher search | `runs/s5_pro_dual_distill/` |
| `run_s5_tri_teacher.py` | 3-teacher weak-lineage dilution test (`rl_zero_s5` at `0/20/33%`) | `runs/s5_tri_teacher/` |
| `run_s5_l10_ensembles.py` | `L10` TA bridge / quad-bloodline / 5-teacher grand ensemble (`21K`) | `runs/s5_l10_ensembles/` |
| `run_s4_ultra_penta.py` | 5-teacher `S4_Ultra` (`71K` & `84K`, no `draw_head`, `gf=32`) | `runs/s4_ultra_penta/` |
| `run_topology_ablation.py` | Exact zero-param-diff topology ablations (`U4 58.6K` & `U6 83.7K`) | `runs/topology_ablation/` |

## Training & Post-Processing Utilities

| Script | Purpose |
| :--- | :--- |
| `auto_v4_loop.sh` | Automated multi-stage `v4` RL self-play runner |
| `dagger_s5_g7.py` | Targeted DAgger fine-tuning of `S5` against Rust `G7` heuristic |
| `make_soup.py` | Checkpoint weight averaging (model soup) helper |
