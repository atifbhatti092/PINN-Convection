# Low loss, wrong solution: PINNs for convection-dominated problems

Code and raw results for the paper by Muhammad Atif Sultan and Ishwa Shoukat (University of Lahore, Sargodha Campus).

| Folder | Content |
|---|---|
| notebooks/ | Colab notebooks, one per experiment |
| `linear_1d Result/` | Main linear study (120 runs) |
| `burgers_1d Result/` | Main Burgers study (100 runs) and finite difference baseline |
| `ablation Result/` | Ablation (160 runs) |
| `two_dim Result/` | 2D study (80 runs) |
| `remedies Result/` | Loss weighting, domain decomposition, repeated runs (65 runs, run by an AI assistant) |
| `verify_refine Result/` | Verify-and-refine study (180 runs) |
| figures/ | Figures used in the paper |
| scripts/ | verify_results.py, run_remedies.py |

## Check the numbers
    pip install -r requirements.txt
    python scripts/verify_results.py

## Re-run
Open a notebook in Google Colab, run with QUICK = True, then QUICK = False. Results can differ slightly between machines.
`scripts/run_remedies.py` writes to `results/remedies` and stops after about five minutes; run it repeatedly from the repository root until all jobs are done.

Library versions used on Colab were not recorded.

## Added in revision R1
| Folder | Content |
|---|---|
| `effort_control Result/` | Control experiment: residual points, random points, no new points (30 runs) |
| `reproducibility Result/` | Repeatability test (15 runs, run by an AI assistant) |

New scripts: repro.py, remedies_lim.py, cost_and_grid_sensitivity.py, make_figures.py.
