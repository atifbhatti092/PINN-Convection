# Low loss, wrong solution: PINNs for convection-dominated problems

Code and raw results for the paper by Muhammad Atif Sultan and Ishwa Shoukat (University of Lahore, Sargodha Campus).

| Folder | Content |
|---|---|
| notebooks/ | Colab notebooks, one per experiment |
| results/linear_1d | Main linear study (120 runs) |
| results/burgers_1d | Main Burgers study (100 runs) and finite difference baseline |
| results/ablation | Ablation (160 runs) |
| results/two_dim | 2D study (80 runs) |
| results/remedies | Loss weighting, domain decomposition, repeated runs (65 runs, run by an AI assistant) |
| results/verify_refine | Verify-and-refine study (180 runs) |
| figures/ | Figures used in the paper |
| scripts/ | verify_results.py, run_remedies.py |

## Check the numbers
    pip install -r requirements.txt
    python scripts/verify_results.py

## Re-run
Open a notebook in Google Colab, run with QUICK = True, then QUICK = False. Results can differ slightly between machines.
`scripts/run_remedies.py` stops after about five minutes; run it repeatedly from the repository root until all jobs are done.

Library versions used on Colab were not recorded.
