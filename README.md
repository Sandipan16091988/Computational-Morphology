# Computational Morphology: Learned Activation Shapes Record How a Network Was Trained

Code for the paper of the same title (Sandipan Datta, 2026; paper forthcoming).
The run records of all 560 runs are on Zenodo (https://doi.org/10.5281/zenodo.25557987); this code is archived on Zenodo
(https://doi.org/10.5281/zenodo.25557837, version 1.0.0).

AGRNU is a learnable activation with seven parameters per unit. The paper trains small networks with it and reads the
mix of curve shapes its units learn (the shape census) as a record of how each network was trained.

## What is here

| Path | What it is |
| --- | --- |
| `agrnu_code/` | the AGRNU unit, static activations and SeqNet (`agrnu_core.py`); the six tasks (`tasks.py`); training (`train.py`); the calibrated shape census (`agrnu_census.py`); run bookkeeping (`morph_runs.py`); the parallel CPU worker (`grid_worker.py`) |
| `agrnu_arch_code/` | the transformer and causal convolutional network of Section 7 (`agrnu_arch.py`, `arch_worker.py`) |
| `run_grid.py` | trains the 385-run grid (Section 3.5); `start_grid.bat`, `stop_grid.bat`, `restart_after_lr.py` |
| `gelu_fourwave_ambiguous.py` | trains the 10-run follow-up (Section 9.5) |
| `cross_architecture_runs.py` | trains the 105 runs in the transformer and the CNN (Section 7) |
| `confound_bulletproofing.py` | trains the 60 learning-rate runs (Section 8.4) |
| `agrnu_morph/results/grid_checkpoint_analysis.py` | census, reproducibility, distances and performance; Figures 2, 4 and 8 |
| `agrnu_morph/results/census_decoding.py` | Section 5.2 and Figure 3 |
| `agrnu_morph/results/census_phases.py`, `census_tier1_figures.py` | earlier analyses of the first finished runs (5K to 20K) |
| `agrnu_cross_arch/results/cross_arch_analysis.py` | Section 7, Figures 5 and 6 |
| `agrnu_cross_arch/results/within_arch_decoding.py` | the within-network task rows of Section 7.2 |
| `confound_checks.py` | Sections 8.1 to 8.3; reads each unit's parameters from the released checkpoints |
| `lr_confound_analysis.py` | Section 8.4 and Figure 7 |
| `section9_scores.py` | Section 9.4, S1 and S5; checks 88 printed numbers against the paper |
| `paper_figures/` | the copies of the four figure scripts that drew the paper's figures; they differ only in titles and labels and rebuild identical tables |
| `env_check.py` | prints the Python, PyTorch and GPU it finds |

The training scripts write their plan before the first run. The analysis scripts only read run records.

## Rebuilding the tables

1. Install Python 3.12 and the packages in `requirements-analysis.txt`, the versions that made the paper's tables
   (`requirements.txt` holds the training environment). Under the training environment's older scikit-learn, one
   correlation in `confound_checks_tests.csv` differs in the 16th decimal place.
2. Download the run records from Zenodo (https://doi.org/10.5281/zenodo.25557987) and unzip each archive into this folder, so that `agrnu_morph/`,
   `agrnu_cross_arch/`, `agrnu_lr_confound/` and `agrnu_followup_gelu_fourwave/` sit beside the scripts.
3. Run an analysis script, for example `python section9_scores.py .`. Each script's header lists its options;
   `--archive` points at this folder.

## Training

All 560 runs trained on one desktop CPU (an AMD Ryzen 5 3600). `run_grid.py` writes to `DESKTOP_ROOT` (line 29):
set it to your own folder first. The `.bat` launchers are for Windows and assume the code sits in `E:\AGRNUARCHIVE`; edit their `cd` line to match. The datasets are downloaded on first use (the Free Spoken Digit Dataset v1.0.10 and
Tiny Shakespeare from GitHub, MNIST through torchvision); the physics and cross-modal data are generated.

## Not released

Per-unit detail records, practice runs and downloaded datasets are not part of the release. Every analysis script
runs from the Zenodo records alone, except check C7 of `confound_checks.py` (the practice-run comparison in Section 8.4),
which is skipped when the practice runs are absent.

## Use of AI

The experiments were designed, coded and analysed with Claude (Anthropic), working from the author's hypotheses and
the AGRNU unit; the author ran every training run and checked the results. See the paper's Use of AI section.

## License and citation

Code under the MIT License (`LICENSE`). Please cite the paper; `CITATION.cff` holds the details.
