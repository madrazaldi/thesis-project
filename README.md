# CAUSALOG Thesis Project

This repository contains the code, dataset, and final manuscript of the undergraduate thesis:

**Estimating the Effect of Risky Route Choice on Crash Risk in Urban Logistics Using Propensity Score Matching**

Muhammad Razan Alamudi, S1 Ilmu Komputer, Universitas Gadjah Mada, 2026

The project studies whether choosing shorter but riskier urban logistics routes affects crash and near-miss risk. It uses the CAUSALOG Synthetic Urban Logistics dataset and frames `route_risky` as the treatment variable for an exact within-vehicle Propensity Score Matching analysis.

The full six-chapter manuscript is [thesis/main.pdf](thesis/main.pdf).

The primary run retained 34,027 pairs across 120 vehicles. The crash contrast is +2.92 percentage points (95% vehicle-clustered CI 2.44–3.41). This is a conditional retained-sample estimate on a fixed synthetic artifact, not a real-world routing recommendation. See Chapter V for local subgroup imbalance and the distinction between clustered inference and pair-conditioned sensitivity, and Chapter III for provenance limitations.

## Repository contents

- `thesis/` - thesis PDF, LaTeX sources, generated tables and figures, and compact analysis evidence.
- `psm/` - analysis package, design diagnostics, and deterministic tests.
- `eda/` - exploratory data analysis script, its summary table, and its figures.
- `docs/analysis-protocol.md` - frozen specifications, acceptance rules, and failure contingency. The pipeline and the manuscript builder verify its hash.
- `causalog_synthetic_urban_logistics.csv` - synthetic urban logistics dataset with 96,000 trip segments and 43 variables.
- `causalog_full_data_dictionary_v2.json` - variable descriptions, types, units, and coding notes.
- `requirements.txt` - pinned Python environment.

## Dataset

The dataset is synthetic. It was supplied privately for this study by an external provider and does not describe real vehicles, drivers, or crashes. Chapter III of the thesis documents its generation context and what is not known about its origin, and Appendix A lists the SHA-256 digests of both files.

## Set up the environment

`requirements.txt` pins the analysis package versions recorded in `thesis/evidence/run_manifest.json`. The pins require Python 3.11 or newer; use Python 3.12 (the manifest records 3.12.14).

From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # bash/zsh; fish: activate.fish, csh: activate.csh; Windows: .venv\Scripts\activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
python3 -m pytest psm/tests -q       # expect: 28 passed
```

`.venv/` is git-ignored. Run every command below with the environment active, so that `python3` points to `.venv`.

To build the thesis PDF you also need a LaTeX engine: TeX Live 2022+ / MiKTeX with `pdflatex` and `bibtex`, which produced the committed PDF, or [Tectonic](https://tectonic-typesetting.github.io/).

## Reproduce the analysis and thesis

From the repository root:

```bash
python3 -m pytest psm/tests -q
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m psm.run_psm
python3 thesis/build_results.py
cd thesis
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

With Tectonic, replace the last five commands with `tectonic -X compile main.tex`.

The analysis follows `docs/analysis-protocol.md`: three fixed propensity specifications, five matching seeds, and a diagnostic gate before outcomes. If no candidate passes, it stops. The manuscript builder requires a completed run and verifies input, source, protocol, and result hashes before it refreshes the tables, figures, and evidence under `thesis/`.

The pipeline writes its full outputs to `psm/results/` and `psm/figures/`, which are git-ignored. It records the installed versions in `psm/results/run_manifest.json`, so compare them with `thesis/evidence/run_manifest.json` if results differ.

## Reproduce the exploratory analysis

From the repository root:

```bash
python3 eda/eda_causalog.py
```

The script writes `eda/summary_statistics.csv` and refreshes the PNG figures in `eda/figures/`. If a package is missing, it installs it with `pip` without a version pin, so install `requirements.txt` first.
