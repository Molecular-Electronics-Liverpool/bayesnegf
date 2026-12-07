# BayesNEGF

<!-- ![Python versions](https://img.shields.io/pypi/pyversions/bayesnegf) -->
[![PyPI version](https://img.shields.io/pypi/v/bayesnegf)](https://pypi.org/project/bayesnegf/)
[![License: MIT](https://img.shields.io/pypi/l/bayesnegf)](LICENSE)
[![DOI](https://zenodo.org/badge/1459965894.svg)](https://doi.org/10.5281/zenodo.24379288)

## About

Bayesian inference on single-molecule electronics data for quantum transport. Uses dynamic nested sampling (dynesty) and non-equilibrium Green's functions (NEGF) to parameterise transport models and extract transmission spectra.


### Current Version

Barebones implementation in v0.2.1 similar to the initial scripts found in our recent work.  
Plans to extend this to a more user friendly general framework in the future are underway.
This codebase currently only supports the SSH tight-binding model.

Version 0.2.0 update: Reimplementation of transmission calculations to improve speed and accuracy. Approximately an order of magnitude faster than the previous implementation (v0.1.0).


## How to Cite

If you use bayesnegf or its code, please cite both the original methodology paper and the software release:

**Methodology & Original Work**
> J. M. F. Morris, and A. Vezzoli. *Bayesian Hamiltonian Inference of the Oligoyne-Cumulene Transition in Linear Carbon Chains*, ChemRxiv, 2026, https://doi.org/10.26434/chemrxiv.15012744/v1

**Software Package**
> J. M. F. Morris, and A. Vezzoli (2026). *bayesnegf: A Single-Molecule Bayesian Inference Quantum Transport Package*, (Version 0.2.1), https://doi.org/10.5281/zenodo.24379288


## Installation

Requires python >= 3.10

### Install from PyPI (Recommended)
To install the core `bayesnegf` library to use in your own scripts, run:
```bash
pip install bayesnegf
```

### Installing from Source (For Development and Example Scripts)
If you wish to run or modify the scripts in `scripts/` or modify the source code, clone the repository and install:

```bash
git clone https://github.com/Molecular-Electronics-Liverpool/bayesnegf.git
cd bayesnegf
pip install .
```


## Repository Structure & Modules

| Module | Description |
| --- | --- |
| src/bayesnegf/transmission.py | SSH Hamiltonian, Stark shifts, WBL self-energies, NEGF transmission function calculation. |
| src/bayesnegf/iv.py | Landauer–B&uuml;ttiker current integration. |
| src/bayesnegf/optimisation.py | Prior transform and log-likelihood functions for `dynesty` |
| scripts/run_bayesnegf.py | Runs dynamic nested sampling on exp median I-V file in parallel. |
| scripts/post_process.py | Slices posterior distributions and calculates the weighted I-V and T(E) and credible interval |
| scripts/extract_parameters.py | Calculates the weighted medians, credible intervals and derived quantities of the posterior parameters  |
| scripts/plot_corner.py | Produces the weighted corner plots of the posterior space. |


## Example Usage (Cn = 8 SSH chain)

**1. Run the sampling (args: input_file, output_dir, N_atoms)**  
```bash
python scripts/run_bayesnegf.py ./data/C8_Med.txt ./Processed 8
```
**2. Post-process the SSH chains and generate I-V and T(E) envelopes (run with --help for slicing options)** 
```bash 
python scripts/post_process.py --raw_file ./Processed/C8_Med_RawChain.txt --save_dir ./Processed --N 8 --exp_file ./data/C8_Med.txt
```


## Future Plans

**Planned extensions:**  

* **The Single Level Model - SLM (Breit-Wigner):** The simplest model a molecular junction can take. With optional temperature dependence.
  
* **The 2-Level Model:** A step up from the SLM, for tracking transport gap trends.
  
* **o/m/p-Benzene Model:** An abstracted model for archetypal quantum interfering systems to locate DQI nodes.
  
* **Joint-Conditioning:** Enabling combinations of I-V curves, dI/dV, d2I/dV2 (from analogue sources e.g. lock-in methods), polar environments etc to improve the likelihood function and increase constraints.
