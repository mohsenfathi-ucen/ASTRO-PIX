# ASTRO-PIX

**Faceted optical emulator for controlled subhalo perturbations in strong gravitational lensing**

Mohsen Fathi — Centro de Investigación en Ciencias del Espacio y Física Teórica (CICEF), Universidad Central de Chile, Chile. [ORCID](https://orcid.org/0000-0002-1602-0722).

This repository package contains numerical scripts and synthetic data associated with the CP27 author-review manuscript. No laboratory observations or astronomical observations are included. Results describe a scalar, monochromatic thin-phase model and idealized relay, not a fabricated device. The simulations use fixed random seeds where specified in the scripts and JSON records.

## Contents

- `calculations/CP09`–`CP13`: original design, wave calculations, local parameter recovery, nonlinear deterministic fits and facet comparison; selected archived arrays and tables.
- `calculations/CP19`: targeted numerical sampling checks.
- `calculations/CP21`: independent scalar propagation checks, hard-pupil tests, geometry and stronger comparisons.
- `calculations/CP22`: parameter sweeps, targeted tests, tolerance ensembles, noisy fits and local identifiability tests; input parameters, results and reproducibility notebook.
- `figures/reference`: six exact figure PDFs from the CP27 source. `figures` also includes plotting scripts (the CP15 redraw uses the unpacked data; older plots are not all used in the final paper).
- `checks`: an audit of archived arrays and the recorded CP26 reference audit. This is an algebra/data consistency check, not a replacement for a full simulation run.

## Setup and check

Use Python 3.8 or later in a compatible environment. Install NumPy, SciPy, Matplotlib and SymPy. Choose package releases compatible with your Python version. Jupyter is optional for executing notebooks.

```sh
python -m pip install -r requirements.txt
python checks/verify_results.py
```

The check recomputes 1,120 image-error metrics from 280 archived rows and checks tolerance and noisy-fit summaries. It does not run the nonlinear optimizer. The reference audit includes an additional manuscript structural check that is not part of this public data-only package.

## Reproducing the main extended numerical study

The one-cell notebook `calculations/CP22/ASTRO_PIX_CP22_reproduction.ipynb` contains the computational scripts. Alternatively, run these scripts in order from a **copy** of `calculations/CP22` to avoid overwriting archived outputs:

```sh
python sweep.py
python targeted.py
python tolerance_fit.py
python diagnostic.py
python summarize.py
python redraw_cp22_accessible.py
```

The calculations write to `CP22_results`. Full execution can be computationally expensive. The original scripts were executed during the research; the entire notebook has not been independently rerun. The recorded numerical software versions and seeds are in the JSON records. CP21 can similarly be reproduced by running `test.py` followed by `extra.py` from a copy of `calculations/CP21`. The older notebooks/scripts are provided for provenance and may have their own outputs and dependencies. Do not interpret successful optimizer termination as calibrated coverage.

For the earlier overview and facet plots, run `python figures/redraw_cp15.py` from the repository root. It creates `generated_figures/`; some plots are historical. The corrected schematic source is `figures/fix_relief_layout.py`. The reference PDFs are supplied separately so the exact published-draft plots are accessible even without rerunning rendering.

## Citation and reuse

Please cite the associated paper when bibliographic details become available. No DOI or release has yet been assigned to this package. A reuse license is to be selected by the author before release; public availability does not by itself grant a reuse license.
