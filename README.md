# misscvxdyn

Learning convex structured linear dynamical systems under missingness.

This repository contains the Python implementation and accompanying scripts for reproducing the numerical experiments and real-data applications in the paper:

https://arxiv.org/abs/2610.11869

## Installation

From the root directory of the repository, install the required dependencies:

```bash
pip install -r requirements.txt
```

Then install the package in editable mode:

```bash
pip install -e .
```

## Numerical experiments

The simulation experiments can be found in the `experiments/` directory.

### Subspace constraints

To run the simulations, execute:

```bash
python experiments/subspace.py
```

To generate the corresponding figures, execute:

```bash
python experiments/subspace_plots.py
```

The simulation results are saved in `experiments/results/`, and the figures are saved in `experiments/figures/`.

Once the simulation results have been generated, the plotting script can be run independently without repeating the simulations.

### Bi-isotonicity and Lipschitz constraints

To run the corresponding experiments, execute:

```bash
python experiments/bi-isotone.py
python experiments/lipschitz.py
```

## Real-data application

The real-data application uses the [Intel Berkeley Research Lab dataset](https://db.csail.mit.edu/labdata/labdata.html) collected by Peter Bodik, Wei Hong, Carlos Guestrin, Sam Madden, Mark Paskin, and Romain Thibaux (2004), consisting of approximately 2.3 million observations collected from 54 sensors. If you use this dataset or code in your research, please cite the original dataset creators.

For reproducibility, a gzip-compressed copy of the dataset is provided at:

```text
application/data/data_intel.txt.gz
```

The dataset can be read directly without manual decompression.

## Platform compatibility

The package and accompanying experiments have been tested on macOS and Linux.

On Windows, certain compiled dependencies of CVXPY may encounter compatibility issues with Windows application security policies. Users experiencing these issues are recommended to use Windows Subsystem for Linux (WSL2) and follow the standard Linux installation instructions.