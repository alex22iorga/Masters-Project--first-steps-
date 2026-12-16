# Master's Project (First Steps)

This project predicts the electric field produced by a metasurface made of titanium dioxide (TiO₂) pillars. Simulating each design in Tidy3D is slow and costly, so the aim is a model that predicts the field much faster.

The approach combines physics and machine learning. A simple physical approximation gives a rough estimate of the field, and a machine learning model learns to correct what that approximation gets wrong. The model takes the nine pillar diameters of a 3×3 cell as input and predicts the part of the Tidy3D field that the approximation misses, compressed with PCA. Two approximations were used: first the local phase approximation (LPA), then the coupled-dipole approximation (CDA), which also includes the coupling between neighbouring pillars. Several models were tried: linear regression, RBF, XGBoost, MLP and graph neural networks (GNN). The final GNN was also tested on inverse design.

## Notebooks

The `notebooks/` folder holds the written notes as PDFs:

- `Task 1.pdf` and `Task 2.1.pdf`: notes for those tasks
- `Presentation.pdf`: the project presentation
- `Final Report - Alexandru Iorga.pdf`: the final report

The notes follow the order in which the work was done, which is the same order as the task folders below.

## Repository structure

Each task folder has a `Description.txt` with more detail on what it contains.

- `Task 1 - PCA/` compares the simulation tools (Tidy3D and RCWA) and builds the first surrogate models. PCA compresses the field well (21 components explain over 99.5% of the variance), but none of the first models could predict those components accurately.
- `Task 2 - Surrogate Models/` covers the search for a better model:
  - 2.1: RBF, XGBoost and GNN models with the LPA as the physical estimate. Sampling moves from Latin Hypercube to Sobol.
  - 2.2: a gradient-based approach that recovers the diameters by optimising through the LPA directly. Abandoned because it was slower than XGBoost and no more accurate.
  - 2.3: a smoothed LPA that removes the hard step in amplitude and phase at the pillar edges.
  - 2.4: the CDA replaces the LPA as the physical estimate. From here on, only the GNN is developed.
  - 2.5: the cross-polarized CDA, later GNN versions, and the first tests on the trained models (averaging several runs, inverse design).
- `Task 3 - Final Relevant Documents/` contains the final scripts needed to run the whole pipeline.
- `jonny-batch-cli/` is a helper for running scripts as AWS Batch jobs.

## Running the pipeline

The scripts in `Task 3 - Final Relevant Documents/` run in this order:

1. `Tidy3D.py`: draws Sobol samples of the nine diameters and simulates them on the Tidy3D cloud.
2. `LPA_Gaussian.py`: computes the LPA field for every sample.
3. `Checks_Before_v3.py`: checks to run before training the GNN.
4. `CDA_field_v2.py`: computes the CDA field for every sample (uses `CDA_physics_v2.py`).
5. `compare_v12_GNN.py`: trains the GNN and saves the model.
6. `Inverse_Design.py` and `Error_Average.py`, in either order: test the trained model on inverse design, and check whether averaging several runs lowers the error.

The inputs and outputs of each step are listed in that folder's `Description.txt`.

## Data

Large simulation files (`.hdf5`, `.h5`, `.npz`, `.zip`) are not tracked in git. Steps 2 and 4 regenerate the LPA and CDA field files (about 39 GB and 19 GB). Step 1 can re-run the Tidy3D sweep, but that uses Tidy3D cloud credits. The Tidy3D data is saved on the Google Drive. 