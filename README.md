# FaultNet

This archive contains the trained models, example earthquake catalog, and Jupyter notebook used to apply **FaultNet**, a deep-learning framework for reconstructing three-dimensional fault structures from earthquake hypocenters.

FaultNet uses two PointNet++-based models followed by agglomerative clustering and fault surface reconstruction by radial basis function. The first model, denoising model, identifies fault-related earthquakes and removes background seismicity. The second model, feature learning model, maps the remaining earthquakes into an embedding space in which earthquakes associated with the same fault have similar representations. Pairwise similarities estimated from overlapping spatial windows are combined into a global distance matrix and used for clustering. The resulting earthquake clusters can then be reconstructed as continuous three-dimensional fault surfaces using radial basis function (RBF) interpolation.

## Files and directories

- `apply_FaultNet.ipynb`  
  Main notebook demonstrating the complete FaultNet inference workflow, including:
  1. loading the trained models;
  2. loading and visualizing an earthquake catalog;
  3. selecting a sliding-window size;
  4. identifying fault-related earthquakes;
  5. learning feature embedding and agglomerative clustering;
  6. reconstructing fault surfaces using RBF interpolation; and
  7. evaluating and visualizing the reconstructed surfaces.

- `example_catalog.npy`
  Example earthquake catalog used in the notebook. The array has shape `(N, 5)`, with columns:
  `x, y, z, horizontal_location_error, vertical_location_error`.
  Spatial coordinates and location uncertainties should use consistent distance units (km in the provided example).
  Users can replace it with another earthquake catalog following the same format. Coordinates and uncertainties should be expressed in a consistent Cartesian coordinate system and distance unit.

- `example_prediction.npy`  
  Example FaultNet clustering output corresponding to `example_catalog.npy`. It contains one integer label per earthquake. A label of `-1` denotes background seismicity or clusters excluded by the minimum-size criterion (50 events); non-negative integers identify reconstructed fault clusters.

- `model_I_denoising/`  
  Trained denoising model for distinguishing fault-related earthquakes from background seismicity. The trained weights used by the notebook are stored in `checkpoints/best_model.pth`.

- `model_II_feature_learning/`  
  Trained feature learning model for generating 8-dimensional embedding representations of fault-related earthquakes. The trained weights used by the notebook are stored in `checkpoints/best_model.pth`.

- `Pointnet_Pointnet2_pytorchmaster/`  
  PointNet++ implementation and supporting source code used by the FaultNet models. This directory is based on a PyTorch implementation of PointNet/PointNet++ and retains its associated license information.

- `requirements.txt`  
  Python packages required by the main FaultNet notebook.

## Installation

Python 3 is required. To install the main dependencies, run:

```bash
pip install -r requirements.txt
```

The supplied notebook loads the trained neural networks on the CPU by default. PyTorch can be configured separately for CUDA-enabled GPU execution if desired.



## Citation

If you use FaultNet or the materials in this archive, please cite the associated FaultNet publication and this Zenodo record.

Hu, Y. H., & Beroza, G. C. (2026, 08). FaultNet: Deep Learning Reconstruction of Three-Dimensional Fault Geometry from Earthquake Hypocenters. Poster Presentation at 2026 SCEC Annual Meeting.

Hu, Y., & Beroza, G. (2026). FaultNet: Inferring Complex Fault Structures from Earthquake Hypocenter Distributions [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.22837108

## Acknowledgments

This work was supported by the Department of Energy (Basic Energy Sciences; Award Number DE-SC0026319) and the Statewide California Earthquake Center (Contribution No.15688). SCEC is funded by NSF Cooperative Agreement EAR-2225216 and USGS Cooperative Agreement G26AC00077.

## License

Please refer to the license information distributed with the relevant source-code components. Before public release, add the license selected for the FaultNet-specific code and trained models to the top-level archive.
