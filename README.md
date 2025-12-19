# GIB-PINN-Robustness

This repository contains the code implementation for the paper **"Enhancing Learning Rate Robustness of Physics-Informed Neural Networks via Graph Inductive Bias"**.

This project aims to address the critical challenge of high sensitivity to initial learning rates in Physics-Informed Neural Networks (PINNs). By introducing Graph Inductive Bias (GIB), we leverage the topological structure of Graph Neural Networks (GNNs) as a "Geometric Low-pass Filter." This effectively smooths gradient oscillations during optimization and significantly improves model robustness across varying learning rates.

## 📂 File Structure Description

The main files and their specific roles are as follows:

```text
GIB-PINN-Robustness
│
├─ baseline.py
│  Description: Baseline model training script.
│  Role: Used to train the traditional Fully-Connected PINN (FC-PINN) model as a benchmark for comparison.
│
├─ config.py
│  Description: Global configuration file.
│  Role: Centrally manages experimental parameters. You can modify PDE types (e.g., Allen-Cahn, Diffusion),
│        problem dimensions (1D/2D), physical parameters (e.g., viscosity nu), output paths, etc.
│
├─ model.py
│  Description: Neural network architecture definitions.
│  Role: Contains code for all model structures involved in the project, including the baseline MLP
│        and the GIB-enhanced GAT-PINN and MPM-PINN.
│
├─ tool.py
│  Description: Tools and preprocessing module.
│  Role: Provides auxiliary functions, primarily for constructing spatiotemporal graph structures
│        (converting grids to graph data) and data preprocessing operations.
│
├─ train.py
│  Description: Main training script.
│  Role: Used to train GNN-based PINN models. It reads configurations from `config.py`,
│        initializes networks from `model.py`, performs training, and saves model weights.
│
├─ visual.py
│  Description: Visualization script.
│  Role: Loads trained result files to plot loss function curves, prediction heatmaps, and
│        interactive spatiotemporal evolution animations.
│
└─ result/
   Description: Directory for storing experimental results.
   Role: Automatically saves training logs, prediction data (.npy/.npz), and images for different equations.
   ├─ Allen-Cahn/              # 1D Allen-Cahn Equation results
   ├─ diffusion/               # 1D Diffusion Equation results
   ├─ diffusion_2d/            # 2D Diffusion Equation results
   └─ convection_diffusion_2d/ # 2D Convection-Diffusion Equation results
