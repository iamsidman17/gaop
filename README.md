# GAOP: Geometric-Adaptive Optimization Protocol

## Overview
This project addresses the challenge of **analyzing neural network loss landscape geometry** and its relationship to optimization dynamics. It provides a rigorous framework (`gaop`) and an empirical validation suite (`experiment.py`) to demonstrate how geometric properties like "flatness" and "convexity" correlate with trainability and generalization.

## Problem Statement Solution
The project solves the problem by:
1.  **Developing a Framework**: The `gaop` package provides reusable tools for:
    *   **Hessian Analysis**: Estimating the top eigenvalue ($\lambda_{max}$) to measure landscape sharpness.
    *   **Landscape Visualization**: Filter-normalized plotting and linear interpolation to map the terrain.
    *   **Adaptive Training**: Monitoring Gradient Noise Scale (GNS) to optimize batch sizes.
2.  **Empirical Validation**: The `experiment.py` script proves the theory by comparing:
    *   **ResNet (Skip Connections)**: Demonstrates smooth landscapes, low sharpness, and easy optimization.
    *   **PlainNet (No Skips)**: Demonstrates rugged landscapes, high sharpness, and difficult optimization.

## Project Structure

### 1. The `gaop` Library
*   `gaop/diagnostics.py`: Core tools for probing geometry (Jacobian, Hessian, Landscape Plots).
*   `gaop/training.py`: Adaptive training loops that respond to geometric signals.
*   `gaop/models.py`: Standardized benchmark architectures (ResNetMini, PlainNetMini).
*   `gaop/optimizers.py`: Specialized optimizers (RBO, SWA).

### 2. Experiments
*   `experiment.py`: The main validation script. It trains both ResNet and PlainNet, tracks their geometric properties in real-time, and generates a comparative dashboard (`experiment_results.png`).
*   `demo.py`: A simpler script demonstrating how to use `gaop` on a standard CNN.

## Usage

### Run the Validation Experiment
To reproduce the findings (ResNet vs PlainNet geometry):
```bash
python experiment.py
```
This will generate `experiment_results.png` showing:
1.  **Optimization Speed**: Loss curves.
2.  **Geometry**: Evolution of Hessian Sharpness (ResNet stays flatter).
3.  **Topology**: 1D Interpolation path (ResNet has a convex basin, PlainNet has barriers).

### Use the Library
To use GAOP in your own project:
```python
from gaop.diagnostics import compute_hessian_metrics
from gaop.training import AdaptiveTrainer

# ... define model ...
eig = compute_hessian_metrics(model, criterion, loader)
print(f"Current Sharpness: {eig}")
```

## Theoretical Background
*   **Flatness = Generalization**: Flatter minima are more robust to data shifts.
*   **Skip Connections = Convexity**: They smooth the landscape, preventing "shattered gradients".
*   **Hessian Spectrum**: The distribution of eigenvalues tells us how "stiff" the optimization path is.
