import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from .utils import get_device, get_random_direction, normalize_direction

def get_jacobian_spectrum(model, loader, max_samples=100):
    """
    Computes the singular values of the Jacobian matrix for a subset of data.
    """
    model.eval()
    device = get_device()
    model.to(device)
    
    jacobian_rows = []
    samples_processed = 0
    
    for inputs, _ in loader:
        if samples_processed >= max_samples:
            break
        
        inputs = inputs.to(device)
        batch_size = inputs.size(0)
        
        # We need to compute Jacobian per sample
        for i in range(batch_size):
            if samples_processed >= max_samples:
                break
            
            input_sample = inputs[i:i+1]
            input_sample.requires_grad_(True)
            output = model(input_sample)
            
            # Flatten output
            output_flat = output.view(-1)
            
            # Compute gradients for each output dimension
            for j in range(len(output_flat)):
                model.zero_grad()
                output_flat[j].backward(retain_graph=True)
                grad = []
                for p in model.parameters():
                    if p.grad is not None:
                        grad.append(p.grad.view(-1))
                
                if grad:
                    jacobian_rows.append(torch.cat(grad).cpu().detach())
            
            samples_processed += 1
            
    if not jacobian_rows:
        return np.array([])
        
    J = torch.stack(jacobian_rows)
    # Compute SVD
    try:
        _, S, _ = torch.svd(J)
        return S.numpy()
    except RuntimeError:
        # Fallback for large matrices if needed, or return empty
        print("Warning: Jacobian SVD failed (likely OOM). Returning empty spectrum.")
        return np.array([])

def compute_hessian_metrics(model, criterion, loader, num_batches=1, max_iter=20):
    """
    Estimates the top eigenvalue of the Hessian using Power Iteration (Hessian-Vector Product).
    """
    model.eval()
    device = get_device()
    model.to(device)
    
    # Initialize random vector v
    v = [torch.randn_like(p) for p in model.parameters()]
    # Normalize v
    v_norm = torch.sqrt(sum(torch.sum(vi**2) for vi in v))
    v = [vi / v_norm for vi in v]
    
    eigenvalue = 0.0
    
    # Get a fixed batch for estimation
    inputs, targets = next(iter(loader))
    inputs, targets = inputs.to(device), targets.to(device)
    
    for _ in range(max_iter):
        model.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # First backward (gradient)
        grads = torch.autograd.grad(loss, model.parameters(), create_graph=True)
        
        # Compute Hv (Hessian-vector product)
        # Hv = grad(grad * v)
        grad_v = sum(torch.sum(g * vi) for g, vi in zip(grads, v))
        Hv = torch.autograd.grad(grad_v, model.parameters(), retain_graph=True)
        
        # Update v
        # v_new = Hv / ||Hv||
        # eigenvalue = v^T * Hv
        
        # Compute eigenvalue estimate (Rayleigh quotient)
        # lambda = v^T * Hv
        eigenvalue = sum(torch.sum(vi * hvi) for vi, hvi in zip(v, Hv)).item()
        
        # Normalize Hv to get next v
        Hv_norm = torch.sqrt(sum(torch.sum(hvi**2) for hvi in Hv))
        if Hv_norm == 0:
            break
        v = [hvi / Hv_norm for hvi in Hv]
        
    return eigenvalue

def plot_landscape(model, criterion, loader, output_path="landscape.png", points=20):
    """
    Plots a 1D loss landscape along a normalized random direction.
    """
    model.eval()
    device = get_device()
    model.to(device)
    
    # Get a fixed batch
    inputs, targets = next(iter(loader))
    inputs, targets = inputs.to(device), targets.to(device)
    
    # Generate direction
    direction = get_random_direction(model)
    direction = normalize_direction(direction, model)
    
    # Save original weights
    original_weights = [p.data.clone() for p in model.parameters()]
    
    alphas = np.linspace(-1.0, 1.0, points)
    losses = []
    
    try:
        for alpha in alphas:
            # Perturb weights: theta + alpha * d
            for p, d, orig in zip(model.parameters(), direction, original_weights):
                p.data = orig + alpha * d
            
            with torch.no_grad():
                outputs = model(inputs)
                loss = criterion(outputs, targets).item()
                losses.append(loss)
                
    finally:
        # Restore original weights
        for p, orig in zip(model.parameters(), original_weights):
            p.data = orig
            
    plt.figure(figsize=(10, 6))
    plt.plot(alphas, losses, marker='o')
    plt.title("1D Loss Landscape (Filter Normalized)")
    plt.xlabel("Alpha (Perturbation Magnitude)")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.savefig(output_path)
    plt.close()
    print(f"Landscape plot saved to {output_path}")

def plot_linear_interpolation(model, w_init, w_final, loader, criterion, output_path="interpolation.png", points=20):
    """
    Plots the loss landscape along the linear path between two weight configurations.
    Theta(alpha) = (1 - alpha) * w_init + alpha * w_final
    """
    device = get_device()
    model.to(device)
    model.eval()
    
    # Get a fixed batch
    inputs, targets = next(iter(loader))
    inputs, targets = inputs.to(device), targets.to(device)
    
    alphas = np.linspace(-0.5, 1.5, points)
    losses = []
    
    # Save current state to restore later
    current_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    
    try:
        for alpha in alphas:
            # Interpolate
            theta_new = {}
            for k in w_init.keys():
                # Ensure tensors are on the same device
                p_init = w_init[k].to(device)
                p_final = w_final[k].to(device)
                theta_new[k] = (1 - alpha) * p_init + alpha * p_final
            
            model.load_state_dict(theta_new)
            
            with torch.no_grad():
                outputs = model(inputs)
                loss = criterion(outputs, targets).item()
                losses.append(loss)
                
    finally:
        model.load_state_dict(current_state)
        
    plt.figure(figsize=(10, 6))
    plt.plot(alphas, losses, marker='o')
    plt.title("Linear Interpolation Path")
    plt.xlabel("Alpha (0=Init, 1=Final)")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.savefig(output_path)
    plt.close()
    return alphas, losses
