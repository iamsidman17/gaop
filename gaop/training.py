import torch
import torch.nn as nn
import numpy as np
from .utils import get_device
from .diagnostics import compute_hessian_metrics

class GNSMonitor:
    """
    Monitors the Gradient Noise Scale (GNS).
    B_noise = Tr(Sigma) / ||G_true||^2
    """
    def __init__(self):
        self.gradient_history = []
        
    def update(self, model):
        """
        Captures gradients from the current step.
        Should be called before optimizer.step() and zero_grad().
        """
        grads = []
        for p in model.parameters():
            if p.grad is not None:
                grads.append(p.grad.view(-1).cpu().detach())
        if grads:
            self.gradient_history.append(torch.cat(grads))
            
    def compute_gns(self, window_size=10):
        """
        Computes GNS over the last `window_size` steps.
        """
        if len(self.gradient_history) < window_size:
            return 0.0
        
        recent_grads = torch.stack(self.gradient_history[-window_size:])
        
        # Mean gradient (approximation of G_true)
        mean_grad = torch.mean(recent_grads, dim=0)
        g_true_norm_sq = torch.sum(mean_grad**2).item()
        
        if g_true_norm_sq == 0:
            return 0.0
            
        # Trace of covariance matrix
        # Tr(Sigma) = E[||g||^2] - ||E[g]||^2
        mean_sq_norm = torch.mean(torch.sum(recent_grads**2, dim=1)).item()
        trace_sigma = mean_sq_norm - g_true_norm_sq
        
        gns = trace_sigma / g_true_norm_sq
        return gns
    
    def reset(self):
        self.gradient_history = []

class AdaptiveTrainer:
    """
    Trainer that adjusts training based on GNS and Hessian metrics.
    """
    def __init__(self, model, train_loader, criterion, optimizer, device=None):
        self.model = model
        self.train_loader = train_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device if device else get_device()
        self.gns_monitor = GNSMonitor()
        self.history = {'loss': [], 'gns': [], 'hessian_eig': []}
        
    def train_epoch(self, epoch_idx, adaptive=True):
        self.model.train()
        self.model.to(self.device)
        
        total_loss = 0
        
        for batch_idx, (inputs, targets) in enumerate(self.train_loader):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            
            # Monitor GNS
            self.gns_monitor.update(self.model)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Periodic checks (e.g., every 50 batches)
            if batch_idx % 50 == 0 and batch_idx > 0:
                gns = self.gns_monitor.compute_gns()
                self.history['gns'].append(gns)
                
                # Adaptive Logic (Simplified)
                if adaptive:
                    # If GNS is very high, it means gradients are noisy (Regime 1).
                    # If GNS is low, gradients are deterministic (Regime 2).
                    # We want to stay at the "Edge".
                    pass # Placeholder for complex batch size adjustment logic
        
        avg_loss = total_loss / len(self.train_loader)
        self.history['loss'].append(avg_loss)
        
        # End of epoch diagnostics
        hessian_eig = compute_hessian_metrics(self.model, self.criterion, self.train_loader)
        self.history['hessian_eig'].append(hessian_eig)
        
        print(f"Epoch {epoch_idx}: Loss={avg_loss:.4f}, Max Hessian Eig={hessian_eig:.4f}")
        
        # Adaptive Learning Rate based on Hessian
        # eta < 2 / lambda_max
        if adaptive and hessian_eig > 0:
            max_stable_lr = 2.0 / hessian_eig
            # Check current LR
            for param_group in self.optimizer.param_groups:
                if param_group['lr'] > max_stable_lr:
                    print(f"  [Adaptive] Reducing LR from {param_group['lr']:.4f} to {max_stable_lr:.4f} (Stability)")
                    param_group['lr'] = max_stable_lr * 0.9 # Safety margin
