import torch
from torch.optim import Optimizer
import copy

class RBO(Optimizer):
    """
    Rolling Ball Optimizer (Simplified).
    Simulates 'smoothing' by adding Gaussian noise to gradients before the update.
    This is a proxy for the 'ironing out wrinkles' effect described in the research.
    """
    def __init__(self, params, lr=1e-3, smoothing_radius=0.01):
        defaults = dict(lr=lr, smoothing_radius=smoothing_radius)
        super(RBO, self).__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            radius = group['smoothing_radius']
            lr = group['lr']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                # Add noise to gradient to simulate averaging over a ball
                noise = torch.randn_like(p.grad) * radius
                smoothed_grad = p.grad + noise
                
                # Standard SGD update with smoothed gradient
                p.data.add_(smoothed_grad, alpha=-lr)

        return loss

class SWA:
    """
    Stochastic Weight Averaging (SWA) utility.
    """
    def __init__(self, model):
        self.model = model
        self.swa_model = copy.deepcopy(model)
        self.swa_model.eval()
        self.n_models = 0
        
        # Initialize SWA weights to zero
        for p in self.swa_model.parameters():
            p.data.zero_()

    def update(self, model):
        """
        Updates the SWA model with the current model's weights.
        """
        self.n_models += 1
        alpha = 1.0 / self.n_models
        
        for swa_p, p in zip(self.swa_model.parameters(), model.parameters()):
            swa_p.data.mul_(1.0 - alpha).add_(p.data, alpha=alpha)

    def swap(self):
        """
        Swaps the SWA weights into the main model.
        """
        for p, swa_p in zip(self.model.parameters(), self.swa_model.parameters()):
            p.data.copy_(swa_p.data)
            
    def get_model(self):
        return self.swa_model
