import torch
import torch.nn as nn
from torch.utils.data import DataLoader

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_random_direction(model):
    """
    Generates a random direction vector (list of tensors) with the same shape as model parameters.
    """
    direction = []
    for p in model.parameters():
        if p.requires_grad:
            direction.append(torch.randn_like(p))
    return direction

def normalize_direction(direction, model):
    """
    Applies filter normalization to the direction vector.
    d_l,normalized = d_l / ||d_l|| * ||theta_l||
    """
    normalized_direction = []
    for d, p in zip(direction, model.parameters()):
        if p.requires_grad:
            norm_d = torch.norm(d) + 1e-10
            norm_p = torch.norm(p) + 1e-10
            normalized_direction.append(d / norm_d * norm_p)
    return normalized_direction
