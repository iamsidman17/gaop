import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from copy import deepcopy
import ssl

# GAOP Imports
from gaop.models import ResNetMini, PlainNetMini
from gaop.diagnostics import compute_hessian_metrics, plot_linear_interpolation
from gaop.utils import get_device

# Fix for SSL
ssl._create_default_https_context = ssl._create_unverified_context

def train_and_probe(model_class, name, device, epochs=8):
    print(f"\n--- Starting Experiment: {name} ---")
    model = model_class().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Data (CIFAR-10)
    transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)
    
    # Metrics
    loss_history = []
    sharpness_history = []
    
    # Store initial weights
    w_init = deepcopy(model.state_dict())

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for i, (inputs, targets) in enumerate(trainloader):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        scheduler.step()
        avg_loss = total_loss / len(trainloader)
        loss_history.append(avg_loss)
        
        # --- PROBING PHASE (Using GAOP) ---
        sharpness = compute_hessian_metrics(model, criterion, trainloader, max_iter=10)
        sharpness_history.append(sharpness)
        
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Max Eigenvalue (Sharpness): {sharpness:.4f}")
        
    return model, w_init, loss_history, sharpness_history

def main():
    device = get_device()
    print(f"Running on: {device}")
    
    # 1. Train ResNet (The Good Geometry)
    resnet_model, res_init, res_loss, res_sharpness = train_and_probe(ResNetMini, "ResNet (Skip Connections)", device)
    res_final = deepcopy(resnet_model.state_dict())
    
    # 2. Train PlainNet (The Bad Geometry)
    plain_model, plain_init, plain_loss, plain_sharpness = train_and_probe(PlainNetMini, "PlainNet (No Skips)", device)
    plain_final = deepcopy(plain_model.state_dict())

    # 3. Generate Results Dashboard
    print("\nGenerating Dashboard...")
    plt.figure(figsize=(15, 5))

    # Plot A: Training Curve
    plt.subplot(1, 3, 1)
    plt.plot(res_loss, label='ResNet (Skip)', color='blue')
    plt.plot(plain_loss, label='Plain (No Skip)', color='red')
    plt.title("Optimization Speed")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot B: Sharpness (Geometry)
    plt.subplot(1, 3, 2)
    plt.plot(res_sharpness, label='ResNet Sharpness', color='blue', linestyle='--')
    plt.plot(plain_sharpness, label='Plain Sharpness', color='red', linestyle='--')
    plt.title("Landscape Geometry (Sharpness)\nLower is Flatter/Better")
    plt.xlabel("Epoch")
    plt.ylabel(r"Top Eigenvalue ($\lambda_{max}$)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot C: 1D Landscape Interpolation (Using GAOP)
    plt.subplot(1, 3, 3)
    
    # Prepare a loader for interpolation
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    loader = torch.utils.data.DataLoader(trainset, batch_size=256, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    
    # ResNet 1D
    x, y_res = plot_linear_interpolation(resnet_model, res_init, res_final, loader, criterion, output_path="temp_res.png")
    plt.plot(x, y_res, color='blue', label='ResNet Path')
    
    # PlainNet 1D
    x, y_plain = plot_linear_interpolation(plain_model, plain_init, plain_final, loader, criterion, output_path="temp_plain.png")
    plt.plot(x, y_plain, color='red', label='PlainNet Path')
    
    plt.title("1D Optimization Path Vis")
    plt.xlabel("Interpolation Coeff (0=Init, 1=Final)")
    plt.ylabel("Loss Basin Depth")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("experiment_results.png")
    print("\nSUCCESS: Analysis complete. 'experiment_results.png' generated.")

if __name__ == "__main__":
    main()
