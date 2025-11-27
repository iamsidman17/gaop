import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from gaop.diagnostics import get_jacobian_spectrum, plot_landscape
from gaop.training import AdaptiveTrainer
from gaop.utils import get_device
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

def main():
    device = get_device()
    print(f"Using device: {device}")

    # 1. Data Preparation
    print("Preparing Data...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                            download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=128,
                                              shuffle=True, num_workers=2)

    # 2. Model Definition (Simple CNN)
    print("Initializing Model...")
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.ReLU(),
        nn.AvgPool2d(2, 2),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.ReLU(),
        nn.AvgPool2d(2, 2),
        nn.Flatten(),
        nn.Linear(64 * 8 * 8, 128),
        nn.ReLU(),
        nn.Linear(128, 10)
    ).to(device)

    # 3. Pre-Training Geometric Health Check
    print("\n--- Phase I: Pre-Training Geometric Health Check ---")
    print("Computing Jacobian Spectrum (this may take a moment)...")
    spectrum = get_jacobian_spectrum(model, trainloader, max_samples=50)
    if len(spectrum) > 0:
        cond_number = spectrum.max() / (spectrum.min() + 1e-6)
        print(f"Jacobian Condition Number: {cond_number:.2f}")
        if cond_number > 10:
            print("Warning: High condition number! Consider adding Batch Normalization.")
    else:
        print("Skipping Jacobian check (failed or empty).")

    # 4. Training with GAOP
    print("\n--- Phase II: Dynamic Training Calibration ---")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    
    trainer = AdaptiveTrainer(model, trainloader, criterion, optimizer, device=device)
    
    print("Starting Training (3 Epochs)...")
    for epoch in range(3):
        trainer.train_epoch(epoch)

    # 5. Post-Training Analysis
    print("\n--- Phase III: Landscape Visualization ---")
    print("Generating Loss Landscape Plot...")
    plot_landscape(model, criterion, trainloader, output_path="cifar10_landscape.png")
    print("Done! Check 'cifar10_landscape.png'.")

if __name__ == "__main__":
    main()
