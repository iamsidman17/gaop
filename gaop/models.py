import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out

class ResNetMini(nn.Module):
    """
    A small ResNet for benchmarking landscape geometry.
    Represents 'Good' geometry (smooth, convex-like basins).
    """
    def __init__(self):
        super(ResNetMini, self).__init__()
        self.in_channels = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(16, 9, stride=1)
        self.layer2 = self._make_layer(32, 9, stride=2)
        self.fc = nn.Linear(32, 10)

    def _make_layer(self, out_channels, blocks, stride):
        layers = []
        layers.append(ResidualBlock(self.in_channels, out_channels, stride))
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out

class PlainNetMini(nn.Module):
    """
    A small PlainNet (VGG-style) for benchmarking landscape geometry.
    Represents 'Bad' geometry (rugged, chaotic landscape).
    """
    def __init__(self):
        super(PlainNetMini, self).__init__()
        layers = []
        # Stage 1 (16 channels)
        layers.append(nn.Conv2d(3, 16, 3, 1, 1))
        layers.append(nn.BatchNorm2d(16))
        layers.append(nn.ReLU())
        for _ in range(8):
            layers.append(nn.Conv2d(16, 16, 3, 1, 1))
            layers.append(nn.BatchNorm2d(16))
            layers.append(nn.ReLU())
            
        # Stage 2 (32 channels)
        layers.append(nn.Conv2d(16, 32, 3, 2, 1))
        layers.append(nn.BatchNorm2d(32))
        layers.append(nn.ReLU())
        for _ in range(8):
            layers.append(nn.Conv2d(32, 32, 3, 1, 1))
            layers.append(nn.BatchNorm2d(32))
            layers.append(nn.ReLU())
            
        self.features = nn.Sequential(*layers)
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        out = self.features(x)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out
