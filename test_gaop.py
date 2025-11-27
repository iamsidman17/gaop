import unittest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from gaop.diagnostics import get_jacobian_spectrum, compute_hessian_metrics, plot_landscape
from gaop.training import GNSMonitor, AdaptiveTrainer
from gaop.optimizers import RBO, SWA

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 2)
        
    def forward(self, x):
        return self.fc(x)

class TestGAOP(unittest.TestCase):
    def setUp(self):
        self.model = SimpleModel()
        self.inputs = torch.randn(20, 10)
        self.targets = torch.randint(0, 2, (20,))
        self.dataset = TensorDataset(self.inputs, self.targets)
        self.loader = DataLoader(self.dataset, batch_size=5)
        self.criterion = nn.CrossEntropyLoss()
        
    def test_jacobian(self):
        spectrum = get_jacobian_spectrum(self.model, self.loader, max_samples=10)
        self.assertTrue(len(spectrum) > 0)
        
    def test_hessian(self):
        eig = compute_hessian_metrics(self.model, self.criterion, self.loader)
        self.assertIsInstance(eig, float)
        
    def test_gns(self):
        monitor = GNSMonitor()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        
        self.model.train()
        optimizer.zero_grad()
        output = self.model(self.inputs[:5])
        loss = self.criterion(output, self.targets[:5])
        loss.backward()
        
        monitor.update(self.model)
        gns = monitor.compute_gns()
        self.assertIsInstance(gns, float)
        
    def test_rbo(self):
        optimizer = RBO(self.model.parameters(), lr=0.01)
        optimizer.zero_grad()
        output = self.model(self.inputs[:5])
        loss = self.criterion(output, self.targets[:5])
        loss.backward()
        optimizer.step()
        
    def test_swa(self):
        swa = SWA(self.model)
        swa.update(self.model)
        swa_model = swa.get_model()
        self.assertIsInstance(swa_model, SimpleModel)
        
    def test_landscape_plot(self):
        # Just check it runs without error
        plot_landscape(self.model, self.criterion, self.loader, output_path="test_landscape.png", points=5)
        import os
        self.assertTrue(os.path.exists("test_landscape.png"))
        os.remove("test_landscape.png")

if __name__ == '__main__':
    unittest.main()
