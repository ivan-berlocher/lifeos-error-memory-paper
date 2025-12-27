"""
ICML Experiments - Progressive Label Noise (Non-Stationary Setting)

This experiment addresses reviewer concern: "Does PEM help when things get messy?"

Setup:
- MNIST with label noise increasing from 5% to 30% over training
- Simulates distribution shift / concept drift
- Tests temporal decay mechanism

Key metric: Robustness Ratio = late_accuracy / early_accuracy
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Tuple
from collections import defaultdict
import json
from pathlib import Path
import copy

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
from error_memory import ErrorMemory, ErrorMemoryConfig, ErrorEvent, ErrorType, create_error_event


@dataclass
class ProgressiveConfig:
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 0.001
    
    # Noise schedule: linear from start_noise to end_noise
    start_noise: float = 0.05
    end_noise: float = 0.30
    
    # Error Memory
    memory_size: int = 1000
    error_weight: float = 0.1
    error_sample_size: int = 16
    decay_rate: float = 0.995  # Crucial for non-stationary!
    
    seed: int = 42


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = nn.functional.relu(x)
        x = self.conv2(x)
        x = nn.functional.relu(x)
        x = nn.functional.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = nn.functional.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return x
    
    def get_embedding(self, x):
        x = self.conv1(x)
        x = nn.functional.relu(x)
        x = self.conv2(x)
        x = nn.functional.relu(x)
        x = nn.functional.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        return x


class ProgressiveNoiseDataset:
    """Dataset with time-varying label noise."""
    
    def __init__(self, base_dataset, config: ProgressiveConfig):
        self.base_dataset = base_dataset
        self.config = config
        self.original_targets = np.array(base_dataset.targets).copy()
        self.current_noise_rate = config.start_noise
        self.noisy_indices = set()
        
    def set_noise_rate(self, noise_rate: float):
        """Update noise rate and regenerate noisy labels."""
        self.current_noise_rate = noise_rate
        n_samples = len(self.original_targets)
        n_noisy = int(noise_rate * n_samples)
        
        # Reset to original
        targets = self.original_targets.copy()
        
        # Add noise
        np.random.seed(42)  # Reproducible noise pattern
        noisy_indices = np.random.choice(n_samples, n_noisy, replace=False)
        self.noisy_indices = set(noisy_indices)
        
        for idx in noisy_indices:
            original_label = targets[idx]
            new_label = np.random.choice([l for l in range(10) if l != original_label])
            targets[idx] = new_label
        
        self.base_dataset.targets = targets.tolist()
    
    def get_noise_schedule(self, epoch: int, total_epochs: int) -> float:
        """Linear noise schedule."""
        progress = epoch / total_epochs
        return self.config.start_noise + progress * (self.config.end_noise - self.config.start_noise)


class MetricsTracker:
    def __init__(self):
        self.accuracies: List[float] = []
        self.noise_rates: List[float] = []
        self.repeated_errors: List[int] = []
        self.total_errors: List[int] = []
        self.error_history: Dict[int, List[int]] = defaultdict(list)  # idx -> epochs where error occurred
        
    def new_epoch(self, epoch: int, noise_rate: float):
        self.noise_rates.append(noise_rate)
        self.repeated_errors.append(0)
        self.total_errors.append(0)
        self._current_epoch = epoch
        
    def record_error(self, sample_idx: int):
        """Record error, tracking if it's on a previously-failed sample."""
        prev_errors = self.error_history[sample_idx]
        is_repeated = len(prev_errors) > 0
        
        self.error_history[sample_idx].append(self._current_epoch)
        self.total_errors[-1] += 1
        
        if is_repeated:
            self.repeated_errors[-1] += 1
    
    def get_rer(self) -> float:
        total = sum(self.total_errors)
        repeated = sum(self.repeated_errors)
        return repeated / total if total > 0 else 0.0
    
    def get_robustness_ratio(self) -> float:
        if len(self.accuracies) < 10:
            return 1.0
        early = np.mean(self.accuracies[:5])
        late = np.mean(self.accuracies[-5:])
        return late / early if early > 0 else 0.0


def compute_sample_hash(x: torch.Tensor) -> int:
    """Hash for tracking individual samples."""
    return hash(x.flatten()[:20].numpy().tobytes())


def train_progressive(method: str, config: ProgressiveConfig, device: torch.device):
    """Train with progressive noise."""
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    progressive_dataset = ProgressiveNoiseDataset(train_dataset, config)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)
    
    # Model
    model = SimpleCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    # Method-specific setup
    error_memory = None
    per_buffer = None
    loss_history = []
    
    if method == "pem":
        error_memory = ErrorMemory(ErrorMemoryConfig(
            max_size=config.memory_size,
            decay_rate=config.decay_rate
        ))
    elif method == "per":
        per_buffer = []  # Simple list with priorities
    
    metrics = MetricsTracker()
    
    for epoch in range(config.epochs):
        # Update noise rate
        noise_rate = progressive_dataset.get_noise_schedule(epoch, config.epochs)
        progressive_dataset.set_noise_rate(noise_rate)
        
        train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
        metrics.new_epoch(epoch, noise_rate)
        
        model.train()
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            
            # Method-specific augmentation
            if method == "pem" and error_memory and len(error_memory) > config.error_sample_size:
                errors = error_memory.sample(k=config.error_sample_size, strategy="severity_weighted")
                if errors:
                    error_contexts = torch.stack([
                        torch.tensor(e.context, dtype=torch.float32) for e in errors
                    ]).to(device)
                    error_targets = torch.tensor([e.target for e in errors], dtype=torch.long).to(device)
                    error_output = model(error_contexts)
                    error_loss = criterion(error_output, error_targets)
                    loss = loss + config.error_weight * error_loss
                    
            elif method == "per" and per_buffer and len(per_buffer) > config.error_sample_size:
                # Sample by priority
                priorities = np.array([p for _, _, p in per_buffer])
                probs = priorities / priorities.sum()
                indices = np.random.choice(len(per_buffer), config.error_sample_size, replace=False, p=probs)
                rx = torch.stack([per_buffer[i][0] for i in indices]).to(device)
                ry = torch.tensor([per_buffer[i][1] for i in indices]).to(device)
                replay_loss = criterion(model(rx), ry)
                loss = loss + config.error_weight * replay_loss
            
            loss.backward()
            optimizer.step()
            loss_history.append(loss.item())
            
            # Record errors
            with torch.no_grad():
                pred = output.argmax(dim=1)
                
                for i in range(len(data)):
                    sample_loss = criterion(output[i:i+1], target[i:i+1]).item()
                    
                    if pred[i] != target[i]:
                        # Track for metrics
                        batch_start_idx = batch_idx * config.batch_size
                        metrics.record_error(batch_start_idx + i)
                        
                        # Store in memory/buffer
                        if method == "pem" and error_memory:
                            severity = min(1.0, sample_loss / 2.0)
                            event = create_error_event(
                                context=data[i].cpu().numpy(),
                                action=pred[i].item(),
                                output=output[i].cpu().numpy(),
                                error_value=sample_loss,
                                error_type=ErrorType.CLASSIFICATION,
                                target=target[i].item()
                            )
                            event.severity = severity
                            error_memory.record(event)
                            
                        elif method == "per":
                            per_buffer.append((data[i].cpu(), target[i].item(), sample_loss))
                            if len(per_buffer) > config.memory_size:
                                # Remove lowest priority
                                per_buffer.sort(key=lambda x: x[2], reverse=True)
                                per_buffer.pop()
        
        # Decay for PEM (crucial for non-stationary!)
        if method == "pem" and error_memory:
            error_memory.decay()
        
        # Evaluate
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()
                total += len(target)
        
        accuracy = correct / total
        metrics.accuracies.append(accuracy)
        
        print(f"Epoch {epoch+1:2d}/{config.epochs} | Noise: {noise_rate:.1%} | "
              f"Acc: {accuracy:.4f} | RER: {metrics.get_rer():.4f}")
    
    return {
        "method": method,
        "accuracies": metrics.accuracies,
        "noise_rates": metrics.noise_rates,
        "repeated_error_rate": metrics.get_rer(),
        "robustness_ratio": metrics.get_robustness_ratio(),
        "total_repeated_errors": sum(metrics.repeated_errors),
        "total_errors": sum(metrics.total_errors),
        "final_accuracy": metrics.accuracies[-1],
        "early_accuracy": np.mean(metrics.accuracies[:5]),
        "late_accuracy": np.mean(metrics.accuracies[-5:]),
    }


def run_progressive_comparison():
    """Compare methods under progressive noise."""
    torch.manual_seed(42)
    np.random.seed(42)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    config = ProgressiveConfig(epochs=30)
    
    results = {}
    
    for method in ["standard", "per", "pem"]:
        print(f"\n{'='*60}")
        print(f"Running: {method.upper()}")
        print(f"{'='*60}")
        
        result = train_progressive(method, config, device)
        results[method] = result
        
        print(f"\nFinal Results for {method}:")
        print(f"  Final Accuracy: {result['final_accuracy']:.4f}")
        print(f"  Robustness Ratio: {result['robustness_ratio']:.4f}")
        print(f"  Repeated Error Rate: {result['repeated_error_rate']:.4f}")
        print(f"  Total Repeated Errors: {result['total_repeated_errors']}")
    
    # Save
    output_path = Path(__file__).parent / "results" / "progressive_noise_results.json"
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    # Summary
    print("\n" + "="*80)
    print("PROGRESSIVE NOISE SUMMARY (5% -> 30% noise)")
    print("="*80)
    print(f"{'Method':<12} {'Final Acc':<12} {'Robustness':<12} {'RER':<12} {'Repeated Err':<15}")
    print("-"*80)
    for method, r in results.items():
        print(f"{method:<12} {r['final_accuracy']:<12.4f} {r['robustness_ratio']:<12.4f} "
              f"{r['repeated_error_rate']:<12.4f} {r['total_repeated_errors']:<15}")
    
    # Key comparison
    print("\n" + "="*80)
    print("KEY FINDINGS")
    print("="*80)
    if results["pem"]["robustness_ratio"] > results["standard"]["robustness_ratio"]:
        improvement = (results["pem"]["robustness_ratio"] - results["standard"]["robustness_ratio"]) / results["standard"]["robustness_ratio"] * 100
        print(f"✓ PEM improves robustness by {improvement:.1f}% over standard")
    if results["pem"]["robustness_ratio"] > results["per"]["robustness_ratio"]:
        improvement = (results["pem"]["robustness_ratio"] - results["per"]["robustness_ratio"]) / results["per"]["robustness_ratio"] * 100
        print(f"✓ PEM improves robustness by {improvement:.1f}% over PER")
    if results["pem"]["total_repeated_errors"] < results["standard"]["total_repeated_errors"]:
        reduction = (1 - results["pem"]["total_repeated_errors"] / results["standard"]["total_repeated_errors"]) * 100
        print(f"✓ PEM reduces repeated errors by {reduction:.1f}% vs standard")


if __name__ == "__main__":
    run_progressive_comparison()
