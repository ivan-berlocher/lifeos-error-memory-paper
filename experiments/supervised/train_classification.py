"""
ICML Experiments - Supervised Classification with Error Memory

Experiments:
1. MNIST with label noise (10%, 20%)
2. CIFAR-10 with class imbalance

Baselines:
- Standard (no replay)
- Uniform Replay
- Prioritized Experience Replay (PER)
- Persistent Error Memory (Ours)

Metrics:
- Repeated error rate
- Sample efficiency (steps to 90%)
- Final accuracy
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
import time
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
from error_memory import ErrorMemory, ErrorMemoryConfig, ErrorEvent, ErrorType, create_error_event


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class ExperimentConfig:
    """Configuration for an experiment run."""
    # Dataset
    dataset: str = "mnist"  # mnist or cifar10
    noise_rate: float = 0.1  # Label noise rate
    
    # Training
    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 0.001
    
    # Error Memory
    method: str = "error_memory"  # standard, replay, per, error_memory
    memory_size: int = 1000
    error_weight: float = 0.1  # λ
    error_sample_size: int = 16  # k
    error_threshold_std: float = 1.5  # τ = mean + std * this
    
    # Logging
    log_interval: int = 100
    seed: int = 42


# =============================================================================
# Models
# =============================================================================

class SimpleCNN(nn.Module):
    """Simple CNN for MNIST."""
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
        """Get intermediate representation for similarity."""
        x = self.conv1(x)
        x = nn.functional.relu(x)
        x = self.conv2(x)
        x = nn.functional.relu(x)
        x = nn.functional.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        return x


class CIFAR10CNN(nn.Module):
    """CNN for CIFAR-10."""
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(nn.functional.relu(self.conv1(x)))
        x = self.pool(nn.functional.relu(self.conv2(x)))
        x = self.pool(nn.functional.relu(self.conv3(x)))
        x = torch.flatten(x, 1)
        x = nn.functional.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x
    
    def get_embedding(self, x):
        x = self.pool(nn.functional.relu(self.conv1(x)))
        x = self.pool(nn.functional.relu(self.conv2(x)))
        x = self.pool(nn.functional.relu(self.conv3(x)))
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        return x


# =============================================================================
# Data Loading with Noise
# =============================================================================

def add_label_noise(dataset, noise_rate: float, num_classes: int = 10):
    """Add symmetric label noise to dataset."""
    n_samples = len(dataset.targets)
    n_noisy = int(noise_rate * n_samples)
    noisy_indices = np.random.choice(n_samples, n_noisy, replace=False)
    
    targets = np.array(dataset.targets)
    for idx in noisy_indices:
        # Random label different from true label
        new_label = np.random.choice([l for l in range(num_classes) if l != targets[idx]])
        targets[idx] = new_label
    
    dataset.targets = targets.tolist()
    return dataset, set(noisy_indices)


def get_data_loaders(config: ExperimentConfig) -> Tuple[DataLoader, DataLoader, set]:
    """Get train and test data loaders."""
    if config.dataset == "mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
        test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    else:  # cifar10
        transform_train = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        train_dataset = datasets.CIFAR10('./data', train=True, download=True, transform=transform_train)
        test_dataset = datasets.CIFAR10('./data', train=False, transform=transform_test)
    
    # Add label noise
    train_dataset, noisy_indices = add_label_noise(train_dataset, config.noise_rate)
    
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)
    
    return train_loader, test_loader, noisy_indices


# =============================================================================
# Replay Buffers
# =============================================================================

class ReplayBuffer:
    """Standard uniform replay buffer."""
    def __init__(self, max_size: int = 1000):
        self.buffer: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self.max_size = max_size
    
    def add(self, x: torch.Tensor, y: torch.Tensor):
        self.buffer.append((x.cpu(), y.cpu()))
        if len(self.buffer) > self.max_size:
            self.buffer.pop(0)
    
    def sample(self, k: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if len(self.buffer) < k:
            return None
        indices = np.random.choice(len(self.buffer), k, replace=False)
        xs = torch.stack([self.buffer[i][0] for i in indices])
        ys = torch.stack([self.buffer[i][1] for i in indices])
        return xs, ys


class PrioritizedReplayBuffer:
    """Prioritized experience replay based on loss."""
    def __init__(self, max_size: int = 1000, alpha: float = 0.6):
        self.buffer: List[Tuple[torch.Tensor, torch.Tensor, float]] = []
        self.max_size = max_size
        self.alpha = alpha  # Prioritization exponent
    
    def add(self, x: torch.Tensor, y: torch.Tensor, priority: float):
        self.buffer.append((x.cpu(), y.cpu(), priority))
        if len(self.buffer) > self.max_size:
            # Remove lowest priority
            self.buffer.sort(key=lambda x: x[2], reverse=True)
            self.buffer.pop()
    
    def sample(self, k: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if len(self.buffer) < k:
            return None
        
        priorities = np.array([item[2] for item in self.buffer]) ** self.alpha
        probs = priorities / priorities.sum()
        
        indices = np.random.choice(len(self.buffer), k, replace=False, p=probs)
        xs = torch.stack([self.buffer[i][0] for i in indices])
        ys = torch.stack([self.buffer[i][1] for i in indices])
        return xs, ys


# =============================================================================
# Metrics
# =============================================================================

class MetricsTracker:
    """Track experiment metrics."""
    def __init__(self):
        self.losses: List[float] = []
        self.accuracies: List[float] = []
        self.repeated_errors: List[int] = []
        self.total_errors: List[int] = []
        self.error_contexts: Dict[int, int] = defaultdict(int)  # context_hash -> count
        self.steps_to_90: Optional[int] = None
        
    def update_loss(self, loss: float):
        self.losses.append(loss)
    
    def update_accuracy(self, acc: float, step: int):
        self.accuracies.append(acc)
        if self.steps_to_90 is None and acc >= 0.90:
            self.steps_to_90 = step
    
    def record_error(self, context_hash: int):
        """Record an error, tracking if it's repeated."""
        is_repeated = self.error_contexts[context_hash] > 0
        self.error_contexts[context_hash] += 1
        
        if is_repeated:
            if self.repeated_errors:
                self.repeated_errors[-1] += 1
            else:
                self.repeated_errors.append(1)
        
        if self.total_errors:
            self.total_errors[-1] += 1
        else:
            self.total_errors.append(1)
    
    def new_epoch(self):
        self.repeated_errors.append(0)
        self.total_errors.append(0)
    
    def get_repeated_error_rate(self) -> float:
        total = sum(self.total_errors)
        repeated = sum(self.repeated_errors)
        return repeated / total if total > 0 else 0.0
    
    def to_dict(self) -> dict:
        return {
            "final_accuracy": self.accuracies[-1] if self.accuracies else 0,
            "steps_to_90": self.steps_to_90,
            "repeated_error_rate": self.get_repeated_error_rate(),
            "loss_history": self.losses[::10],  # Subsample
            "accuracy_history": self.accuracies,
        }


# =============================================================================
# Training Functions
# =============================================================================

def compute_context_hash(x: torch.Tensor) -> int:
    """Compute a hash for context similarity tracking."""
    # Simple hash based on top-k activations
    flat = x.flatten()
    top_k = torch.topk(flat.abs(), min(10, len(flat))).indices
    return hash(tuple(top_k.tolist()))


def train_epoch_standard(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    metrics: MetricsTracker,
    step: int
) -> int:
    """Standard training without replay."""
    model.train()
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        # Track metrics
        metrics.update_loss(loss.item())
        
        # Track errors
        pred = output.argmax(dim=1)
        for i in range(len(pred)):
            if pred[i] != target[i]:
                ctx_hash = compute_context_hash(data[i])
                metrics.record_error(ctx_hash)
        
        step += 1
    
    return step


def train_epoch_replay(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    replay_buffer: ReplayBuffer,
    metrics: MetricsTracker,
    config: ExperimentConfig,
    step: int
) -> int:
    """Training with uniform replay."""
    model.train()
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        
        # Replay term
        replay_batch = replay_buffer.sample(config.error_sample_size)
        if replay_batch is not None:
            rx, ry = replay_batch
            rx, ry = rx.to(device), ry.to(device)
            replay_output = model(rx)
            replay_loss = criterion(replay_output, ry)
            loss = loss + config.error_weight * replay_loss
        
        loss.backward()
        optimizer.step()
        
        # Add to buffer
        for i in range(len(data)):
            replay_buffer.add(data[i], target[i])
        
        metrics.update_loss(loss.item())
        
        # Track errors
        pred = output.argmax(dim=1)
        for i in range(len(pred)):
            if pred[i] != target[i]:
                ctx_hash = compute_context_hash(data[i])
                metrics.record_error(ctx_hash)
        
        step += 1
    
    return step


def train_epoch_per(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    replay_buffer: PrioritizedReplayBuffer,
    metrics: MetricsTracker,
    config: ExperimentConfig,
    step: int
) -> int:
    """Training with prioritized experience replay."""
    model.train()
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        
        # Replay term
        replay_batch = replay_buffer.sample(config.error_sample_size)
        if replay_batch is not None:
            rx, ry = replay_batch
            rx, ry = rx.to(device), ry.to(device)
            replay_output = model(rx)
            replay_loss = criterion(replay_output, ry)
            loss = loss + config.error_weight * replay_loss
        
        loss.backward()
        optimizer.step()
        
        # Add to buffer with priority = loss
        with torch.no_grad():
            for i in range(len(data)):
                sample_loss = criterion(output[i:i+1], target[i:i+1]).item()
                replay_buffer.add(data[i], target[i], sample_loss)
        
        metrics.update_loss(loss.item())
        
        # Track errors
        pred = output.argmax(dim=1)
        for i in range(len(pred)):
            if pred[i] != target[i]:
                ctx_hash = compute_context_hash(data[i])
                metrics.record_error(ctx_hash)
        
        step += 1
    
    return step


def train_epoch_error_memory(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    error_memory: ErrorMemory,
    metrics: MetricsTracker,
    config: ExperimentConfig,
    loss_history: List[float],
    step: int
) -> int:
    """Training with Persistent Error Memory (OURS)."""
    model.train()
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        
        # Compute error threshold
        if len(loss_history) > 100:
            threshold = np.mean(loss_history[-100:]) + config.error_threshold_std * np.std(loss_history[-100:])
        else:
            threshold = float('inf')  # Record all initially
        
        # Record errors to memory
        with torch.no_grad():
            pred = output.argmax(dim=1)
            embedding = model.get_embedding(data)
            
            for i in range(len(data)):
                sample_loss = criterion(output[i:i+1], target[i:i+1]).item()
                
                if sample_loss > threshold or pred[i] != target[i]:
                    # Create error event
                    severity = min(1.0, sample_loss / (threshold + 1e-6))
                    event = create_error_event(
                        context=data[i].cpu().numpy(),
                        action=pred[i].item(),
                        output=output[i].cpu().numpy(),
                        error_value=sample_loss,
                        error_type=ErrorType.CLASSIFICATION,
                        target=target[i].item(),
                        embedding=embedding[i].cpu().numpy()
                    )
                    event.severity = severity
                    error_memory.record(event)
        
        # Sample errors and add to loss
        errors = error_memory.sample(
            k=config.error_sample_size,
            strategy="severity_weighted"
        )
        
        if errors:
            error_contexts = torch.stack([
                torch.tensor(e.context, dtype=torch.float32) for e in errors
            ]).to(device)
            error_targets = torch.tensor([e.target for e in errors], dtype=torch.long).to(device)
            
            error_output = model(error_contexts)
            error_loss = criterion(error_output, error_targets)
            loss = loss + config.error_weight * error_loss
        
        loss.backward()
        optimizer.step()
        
        loss_history.append(loss.item())
        metrics.update_loss(loss.item())
        
        # Track errors
        pred = output.argmax(dim=1)
        for i in range(len(pred)):
            if pred[i] != target[i]:
                ctx_hash = compute_context_hash(data[i])
                metrics.record_error(ctx_hash)
        
        step += 1
    
    # Decay error memory
    error_memory.decay()
    
    return step


def evaluate(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device
) -> float:
    """Evaluate model accuracy."""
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
    
    return correct / total


# =============================================================================
# Main Experiment Runner
# =============================================================================

def run_experiment(config: ExperimentConfig) -> Dict:
    """Run a single experiment."""
    # Set seeds
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Data
    train_loader, test_loader, noisy_indices = get_data_loaders(config)
    print(f"Dataset: {config.dataset}, Noise rate: {config.noise_rate}")
    print(f"Train size: {len(train_loader.dataset)}, Test size: {len(test_loader.dataset)}")
    
    # Model
    if config.dataset == "mnist":
        model = SimpleCNN().to(device)
    else:
        model = CIFAR10CNN().to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    # Initialize method-specific components
    replay_buffer = None
    per_buffer = None
    error_memory = None
    loss_history = []
    
    if config.method == "replay":
        replay_buffer = ReplayBuffer(config.memory_size)
    elif config.method == "per":
        per_buffer = PrioritizedReplayBuffer(config.memory_size)
    elif config.method == "error_memory":
        error_memory = ErrorMemory(ErrorMemoryConfig(
            max_size=config.memory_size,
            decay_rate=0.99
        ))
    
    # Metrics
    metrics = MetricsTracker()
    
    # Training loop
    step = 0
    start_time = time.time()
    
    for epoch in range(config.epochs):
        metrics.new_epoch()
        
        if config.method == "standard":
            step = train_epoch_standard(
                model, train_loader, optimizer, criterion, device, metrics, step
            )
        elif config.method == "replay":
            step = train_epoch_replay(
                model, train_loader, optimizer, criterion, device,
                replay_buffer, metrics, config, step
            )
        elif config.method == "per":
            step = train_epoch_per(
                model, train_loader, optimizer, criterion, device,
                per_buffer, metrics, config, step
            )
        elif config.method == "error_memory":
            step = train_epoch_error_memory(
                model, train_loader, optimizer, criterion, device,
                error_memory, metrics, config, loss_history, step
            )
        
        # Evaluate
        accuracy = evaluate(model, test_loader, device)
        metrics.update_accuracy(accuracy, step)
        
        print(f"Epoch {epoch+1}/{config.epochs} | "
              f"Accuracy: {accuracy:.4f} | "
              f"Repeated errors: {metrics.repeated_errors[-1]}/{metrics.total_errors[-1]}")
    
    elapsed = time.time() - start_time
    
    # Compile results
    results = {
        "config": {
            "dataset": config.dataset,
            "noise_rate": config.noise_rate,
            "method": config.method,
            "memory_size": config.memory_size,
            "error_weight": config.error_weight,
            "epochs": config.epochs,
        },
        "metrics": metrics.to_dict(),
        "elapsed_time": elapsed,
    }
    
    if error_memory:
        results["error_memory_stats"] = {
            "count": error_memory.stats().count,
            "avg_severity": error_memory.stats().avg_severity,
        }
    
    return results


def run_all_experiments():
    """Run all baseline comparisons."""
    results = []
    
    methods = ["standard", "replay", "per", "error_memory"]
    datasets = ["mnist"]  # Start with MNIST
    noise_rates = [0.1, 0.2]
    
    for dataset in datasets:
        for noise_rate in noise_rates:
            for method in methods:
                print(f"\n{'='*60}")
                print(f"Running: {dataset} | noise={noise_rate} | method={method}")
                print(f"{'='*60}")
                
                config = ExperimentConfig(
                    dataset=dataset,
                    noise_rate=noise_rate,
                    method=method,
                    epochs=10,  # Quick test
                    seed=42
                )
                
                result = run_experiment(config)
                results.append(result)
                
                print(f"Final accuracy: {result['metrics']['final_accuracy']:.4f}")
                print(f"Repeated error rate: {result['metrics']['repeated_error_rate']:.4f}")
    
    # Save results
    output_path = Path(__file__).parent / "results" / "classification_results.json"
    output_path.parent.mkdir(exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")
    
    # Print summary table
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"{'Method':<15} {'Dataset':<10} {'Noise':<8} {'Accuracy':<10} {'Repeated Err':<12}")
    print("-"*80)
    for r in results:
        print(f"{r['config']['method']:<15} "
              f"{r['config']['dataset']:<10} "
              f"{r['config']['noise_rate']:<8.1%} "
              f"{r['metrics']['final_accuracy']:<10.4f} "
              f"{r['metrics']['repeated_error_rate']:<12.4f}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run ICML experiments")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "cifar10"])
    parser.add_argument("--method", type=str, default="error_memory",
                        choices=["standard", "replay", "per", "error_memory"])
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--all", action="store_true", help="Run all experiments")
    
    args = parser.parse_args()
    
    if args.all:
        run_all_experiments()
    else:
        config = ExperimentConfig(
            dataset=args.dataset,
            noise_rate=args.noise,
            method=args.method,
            epochs=args.epochs
        )
        result = run_experiment(config)
        print(json.dumps(result, indent=2))
