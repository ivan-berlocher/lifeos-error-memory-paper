"""
Experiment: Classification with Progressive Label Noise
========================================================

Addresses Reviewer Concern: "Does this still help when things get messy?"

This experiment tests PEM under non-stationary conditions:
- Label noise increases progressively during training (5% → 30%)
- Simulates distribution shift / concept drift
- Tests robustness when error patterns change over time

Expected Result: PEM should maintain advantage by adapting error memory
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
from error_memory import ErrorMemory

# Simple MLP for MNIST
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10)
        )
    
    def forward(self, x):
        return self.layers(x)


def add_progressive_label_noise(labels, epoch, max_epochs, min_noise=0.05, max_noise=0.30):
    """
    Add label noise that increases over training.
    Simulates non-stationary / distribution shift.
    
    noise_rate = min_noise + (max_noise - min_noise) * (epoch / max_epochs)
    """
    progress = min(epoch / max_epochs, 1.0)
    noise_rate = min_noise + (max_noise - min_noise) * progress
    
    noisy_labels = labels.clone()
    n_noisy = int(noise_rate * len(labels))
    noisy_indices = torch.randperm(len(labels))[:n_noisy]
    
    for idx in noisy_indices:
        # Random wrong label
        wrong_labels = [l for l in range(10) if l != labels[idx].item()]
        noisy_labels[idx] = torch.tensor(np.random.choice(wrong_labels))
    
    return noisy_labels, noise_rate


def train_epoch_standard(model, train_loader, optimizer, criterion, epoch, max_epochs, device):
    """Standard training (baseline)"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    repeated_errors = 0
    error_contexts = set()
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        # Add progressive noise
        noisy_target, noise_rate = add_progressive_label_noise(target, epoch, max_epochs)
        noisy_target = noisy_target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, noisy_target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()  # Evaluate on TRUE labels
        total += target.size(0)
        
        # Track repeated errors
        for i in range(len(data)):
            if pred[i] != target[i]:
                ctx_hash = hash(data[i].cpu().numpy().tobytes()[:100])
                if ctx_hash in error_contexts:
                    repeated_errors += 1
                error_contexts.add(ctx_hash)
    
    return {
        'loss': total_loss / len(train_loader),
        'accuracy': 100. * correct / total,
        'repeated_errors': repeated_errors,
        'noise_rate': noise_rate
    }


def train_epoch_pem(model, train_loader, optimizer, criterion, epoch, max_epochs, 
                    error_memory, lambda_error, device):
    """Training with Persistent Error Memory"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    repeated_errors = 0
    error_contexts = set()
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        # Add progressive noise
        noisy_target, noise_rate = add_progressive_label_noise(target, epoch, max_epochs)
        noisy_target = noisy_target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, noisy_target)
        
        # Error memory term
        error_loss = torch.tensor(0.0, device=device)
        sampled_errors = error_memory.sample(k=8)
        
        if sampled_errors:
            for error in sampled_errors:
                error_context = torch.tensor(error['context'], dtype=torch.float32).unsqueeze(0).to(device)
                error_output = model(error_context)
                error_target = torch.tensor([error['action']], device=device)
                error_loss += criterion(error_output, error_target)
            error_loss = error_loss / len(sampled_errors)
        
        total_batch_loss = loss + lambda_error * error_loss
        total_batch_loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)
        
        # Record errors and track repeats
        for i in range(len(data)):
            if pred[i] != target[i]:
                ctx_hash = hash(data[i].cpu().numpy().tobytes()[:100])
                if ctx_hash in error_contexts:
                    repeated_errors += 1
                error_contexts.add(ctx_hash)
                
                # Record to PEM
                error_memory.record(
                    context=data[i].cpu().numpy(),
                    action=target[i].item(),
                    output=pred[i].item(),
                    error_value=criterion(output[i:i+1], target[i:i+1]).item()
                )
        
        # Decay periodically
        if batch_idx % 100 == 0:
            error_memory.decay(gamma=0.995)
    
    return {
        'loss': total_loss / len(train_loader),
        'accuracy': 100. * correct / total,
        'repeated_errors': repeated_errors,
        'noise_rate': noise_rate,
        'memory_size': len(error_memory.memory)
    }


def evaluate(model, test_loader, criterion, device):
    """Evaluate on clean test set"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += criterion(output, target).item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    
    return {
        'loss': total_loss / len(test_loader),
        'accuracy': 100. * correct / total
    }


def run_experiment(method, epochs=30, seed=42):
    """Run experiment with progressive noise"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"Running: {method} (Progressive Noise 5%→30%)")
    print(f"{'='*60}")
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
    
    # Model
    model = SimpleMLP().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    # Error memory for PEM
    error_memory = ErrorMemory(max_size=2000, similarity_threshold=0.85) if method == 'pem' else None
    
    results = {
        'method': method,
        'train_history': [],
        'test_history': [],
        'noise_progression': []
    }
    
    for epoch in range(epochs):
        if method == 'standard':
            train_metrics = train_epoch_standard(
                model, train_loader, optimizer, criterion, epoch, epochs, device
            )
        else:  # pem
            train_metrics = train_epoch_pem(
                model, train_loader, optimizer, criterion, epoch, epochs,
                error_memory, lambda_error=0.1, device=device
            )
        
        test_metrics = evaluate(model, test_loader, criterion, device)
        
        results['train_history'].append(train_metrics)
        results['test_history'].append(test_metrics)
        results['noise_progression'].append(train_metrics['noise_rate'])
        
        print(f"Epoch {epoch+1:2d} | Noise: {train_metrics['noise_rate']:.1%} | "
              f"Train Acc: {train_metrics['accuracy']:.1f}% | "
              f"Test Acc: {test_metrics['accuracy']:.1f}% | "
              f"Repeated Errors: {train_metrics['repeated_errors']}")
    
    return results


def main():
    print("="*70)
    print("EXPERIMENT: Classification with Progressive Label Noise")
    print("        Testing PEM robustness under distribution shift")
    print("="*70)
    
    os.makedirs('experiments/supervised/results', exist_ok=True)
    
    all_results = {}
    
    for method in ['standard', 'pem']:
        results = run_experiment(method, epochs=30)
        all_results[method] = results
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY: Progressive Noise Experiment (5% → 30%)")
    print("="*70)
    
    for method, results in all_results.items():
        final_test_acc = results['test_history'][-1]['accuracy']
        total_repeated = sum(r['repeated_errors'] for r in results['train_history'])
        
        # Accuracy drop from low noise to high noise
        early_acc = np.mean([r['accuracy'] for r in results['test_history'][:5]])
        late_acc = np.mean([r['accuracy'] for r in results['test_history'][-5:]])
        robustness = late_acc / early_acc  # 1.0 = perfectly robust
        
        print(f"\n{method.upper()}:")
        print(f"  Final Test Accuracy:    {final_test_acc:.2f}%")
        print(f"  Total Repeated Errors:  {total_repeated}")
        print(f"  Robustness Ratio:       {robustness:.3f} (late/early accuracy)")
    
    # Save results
    output_path = 'experiments/supervised/results/progressive_noise_results.json'
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x)
    
    print(f"\n✅ Results saved to {output_path}")


if __name__ == '__main__':
    main()
