#!/bin/bash
# Run all ICML experiments

echo "=========================================="
echo "ICML Error Memory Experiments"
echo "=========================================="

# Create results directory
mkdir -p experiments/supervised/results
mkdir -p experiments/rl/results

# Install dependencies
echo "Installing dependencies..."
pip install -r experiments/requirements.txt

# Run supervised experiments
echo ""
echo "=========================================="
echo "Running Supervised Learning Experiments"
echo "=========================================="
python experiments/supervised/train_classification.py --all

# Run RL experiments
echo ""
echo "=========================================="
echo "Running RL Experiments"
echo "=========================================="
python experiments/rl/train_gridworld.py --all

echo ""
echo "=========================================="
echo "All experiments complete!"
echo "Results saved to experiments/*/results/"
echo "=========================================="
