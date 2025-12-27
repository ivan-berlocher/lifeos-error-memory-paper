"""
ICML Experiments - GridWorld RL with Error Memory

A simple GridWorld environment to test error memory in RL setting.

Baselines:
- Standard (no replay)
- Uniform Replay
- Prioritized Experience Replay (PER)
- Persistent Error Memory (Ours)
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
import json
from pathlib import Path
import random

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
from error_memory import ErrorMemory, ErrorMemoryConfig, create_error_event, ErrorType


# =============================================================================
# GridWorld Environment
# =============================================================================

class GridWorld:
    """
    Simple GridWorld with stochastic transitions.
    
    Agent starts at (0,0), goal is at (size-1, size-1).
    Some cells are "traps" that give negative reward.
    Transitions have noise (agent may move in wrong direction).
    """
    
    def __init__(
        self,
        size: int = 5,
        n_traps: int = 3,
        transition_noise: float = 0.1,
        seed: int = 42
    ):
        self.size = size
        self.transition_noise = transition_noise
        self.n_actions = 4  # up, down, left, right
        
        np.random.seed(seed)
        
        # Place traps randomly (not on start or goal)
        self.traps = set()
        while len(self.traps) < n_traps:
            pos = (np.random.randint(size), np.random.randint(size))
            if pos != (0, 0) and pos != (size-1, size-1):
                self.traps.add(pos)
        
        self.goal = (size-1, size-1)
        self.reset()
    
    def reset(self) -> Tuple[int, int]:
        self.agent_pos = (0, 0)
        return self.agent_pos
    
    def step(self, action: int) -> Tuple[Tuple[int, int], float, bool]:
        """
        Take action and return (new_state, reward, done).
        
        Actions: 0=up, 1=down, 2=left, 3=right
        """
        # Add transition noise
        if np.random.random() < self.transition_noise:
            action = np.random.randint(self.n_actions)
        
        x, y = self.agent_pos
        
        if action == 0:  # up
            y = max(0, y - 1)
        elif action == 1:  # down
            y = min(self.size - 1, y + 1)
        elif action == 2:  # left
            x = max(0, x - 1)
        elif action == 3:  # right
            x = min(self.size - 1, x + 1)
        
        self.agent_pos = (x, y)
        
        # Compute reward
        if self.agent_pos == self.goal:
            return self.agent_pos, 10.0, True
        elif self.agent_pos in self.traps:
            return self.agent_pos, -5.0, False
        else:
            return self.agent_pos, -0.1, False  # Small step penalty
    
    def state_to_index(self, state: Tuple[int, int]) -> int:
        return state[0] * self.size + state[1]
    
    def index_to_state(self, index: int) -> Tuple[int, int]:
        return (index // self.size, index % self.size)


# =============================================================================
# Q-Learning Agent
# =============================================================================

class QLearningAgent:
    """Tabular Q-learning agent."""
    
    def __init__(
        self,
        n_states: int,
        n_actions: int,
        learning_rate: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 0.1
    ):
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        
        # Q-table
        self.q_table = np.zeros((n_states, n_actions))
    
    def select_action(self, state: int) -> int:
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return np.argmax(self.q_table[state])
    
    def update(self, state: int, action: int, reward: float, next_state: int, done: bool):
        """Standard Q-learning update."""
        target = reward
        if not done:
            target += self.gamma * np.max(self.q_table[next_state])
        
        td_error = target - self.q_table[state, action]
        self.q_table[state, action] += self.lr * td_error
        
        return td_error
    
    def update_with_errors(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
        errors: List,
        error_weight: float = 0.1
    ):
        """Q-learning update with error memory term.
        
        The key insight: we use error memory to guide exploration away from 
        previously problematic state-action pairs, not to directly modify Q-values.
        
        For Q-learning, we apply a soft penalty to Q-values of error states
        to discourage revisiting them.
        """
        # Standard update for current transition
        td_error = self.update(state, action, reward, next_state, done)
        
        # Check if current state-action is in error memory
        for error in errors:
            if error.context == state and error.action == action:
                # We're about to repeat an error! Apply stronger learning
                penalty = -error.severity * 0.5  # Soft penalty
                self.q_table[state, action] += self.lr * penalty
                break
        
        return td_error


# =============================================================================
# Replay Buffers for RL
# =============================================================================

@dataclass
class Transition:
    state: int
    action: int
    reward: float
    next_state: int
    done: bool
    td_error: float = 0.0


class RLReplayBuffer:
    """Replay buffer for RL transitions."""
    
    def __init__(self, max_size: int = 1000):
        self.buffer: List[Transition] = []
        self.max_size = max_size
    
    def add(self, transition: Transition):
        self.buffer.append(transition)
        if len(self.buffer) > self.max_size:
            self.buffer.pop(0)
    
    def sample(self, k: int) -> List[Transition]:
        if len(self.buffer) < k:
            return []
        return random.sample(self.buffer, k)


class RLPrioritizedBuffer:
    """Prioritized replay buffer based on TD error."""
    
    def __init__(self, max_size: int = 1000, alpha: float = 0.6):
        self.buffer: List[Transition] = []
        self.max_size = max_size
        self.alpha = alpha
    
    def add(self, transition: Transition):
        self.buffer.append(transition)
        if len(self.buffer) > self.max_size:
            self.buffer.sort(key=lambda t: abs(t.td_error), reverse=True)
            self.buffer.pop()
    
    def sample(self, k: int) -> List[Transition]:
        if len(self.buffer) < k:
            return []
        
        priorities = np.array([abs(t.td_error) + 1e-6 for t in self.buffer]) ** self.alpha
        probs = priorities / priorities.sum()
        
        indices = np.random.choice(len(self.buffer), k, replace=False, p=probs)
        return [self.buffer[i] for i in indices]


# =============================================================================
# Experiment Runner
# =============================================================================

@dataclass
class RLExperimentConfig:
    # Environment
    grid_size: int = 5
    n_traps: int = 3
    transition_noise: float = 0.2
    
    # Agent
    learning_rate: float = 0.1
    gamma: float = 0.99
    epsilon: float = 0.1
    
    # Training
    n_episodes: int = 500
    max_steps: int = 100
    
    # Method
    method: str = "error_memory"  # standard, replay, per, error_memory
    memory_size: int = 500
    sample_size: int = 8
    error_weight: float = 0.1
    error_threshold: float = 1.0  # TD error threshold for recording
    
    seed: int = 42


def run_rl_experiment(config: RLExperimentConfig) -> Dict:
    """Run a single RL experiment."""
    np.random.seed(config.seed)
    random.seed(config.seed)
    
    # Environment
    env = GridWorld(
        size=config.grid_size,
        n_traps=config.n_traps,
        transition_noise=config.transition_noise,
        seed=config.seed
    )
    
    # Agent
    n_states = config.grid_size * config.grid_size
    agent = QLearningAgent(
        n_states=n_states,
        n_actions=env.n_actions,
        learning_rate=config.learning_rate,
        gamma=config.gamma,
        epsilon=config.epsilon
    )
    
    # Initialize method-specific components
    replay_buffer = None
    per_buffer = None
    error_memory = None
    
    if config.method == "replay":
        replay_buffer = RLReplayBuffer(config.memory_size)
    elif config.method == "per":
        per_buffer = RLPrioritizedBuffer(config.memory_size)
    elif config.method == "error_memory":
        error_memory = ErrorMemory(ErrorMemoryConfig(
            max_size=config.memory_size,
            decay_rate=0.995
        ))
    
    # Metrics
    episode_rewards = []
    episode_lengths = []
    trap_visits = []
    repeated_errors = defaultdict(int)
    
    for episode in range(config.n_episodes):
        state = env.reset()
        state_idx = env.state_to_index(state)
        
        total_reward = 0
        steps = 0
        traps_hit = 0
        
        for step in range(config.max_steps):
            action = agent.select_action(state_idx)
            next_state, reward, done = env.step(action)
            next_state_idx = env.state_to_index(next_state)
            
            # Track trap visits
            if next_state in env.traps:
                traps_hit += 1
                repeated_errors[(state_idx, action)] += 1
            
            # Update based on method
            if config.method == "standard":
                td_error = agent.update(state_idx, action, reward, next_state_idx, done)
            
            elif config.method == "replay":
                td_error = agent.update(state_idx, action, reward, next_state_idx, done)
                replay_buffer.add(Transition(state_idx, action, reward, next_state_idx, done, td_error))
                
                # Replay
                transitions = replay_buffer.sample(config.sample_size)
                for t in transitions:
                    agent.update(t.state, t.action, t.reward, t.next_state, t.done)
            
            elif config.method == "per":
                td_error = agent.update(state_idx, action, reward, next_state_idx, done)
                per_buffer.add(Transition(state_idx, action, reward, next_state_idx, done, td_error))
                
                # Replay
                transitions = per_buffer.sample(config.sample_size)
                for t in transitions:
                    agent.update(t.state, t.action, t.reward, t.next_state, t.done)
            
            elif config.method == "error_memory":
                td_error = agent.update(state_idx, action, reward, next_state_idx, done)
                
                # Record error if significant
                if abs(td_error) > config.error_threshold or reward < 0:
                    severity = min(1.0, abs(td_error) / (config.error_threshold + 1))
                    event = create_error_event(
                        context=state_idx,
                        action=action,
                        output=next_state_idx,
                        error_value=abs(td_error),
                        error_type=ErrorType.PLANNING
                    )
                    event.severity = severity
                    error_memory.record(event)
                
                # Sample and apply error-conditioned update
                errors = error_memory.sample(config.sample_size, "severity_weighted")
                if errors:
                    agent.update_with_errors(
                        state_idx, action, reward, next_state_idx, done,
                        errors, config.error_weight
                    )
            
            total_reward += reward
            steps += 1
            state = next_state
            state_idx = next_state_idx
            
            if done:
                break
        
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        trap_visits.append(traps_hit)
        
        if config.method == "error_memory" and episode % 50 == 0:
            error_memory.decay()
        
        if episode % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_traps = np.mean(trap_visits[-100:])
            print(f"Episode {episode} | Avg Reward: {avg_reward:.2f} | Avg Traps: {avg_traps:.2f}")
    
    # Compute repeated error rate
    total_trap_visits = sum(trap_visits)
    repeated_trap_visits = sum(1 for count in repeated_errors.values() if count > 1)
    repeated_error_rate = repeated_trap_visits / len(repeated_errors) if repeated_errors else 0
    
    results = {
        "config": {
            "method": config.method,
            "grid_size": config.grid_size,
            "transition_noise": config.transition_noise,
            "n_episodes": config.n_episodes,
        },
        "metrics": {
            "final_avg_reward": np.mean(episode_rewards[-50:]),
            "final_avg_length": np.mean(episode_lengths[-50:]),
            "total_trap_visits": total_trap_visits,
            "repeated_error_rate": repeated_error_rate,
            "reward_history": episode_rewards[::10],  # Subsample
        }
    }
    
    if error_memory:
        results["error_memory_stats"] = {
            "count": error_memory.stats().count,
            "avg_severity": error_memory.stats().avg_severity,
        }
    
    return results


def run_all_rl_experiments():
    """Run all RL experiments."""
    results = []
    methods = ["standard", "replay", "per", "error_memory"]
    noise_levels = [0.1, 0.2, 0.3]
    
    for noise in noise_levels:
        for method in methods:
            print(f"\n{'='*60}")
            print(f"Running: GridWorld | noise={noise} | method={method}")
            print(f"{'='*60}")
            
            config = RLExperimentConfig(
                method=method,
                transition_noise=noise,
                n_episodes=300,
                seed=42
            )
            
            result = run_rl_experiment(config)
            results.append(result)
            
            print(f"Final avg reward: {result['metrics']['final_avg_reward']:.2f}")
            print(f"Repeated error rate: {result['metrics']['repeated_error_rate']:.4f}")
    
    # Save results
    output_path = Path(__file__).parent / "results" / "rl_results.json"
    output_path.parent.mkdir(exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"{'Method':<15} {'Noise':<8} {'Avg Reward':<12} {'Repeated Err':<12}")
    print("-"*80)
    for r in results:
        print(f"{r['config']['method']:<15} "
              f"{r['config']['transition_noise']:<8.1f} "
              f"{r['metrics']['final_avg_reward']:<12.2f} "
              f"{r['metrics']['repeated_error_rate']:<12.4f}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run GridWorld RL experiments")
    parser.add_argument("--method", type=str, default="error_memory",
                        choices=["standard", "replay", "per", "error_memory"])
    parser.add_argument("--noise", type=float, default=0.2)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--all", action="store_true", help="Run all experiments")
    
    args = parser.parse_args()
    
    if args.all:
        run_all_rl_experiments()
    else:
        config = RLExperimentConfig(
            method=args.method,
            transition_noise=args.noise,
            n_episodes=args.episodes
        )
        result = run_rl_experiment(config)
        print(json.dumps(result, indent=2))
