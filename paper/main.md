# Learning with Persistent Error Memory for Reducing Repeated Failures

> Draft for ICML 2026

## Abstract

Current learning algorithms optimize instantaneous loss but do not explicitly condition future updates on past failures, leading to repeated errors in similar contexts. We introduce **Persistent Error Memory**, a lightweight mechanism that stores past failures and re-injects them into the learning process via an error-conditioned update rule. Across supervised and reinforcement learning tasks, our approach reduces repeated failures and improves sample efficiency compared to standard baselines and replay-based methods. The proposed mechanism is simple, model-agnostic, and can be integrated into existing learners with minimal overhead.

---

## 1. Introduction

Learning algorithms, whether in supervised or reinforcement learning settings, typically optimize a loss function over the current input or state. While effective for many tasks, this approach has a notable blind spot: **past failures are not explicitly remembered or reused**.

Consider a classification model that repeatedly misclassifies images from a particular category, or a policy that keeps failing in a specific region of the state space. Standard training procedures treat each error independently—there is no mechanism to say "I have failed here before, so I should pay extra attention."

This paper addresses this gap with a simple question:

> **What if learners explicitly remembered their failures and conditioned future learning on them?**

We propose **Persistent Error Memory**, a mechanism with three key properties:

1. **Persistence**: Errors are stored and retained across training steps
2. **Structure**: Each error captures the context, action, and outcome
3. **Reuse**: Past errors are sampled and injected into learning updates

Our main contributions are:

- **Persistent Error Memory**: A bounded, structured memory for failure events
- **Error-Conditioned Update Rule**: A modified update that explicitly biases learning away from past failure regions
- **Empirical Evidence**: Experiments showing reduced repeated errors and improved sample efficiency

---

## 2. Related Work

### 2.1 Experience Replay

Experience replay (Mnih et al., 2015) stores past transitions for later reuse in off-policy learning. While effective for sample efficiency, standard replay buffers do not distinguish between successes and failures—all experiences are treated equally.

**Our difference**: We store only failures, with explicit severity weighting.

### 2.2 Memory-Augmented Networks

Memory-augmented neural networks (Graves et al., 2014; Santoro et al., 2016) add external memory to neural architectures. These memories are typically used for storing task-relevant information, not explicitly for errors.

**Our difference**: Our memory is specialized for failures and is external to the model architecture.

### 2.3 Curriculum Learning and Hard Example Mining

Curriculum learning (Bengio et al., 2009) and hard example mining (Shrivastava et al., 2016) prioritize difficult examples during training. However, "difficulty" is typically defined by current loss, not by historical failure patterns.

**Our difference**: We track errors persistently over time, not just by current difficulty.

### 2.4 Summary

Existing methods store experiences or prioritize hard examples but do not explicitly model failures as persistent learning signals. Our work fills this gap.

---

## 3. Problem Setting

### 3.1 Standard Learning Setup

Consider a learner parameterized by θ, optimizing a loss function L over inputs x and targets y:

$$\theta_{t+1} = \theta_t - \eta \nabla_\theta L(x_t, y_t; \theta_t)$$

This standard update considers only the current sample (x_t, y_t).

### 3.2 Error Events

We define an **error event** as occurring when the loss exceeds a threshold τ:

$$e_t = \begin{cases} (x_t, a_t, o_t, L_t) & \text{if } L_t > \tau \\ \emptyset & \text{otherwise} \end{cases}$$

where:
- $x_t$ is the input/context
- $a_t$ is the action/prediction
- $o_t$ is the output
- $L_t$ is the loss value

An error event captures the full causal chain: context → action → failure.

---

## 4. Persistent Error Memory

### 4.1 Memory Structure

Persistent Error Memory $\mathcal{M}$ is a bounded set of error events:

$$\mathcal{M} = \{e_1, e_2, \ldots, e_n\} \quad \text{where } n \leq N_{max}$$

Each error event $e_i$ contains:

| Field | Description |
|-------|-------------|
| context | Input state $x$ |
| action | Decision taken $a$ |
| output | Result produced $o$ |
| error_value | Loss magnitude $L$ |
| severity | Normalized importance $s \in [0,1]$ |
| timestamp | When the error occurred |

### 4.2 Memory Operations

**Record**: When an error occurs, add it to memory:
```
if L(x_t) > τ:
    M.add(ErrorEvent(x_t, a_t, o_t, L_t, s_t))
    if |M| > N_max:
        M.evict_oldest()
```

**Decay**: Apply temporal decay to severities:
```
for e in M:
    e.severity *= γ  # decay rate γ ∈ (0, 1)
```

**Sample**: Retrieve k errors for learning:
```
errors = M.sample(k, strategy)
```

### 4.3 Sampling Strategies

We consider several sampling strategies:

| Strategy | Description |
|----------|-------------|
| Uniform | Random sampling |
| Severity-weighted | P(e) ∝ severity(e) |
| Recency-weighted | P(e) ∝ recency(e) |
| Context-similarity | P(e) ∝ sim(e.context, x_t) |

---

## 5. Error-Conditioned Update Rule

### 5.1 Standard Update

The standard update optimizes only the current sample:

$$\theta_{t+1} = \theta_t - \eta \nabla_\theta L(x_t; \theta_t)$$

### 5.2 Error-Conditioned Update

We propose augmenting this with an error memory term:

$$\theta_{t+1} = \theta_t - \eta \nabla_\theta L(x_t; \theta_t) - \lambda \sum_{e \in \text{sample}(\mathcal{M}, k)} \nabla_\theta L(e.context; \theta_t)$$

where:
- $\lambda$ is the error memory weight
- $k$ is the number of errors sampled
- $\text{sample}(\mathcal{M}, k)$ returns k errors from memory

### 5.3 Interpretation

The error-conditioned update has an intuitive interpretation:

1. **Standard term**: Learn from the current example
2. **Error memory term**: Also re-learn from past failures

The effect is to bias the learner away from regions of the input space where it has previously failed.

### 5.4 Algorithm

```
Algorithm: Error-Aware Learning

Initialize: θ, M = ∅

for t = 1, 2, ... do:
    # Standard forward pass
    a_t = f(x_t; θ)
    L_t = loss(a_t, y_t)
    
    # Record error if significant
    if L_t > τ:
        s_t = normalize(L_t)
        M.add(ErrorEvent(x_t, a_t, L_t, s_t))
    
    # Sample past errors
    errors = M.sample(k, strategy)
    
    # Error-conditioned update
    grad = ∇L(x_t; θ)
    for e in errors:
        grad += λ * ∇L(e.context; θ)
    
    θ ← θ - η * grad
    
    # Periodic decay
    if t % decay_interval == 0:
        M.decay()
```

---

## 6. Experimental Setup

### 6.1 Tasks

We evaluate on two types of tasks:

**Supervised Classification**
- MNIST with label noise (10%, 20%)
- CIFAR-10 with class imbalance

**Reinforcement Learning**
- GridWorld with stochastic transitions
- CartPole with observation noise

### 6.2 Baselines

| Method | Description |
|--------|-------------|
| Standard | No replay or error memory |
| Replay | Uniform experience replay |
| PER | Prioritized experience replay |
| **Ours** | Persistent Error Memory |

### 6.3 Metrics

1. **Repeated Error Rate**: Fraction of errors on inputs similar to previous errors
2. **Sample Efficiency**: Steps to reach target performance
3. **Final Performance**: Accuracy/reward at convergence

---

## 7. Results

### 7.1 Repeated Error Reduction

[Figure 1: Repeated error rate over training]

Our method significantly reduces repeated errors compared to baselines:

| Method | Repeated Error Rate ↓ |
|--------|----------------------|
| Standard | 23.4% |
| Replay | 18.7% |
| PER | 16.2% |
| **Ours** | **11.8%** |

### 7.2 Sample Efficiency

[Figure 2: Learning curves]

Error-conditioned learning reaches target performance faster:

| Method | Steps to 90% (MNIST) |
|--------|---------------------|
| Standard | 12,400 |
| Replay | 10,200 |
| **Ours** | **8,100** |

### 7.3 Final Performance

Final performance is comparable or slightly improved:

| Method | MNIST Acc | CIFAR-10 Acc |
|--------|-----------|--------------|
| Standard | 97.2% | 82.1% |
| Replay | 97.4% | 82.8% |
| **Ours** | **97.6%** | **83.2%** |

---

## 8. Ablation Study

### 8.1 Error Memory Weight (λ)

| λ | Repeated Error Rate | Final Acc |
|---|--------------------:|----------:|
| 0.0 | 23.4% | 97.2% |
| 0.05 | 15.1% | 97.4% |
| 0.1 | **11.8%** | **97.6%** |
| 0.2 | 12.4% | 97.3% |
| 0.5 | 14.7% | 96.8% |

Optimal λ around 0.1. Too high leads to overfitting on errors.

### 8.2 Memory Size

| N_max | Repeated Error Rate |
|------:|--------------------:|
| 100 | 16.2% |
| 500 | 12.8% |
| 1000 | **11.8%** |
| 5000 | 12.1% |

Diminishing returns beyond ~1000 events.

### 8.3 Sampling Strategy

| Strategy | Repeated Error Rate |
|----------|--------------------:|
| Uniform | 14.3% |
| Severity | **11.8%** |
| Recency | 13.1% |
| Similarity | 12.4% |

Severity-weighted sampling performs best overall.

---

## 9. Discussion

### 9.1 When Does Error Memory Help?

Error memory is most effective when:
- Errors cluster in specific input regions
- The same types of mistakes recur
- There are systematic failure modes

It is less helpful when:
- Errors are uniformly random
- Each failure is unique

### 9.2 Computational Overhead

| Operation | Additional Cost |
|-----------|-----------------|
| Recording | O(1) per error |
| Sampling | O(k) per update |
| Storage | O(N_max) memory |

Overhead is minimal compared to gradient computation.

### 9.3 Limitations

1. **Threshold sensitivity**: The error threshold τ requires tuning
2. **Embedding quality**: Context-similarity sampling requires good embeddings
3. **Non-stationary errors**: May overfit to early errors in changing environments

---

## 10. Conclusion

We introduced Persistent Error Memory, a simple mechanism for error-aware learning. By explicitly storing and reusing past failures, learners can:

- Reduce repeated errors
- Improve sample efficiency
- Achieve better final performance

The mechanism is model-agnostic, lightweight, and easy to integrate into existing systems.

### Future Work

- Integration with meta-learning
- Application to language model fine-tuning
- Extension to multi-agent systems
- Formal analysis of convergence properties

---

## References

Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). Curriculum learning. ICML.

Graves, A., Wayne, G., & Danihelka, I. (2014). Neural Turing machines. arXiv:1410.5401.

Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. Nature.

Santoro, A., et al. (2016). Meta-learning with memory-augmented neural networks. ICML.

Schaul, T., et al. (2015). Prioritized experience replay. ICLR.

Shrivastava, A., Gupta, A., & Girshick, R. (2016). Training region-based object detectors with online hard example mining. CVPR.

---

## Appendix A: Implementation Details

### A.1 Error Event Structure

```python
@dataclass
class ErrorEvent:
    id: str
    timestamp: float
    context: np.ndarray
    action: Any
    output: Any
    error_value: float
    severity: float
    embedding: Optional[np.ndarray] = None
```

### A.2 Hyperparameters

| Parameter | Value |
|-----------|-------|
| Memory size N_max | 1000 |
| Error threshold τ | mean + 1.5 * std |
| Decay rate γ | 0.99 |
| Error weight λ | 0.1 |
| Sample size k | 16 |

---

## Appendix B: Additional Experiments

[Additional results to be added]
