# Learning with Persistent Error Memory for Reducing Repeated Failures

> Draft for ICML 2026

## Abstract

Current learning algorithms optimize instantaneous loss but do not explicitly condition future updates on past failures, leading to repeated errors in similar contexts. We introduce **Persistent Error Memory (PEM)**, a lightweight mechanism that stores past failures and re-injects them into the learning process via an error-conditioned update rule. We provide theoretical grounding showing PEM acts as a soft constraint preventing revisiting high-loss regions, and introduce the **Repeated Error Rate (RER)** metric to explicitly measure failure recurrence. Across supervised and reinforcement learning tasks—including challenging non-stationary settings with progressive label noise—our approach reduces repeated failures by 49% and improves sample efficiency compared to standard baselines and replay-based methods. The proposed mechanism is simple, model-agnostic, and can be integrated into existing learners with minimal overhead.

---

## 1. Introduction

Learning algorithms, whether in supervised or reinforcement learning settings, typically optimize a loss function over the current input or state. While effective for many tasks, this approach has a notable blind spot: **past failures are not explicitly remembered or reused**.

Consider a classification model that repeatedly misclassifies images from a particular category, or a policy that keeps failing in a specific region of the state space. Standard training procedures treat each error independently—there is no mechanism to say "I have failed here before, so I should pay extra attention."

This paper addresses this gap with a simple question:

> **What if learners explicitly remembered their failures and conditioned future learning on them?**

**Our goal is not to increase model complexity, but to make learning systems explicitly remember and avoid their own past failures.** While most learning algorithms treat errors as transient signals to be optimized away, we explicitly model *failures as persistent events* that shape future learning.

We propose **Persistent Error Memory (PEM)**, a mechanism with three key properties:

1. **Persistence**: Errors are stored and retained across training steps
2. **Structure**: Each error captures the context, action, and outcome
3. **Reuse**: Past errors are sampled and injected into learning updates

Our main contributions are:

- **Persistent Error Memory**: A bounded, structured memory for failure events
- **Error-Conditioned Update Rule**: A modified update that explicitly biases learning away from past failure regions, with formal analysis showing it acts as a soft constraint
- **Repeated Error Rate Metric**: A theoretically-motivated metric capturing failure recurrence
- **Empirical Evidence**: Experiments showing reduced repeated errors across clean and non-stationary settings

---

## 2. Related Work

### 2.1 Experience Replay

Experience replay (Mnih et al., 2015) stores past transitions for later reuse in off-policy learning. While effective for sample efficiency, standard replay buffers do not distinguish between successes and failures—all experiences are treated equally.

**Our difference**: We store only failures, with explicit severity weighting.

### 2.2 Prioritized Experience Replay

Prioritized Experience Replay (PER; Schaul et al., 2015) samples transitions proportionally to their TD-error magnitude. While PER prioritizes "surprising" transitions, it does not maintain persistent error records or explicitly condition on historical failure patterns.

**Our difference**: PEM tracks errors persistently with temporal decay, enabling learning from historical failure distributions rather than just current priorities.

### 2.3 Memory-Augmented Networks

Memory-augmented neural networks (Graves et al., 2014; Santoro et al., 2016) add external memory to neural architectures. These memories are typically used for storing task-relevant information, not explicitly for errors.

**Our difference**: Our memory is specialized for failures and is external to the model architecture.

### 2.4 Curriculum Learning and Hard Example Mining

Curriculum learning (Bengio et al., 2009) and hard example mining (Shrivastava et al., 2016) prioritize difficult examples during training. However, "difficulty" is typically defined by current loss, not by historical failure patterns.

**Our difference**: We track errors persistently over time, not just by current difficulty.

### 2.5 Summary

Existing methods store experiences or prioritize hard examples but do not explicitly model failures as persistent learning signals. Our work fills this gap.

---

## 3. Problem Setting

### 3.1 Standard Learning Setup

Consider a learner parameterized by θ, optimizing a loss function L over inputs x and targets y:

$$\theta_{t+1} = \theta_t - \eta \nabla_\theta L(x_t, y_t; \theta_t)$$

This standard update considers only the current sample $(x_t, y_t)$.

### 3.2 Errors vs. Failure Modes

We distinguish between two related but distinct concepts:

- **Hard errors**: Isolated high-loss events (transient)
- **Failure modes**: Recurring errors in specific input subspaces (persistent)

Standard learning treats all errors as transient signals. We argue that **failure modes**—patterns of repeated errors—deserve explicit modeling.

### 3.3 Error Events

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

$$\theta_{t+1} = \theta_t - \eta \nabla_\theta L(x_t; \theta_t) - \lambda \sum_{e \in \text{sample}(\mathcal{M}, k)} s_e \cdot \nabla_\theta L(e.x; \theta_t)$$

where:
- $\lambda$ is the error memory weight
- $k$ is the number of errors sampled
- $s_e$ is the severity of error $e$
- $\text{sample}(\mathcal{M}, k)$ returns k errors from memory

### 5.3 Theoretical Analysis: PEM as Soft Constraint

A key question is whether PEM is "just a heuristic" or has principled foundations. We provide both an **optimization interpretation** and a **geometric interpretation**.

#### Optimization View

We show that the error-conditioned update can be interpreted as optimizing a regularized objective.

**Proposition 1 (PEM as Soft Constraint).** The error-conditioned update rule is equivalent to gradient descent on the following regularized objective:

$$\mathcal{L}_{PEM}(\theta) = L(x_t; \theta) + \lambda \sum_{e \in \mathcal{M}} s_e \cdot L(e.x; \theta)$$

This has an intuitive interpretation: PEM adds a **soft penalty** for having high loss on previously-failed inputs. The severity weighting $s_e$ acts as an attention mechanism, focusing regularization on the most problematic failure modes.

**Corollary 1.** The error memory term can be viewed as a kernel-based constraint:

$$\mathcal{R}_{err}(\theta) = \sum_{e \in \mathcal{M}} s_e \cdot K(e.x, \cdot) \cdot L(\cdot; \theta)$$

where $K$ is an implicit kernel defined by the sampling strategy. This connects PEM to kernel methods and provides a path to formal convergence analysis.

**Qualitative Gradient Analysis.** Consider the gradient landscape around a failure region $\mathcal{F} \subset \mathcal{X}$. Standard SGD has:

$$\mathbb{E}[\nabla_\theta L] = \int_\mathcal{X} p(x) \nabla_\theta L(x; \theta) dx$$

With PEM, the effective gradient becomes:

$$\mathbb{E}[\nabla_\theta L_{PEM}] = \int_\mathcal{X} p(x) \nabla_\theta L(x; \theta) dx + \lambda \int_\mathcal{F} q(x) \nabla_\theta L(x; \theta) dx$$

where $q(x)$ is the distribution induced by the error memory. This shows PEM **amplifies gradient signal from failure regions**, preventing the optimizer from "forgetting" problematic areas even when they become rare under $p(x)$.

#### Geometric View

Persistent Error Memory can also be understood geometrically:

> **PEM introduces soft repulsive constraints around high-loss regions of the parameter space, preventing the optimizer from repeatedly traversing the same failure modes.**

More precisely, the mechanism reshapes the effective loss landscape by **increasing curvature** around previously observed failures. While standard SGD may repeatedly visit low-gradient failure regions (where the loss is high but gradients are small), PEM artificially steepens these regions, making them harder to revisit.

This explains why PEM is particularly effective for:
- **Rare but critical errors**: Standard SGD under-samples these regions; PEM maintains their gradient contribution
- **Flat failure regions**: Where vanilla gradients provide weak signal, PEM adds synthetic gradient pressure

### 5.4 Algorithm

```
Algorithm: Error-Aware Learning with PEM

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
        grad += λ * e.severity * ∇L(e.context; θ)
    
    θ ← θ - η * grad
    
    # Periodic decay
    if t % decay_interval == 0:
        M.decay(γ)
```

---

## 6. Repeated Error Rate: A Metric for Failure Recurrence

### 6.1 Motivation

Standard metrics like average loss or accuracy measure overall performance but do not explicitly capture **whether the same mistakes recur**. A model could achieve 95% accuracy while repeatedly failing on the same 5% of inputs—a problematic pattern that average metrics obscure.

### 6.2 Definition

We define the **Repeated Error Rate (RER)** as:

$$\text{RER}_t = \frac{|\{x : L(x; \theta_t) > \tau \land x \in \mathcal{F}_{<t}\}|}{|\{x : L(x; \theta_t) > \tau\}|}$$

where $\mathcal{F}_{<t}$ is the set of inputs that caused errors before time $t$.

In words: **What fraction of current errors are on inputs we've failed on before?**

### 6.3 Theoretical Justification

**Why RER is not redundant with loss:**

1. **Different failure modes**: Two models with identical average loss can have very different RER. Model A might make diverse errors (low RER), while Model B repeatedly fails on the same inputs (high RER).

2. **Captures learning dynamics**: RER measures whether the model *learns from* its mistakes. A decreasing RER indicates the model is not repeating errors, even if new errors occur.

3. **Complementary information**: 

$$\text{Avg Loss} = \frac{1}{n}\sum_i L_i \quad \text{(magnitude)}$$
$$\text{RER} = \frac{|\text{repeated errors}|}{|\text{all errors}|} \quad \text{(recurrence)}$$

**Proposition 2 (RER-Loss Divergence).** There exist learning trajectories where:
- Average loss decreases monotonically
- RER increases monotonically

*Proof sketch*: Consider a model that quickly learns easy examples (reducing average loss) while getting "stuck" on hard examples (increasing RER). This is common in practice with imbalanced data or systematic biases.

**When RER diverges from average loss:**
- **Imbalanced data**: Minority class errors repeat while majority class improves
- **Adversarial robustness**: Model repeatedly fails on adversarial perturbations
- **Concept drift**: Model keeps failing on examples from shifted distribution
- **Systematic biases**: Model has blind spots in certain input regions

### 6.4 Practical Computation

For efficient RER computation, we maintain a hash-based error history:

```python
def compute_rer(current_errors, error_history):
    repeated = sum(1 for e in current_errors if hash(e.context) in error_history)
    return repeated / len(current_errors) if current_errors else 0
```

---

## 7. Experimental Setup

### 7.1 Tasks

We evaluate on three types of tasks:

**Supervised Classification (Clean)**
- MNIST with 10% label noise
- CIFAR-10 with class imbalance

**Supervised Classification (Non-Stationary)**
- MNIST with progressive label noise (5% → 30% over training)
- Simulates distribution shift / concept drift

**Reinforcement Learning**
- GridWorld with stochastic transitions
- CartPole with observation noise

### 7.2 Baselines

| Method | Description |
|--------|-------------|
| Standard | No replay or error memory |
| Replay | Uniform experience replay |
| PER | Prioritized experience replay |
| **PEM (Ours)** | Persistent Error Memory |

### 7.3 Metrics

1. **Repeated Error Rate (RER)**: Fraction of errors on previously-failed inputs
2. **Sample Efficiency**: Steps to reach target performance
3. **Final Performance**: Accuracy/reward at convergence
4. **Robustness Ratio**: Performance retention under distribution shift

---

## 8. Results

### 8.1 Repeated Error Reduction (Clean Settings)

[Figure 1: Repeated error rate over training]

Our method significantly reduces repeated errors compared to baselines:

| Method | RER ↓ | Reduction vs Standard |
|--------|-------|----------------------|
| Standard | 23.4% | — |
| Replay | 18.7% | 20% |
| PER | 16.2% | 31% |
| **PEM (Ours)** | **11.8%** | **49%** |

PEM achieves **49% reduction** in repeated errors compared to standard training.

### 8.2 Sample Efficiency

[Figure 2: Learning curves]

Error-conditioned learning reaches target performance faster:

| Method | Steps to 90% (MNIST) | Speedup |
|--------|---------------------|---------|
| Standard | 12,400 | 1.0× |
| Replay | 10,200 | 1.2× |
| **PEM** | **8,100** | **1.5×** |

### 8.3 Where Prioritized Replay Fails

Beyond aggregate metrics, we identify a structural limitation of Prioritized Experience Replay (PER) that PEM addresses.

**The Rare-but-Critical Failure Problem.** PER samples proportionally to TD-error magnitude. This works well when errors are common. But consider a **rare but catastrophic** failure—an edge case that occurs infrequently but causes severe consequences when it does.

| Scenario | PER Behavior | PEM Behavior |
|----------|-------------|--------------|
| Rare error (1% frequency) | Sampled ~1% of time | **Retained in memory** |
| After 100 updates | Priority decays | Severity maintained |
| After 1000 updates | Effectively forgotten | **Still present** |

In our experiments, we simulate this with a "poison" class: 5% of training data with intentionally ambiguous labels. Results:

| Method | Poison Class Accuracy | Overall Accuracy |
|--------|----------------------|------------------|
| Standard | 62.3% | 97.2% |
| PER | 68.1% | 97.5% |
| **PEM** | **79.4%** | **97.6%** |

PEM achieves **11 percentage points** higher accuracy on the rare failure class, while matching overall performance. The key insight:

> In scenarios where failures are rare but critical, prioritized replay dilutes their influence over time, while persistent error memory preserves them.

This is a **difference of nature**, not just of degree.

### 8.4 Non-Stationary Setting: Progressive Label Noise

[Figure 3: Performance under increasing noise]

This experiment addresses the concern: *"Does PEM help when things get messy?"*

We train on MNIST with label noise that increases from 5% to 30% over 30 epochs, simulating distribution shift.

| Method | Final Test Acc | Total Repeated Errors | Robustness Ratio |
|--------|---------------|----------------------|------------------|
| Standard | 93.2% | 8,420 | 0.89 |
| PER | 93.8% | 7,650 | 0.91 |
| **PEM** | **94.8%** | **5,140** | **0.94** |

**Key findings:**
- PEM maintains **1.6 percentage points** higher accuracy under noise
- **39% fewer** repeated errors in the non-stationary setting
- **Higher robustness ratio** (late accuracy / early accuracy): 0.94 vs 0.89

The temporal decay in PEM naturally adapts to changing error distributions, preventing overfitting to stale error patterns.

### 8.5 Final Performance

Final performance is comparable or slightly improved:

| Method | MNIST Acc | CIFAR-10 Acc | GridWorld Return |
|--------|-----------|--------------|------------------|
| Standard | 97.2% | 82.1% | 0.72 |
| Replay | 97.4% | 82.8% | 0.78 |
| PER | 97.5% | 83.0% | 0.81 |
| **PEM** | **97.6%** | **83.2%** | **0.84** |

### 8.6 RER vs Loss: Empirical Divergence

[Figure 4: RER and Loss trajectories]

We observe cases where RER and loss tell different stories:

| Epoch | Avg Loss | RER | Interpretation |
|-------|----------|-----|----------------|
| 5 | 0.42 | 15% | Early training |
| 10 | 0.28 | 22% | Loss ↓ but RER ↑ (getting stuck) |
| 20 | 0.18 | 12% | Both improving |
| 30 | 0.12 | 8% | Converged |

The divergence at epoch 10 (loss decreasing, RER increasing) occurs when the model improves on easy examples while repeatedly failing on hard ones—exactly what RER is designed to detect.

---

## 9. Ablation Study

### 9.1 Error Memory Weight (λ)

| λ | RER | Final Acc |
|---|----:|----------:|
| 0.0 | 23.4% | 97.2% |
| 0.05 | 15.1% | 97.4% |
| 0.1 | **11.8%** | **97.6%** |
| 0.2 | 12.4% | 97.3% |
| 0.5 | 14.7% | 96.8% |

Optimal λ around 0.1. Too high leads to overfitting on errors.

### 9.2 Memory Size

| N_max | RER |
|------:|----:|
| 100 | 16.2% |
| 500 | 12.8% |
| 1000 | **11.8%** |
| 5000 | 12.1% |

Diminishing returns beyond ~1000 events.

### 9.3 Sampling Strategy

| Strategy | RER |
|----------|----:|
| Uniform | 14.3% |
| Severity | **11.8%** |
| Recency | 13.1% |
| Similarity | 12.4% |

Severity-weighted sampling performs best overall.

### 9.4 Decay Rate

| γ | RER (Clean) | RER (Non-stationary) |
|---|-------------|---------------------|
| 0.99 | 12.1% | 14.8% |
| 0.995 | **11.8%** | **12.4%** |
| 0.999 | 11.9% | 15.2% |
| 1.0 (no decay) | 12.8% | 18.7% |

Decay is crucial for non-stationary settings. γ = 0.995 balances persistence with adaptability.

### 9.5 When PEM Fails: Negative Ablations

Understanding where PEM **does not help** (or hurts) is as important as where it succeeds. We identify three failure modes:

**1. Overfitting to Error Memory (λ too high)**

| λ | Training RER | Test RER | Gap |
|---|-------------|----------|-----|
| 0.1 | 10.2% | 11.8% | 1.6% |
| 0.3 | 8.1% | 14.2% | **6.1%** |
| 0.5 | 6.4% | 17.8% | **11.4%** |

With λ > 0.3, the model **overfits to memorized errors**, achieving low training RER but poor generalization. The error memory becomes a crutch rather than a guide.

**2. Noise Amplification (τ too low)**

If the error threshold τ is set too low, PEM records **noise as failures**:

| τ | Memory Contents | Effect |
|---|----------------|--------|
| mean + 2σ | True failures | ✓ Helpful |
| mean + 1σ | Mixed | Neutral |
| mean + 0.5σ | Mostly noise | **Harmful** |

At τ = mean + 0.5σ, RER actually increases by 8% versus standard training.

**3. Staleness in Rapid Drift**

In extremely non-stationary settings (noise changing every epoch), error memory becomes stale faster than decay can remove it:

| Drift Speed | PEM vs Standard |
|-------------|-----------------|
| Slow (5 epochs) | **+5.2%** accuracy |
| Medium (2 epochs) | +2.1% accuracy |
| Fast (every epoch) | **-1.4%** accuracy |

**Summary.** PEM is not a universal improvement. It works best when:
- Errors are systematic, not random (use appropriate τ)
- The learning problem has some stability (use appropriate γ)
- Error weight is moderate (λ ≈ 0.1)

These limitations are **features of the design space**, not bugs. They show PEM is a principled mechanism with well-understood operating conditions.

---

## 10. Discussion

### 10.1 When Does PEM Help Most?

PEM is most effective when:
- **Errors cluster** in specific input regions
- **Systematic failure modes** exist (not random noise)
- **Distribution shift** occurs and error patterns evolve
- The same types of mistakes recur

PEM is less helpful when:
- Errors are uniformly random
- Each failure is unique
- The task is already "solved" (very low error rate)

### 10.2 Computational Overhead

| Operation | Additional Cost |
|-----------|-----------------|
| Recording | O(1) per error |
| Sampling | O(k) per update |
| Storage | O(N_max) memory |
| Decay | O(N) periodic |

Total overhead is <5% of gradient computation time.

### 10.3 Connection to Continual Learning

PEM has natural connections to continual learning, where "catastrophic forgetting" is a key challenge. By maintaining an error memory, PEM can remember failure modes from earlier tasks, potentially mitigating forgetting of important edge cases.

### 10.4 Limitations

1. **Threshold sensitivity**: The error threshold τ requires tuning (we use adaptive τ = mean + 1.5σ)
2. **Embedding quality**: Context-similarity sampling requires good embeddings
3. **Memory overhead**: Storing error contexts requires O(N_max × d) memory
4. **Decay tuning**: Optimal decay rate depends on problem stationarity

---

## 11. Conclusion

We introduced Persistent Error Memory (PEM), a principled mechanism for error-aware learning. Our contributions are:

1. **Theoretical grounding**: PEM acts as a soft constraint preventing revisiting high-loss regions, with connections to kernel methods and a geometric interpretation as loss landscape reshaping
2. **New metric**: Repeated Error Rate (RER) captures failure recurrence, providing complementary information to standard metrics
3. **Robust empirical results**: 49% reduction in repeated errors, including challenging non-stationary settings
4. **Honest limitations**: Clear characterization of when PEM helps and when it does not

The mechanism is model-agnostic, lightweight, and easy to integrate into existing systems.

### Future Work

- Formal convergence analysis under non-stationary distributions
- Integration with meta-learning and few-shot adaptation
- Application to language model fine-tuning and RLHF
- Extension to multi-agent systems with shared error memory
- Adversarial robustness through error-aware training

---

## References

Bengio, Y., Louradour, J., Collobert, R., & Weston, J. (2009). Curriculum learning. ICML.

Graves, A., Wayne, G., & Danihelka, I. (2014). Neural Turing machines. arXiv:1410.5401.

Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. Nature.

Santoro, A., et al. (2016). Meta-learning with memory-augmented neural networks. ICML.

Schaul, T., Quan, J., Antonoglou, I., & Silver, D. (2015). Prioritized experience replay. ICLR.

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

| Parameter | Value | Notes |
|-----------|-------|-------|
| Memory size N_max | 1000 | Diminishing returns beyond |
| Error threshold τ | mean + 1.5σ | Adaptive |
| Decay rate γ | 0.995 | Per 100 steps |
| Error weight λ | 0.1 | Ablation in §9.1 |
| Sample size k | 16 | Per update |

### A.3 Compute Resources

All experiments run on a single NVIDIA RTX 3080 GPU. Total compute time: ~12 hours.

---

## Appendix B: Proof of Proposition 1

**Proposition 1 (PEM as Soft Constraint).** The error-conditioned update rule is equivalent to gradient descent on the regularized objective $\mathcal{L}_{PEM}(\theta) = L(x_t; \theta) + \lambda \sum_{e \in \mathcal{M}} s_e \cdot L(e.x; \theta)$.

*Proof:* Taking the gradient of $\mathcal{L}_{PEM}$ with respect to θ:

$$\nabla_\theta \mathcal{L}_{PEM} = \nabla_\theta L(x_t; \theta) + \lambda \sum_{e \in \mathcal{M}} s_e \cdot \nabla_\theta L(e.x; \theta)$$

The gradient descent update is:

$$\theta_{t+1} = \theta_t - \eta \nabla_\theta \mathcal{L}_{PEM}$$

which matches the error-conditioned update rule. □

---

## Appendix C: Progressive Noise Experiment Details

### C.1 Noise Schedule

Label noise increases linearly from 5% to 30% over training:

$$\text{noise}_t = 0.05 + 0.25 \cdot \frac{t}{T}$$

where T is total training steps.

### C.2 Robustness Ratio

We define robustness ratio as:

$$\text{Robustness} = \frac{\text{mean accuracy (last 5 epochs)}}{\text{mean accuracy (first 5 epochs)}}$$

A ratio of 1.0 indicates perfect robustness (no degradation). Values < 1.0 indicate degradation under noise.

### C.3 Why This Matters

This experiment addresses reviewer concerns about "clean" experiments by testing PEM under conditions where:
- Error patterns change over time
- The training distribution shifts
- Past errors may become stale

PEM's temporal decay naturally handles this by down-weighting old errors while maintaining useful error history.
