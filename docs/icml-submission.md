# ICML 2026 Submission Guidelines

## Key Dates (Tentative)

- **Abstract submission**: January 2026
- **Paper submission**: January 2026
- **Reviews**: February-March 2026
- **Notification**: April 2026
- **Camera-ready**: May 2026
- **Conference**: July 2026

## Format Requirements

### Page Limit
- **Main paper**: 8 pages (excluding references)
- **Supplementary**: Unlimited (appendix)

### Template
Use the official ICML 2026 LaTeX template:
- https://icml.cc/Conferences/2026/StyleAuthorInstructions

### Anonymization
- Double-blind review
- Remove author names and affiliations
- Anonymize self-citations where possible
- Do not include acknowledgements in submitted version

## Our Paper Checklist

### Required Sections
- [x] Abstract (~150 words)
- [x] Introduction
- [x] Related Work
- [x] Problem Setting
- [x] Method (Persistent Error Memory)
- [x] Error-Conditioned Update Rule
- [x] Experimental Setup
- [ ] Results (need actual experiments)
- [x] Ablation Study (structure ready)
- [x] Discussion
- [x] Conclusion

### Experiments Needed
- [ ] MNIST with label noise
- [ ] CIFAR-10 with class imbalance
- [ ] GridWorld RL
- [ ] CartPole with noise

### Figures Needed
- [ ] Architecture diagram
- [ ] Learning curves
- [ ] Repeated error rate plot
- [ ] Ablation plots

### Code
- [x] Python implementation
- [x] TypeScript implementation (LifeOS)
- [ ] Experiment scripts
- [ ] Reproducibility package

## Submission Strategy

### Title Options
1. "Learning with Persistent Error Memory for Reducing Repeated Failures" (current)
2. "Error-Aware Learning Through Persistent Failure Memory"
3. "Don't Make the Same Mistake Twice: Persistent Error Memory for Learning"

### Positioning
- **Primary area**: Learning theory / Online learning
- **Secondary**: Reinforcement learning / Memory-augmented models
- **Keywords**: error memory, experience replay, curriculum learning, sample efficiency

### Claims (Falsifiable)

1. "Persistent Error Memory reduces repeated errors by X% compared to standard replay"
2. "Error-conditioned updates improve sample efficiency by X steps"
3. "The overhead is O(k) per update, where k is sample size"

## Reviewer Objections to Anticipate

| Objection | Our Response |
|-----------|--------------|
| "This is just prioritized replay" | We store only failures with explicit severity; standard PER stores all experiences |
| "Overfitting to errors?" | Ablation shows optimal λ; decay prevents over-emphasis |
| "How to set threshold τ?" | Adaptive threshold = mean + 1.5*std; ablation provided |
| "Limited novelty" | Mechanism is simple by design; novelty is in explicit failure modeling |

## Notes

- Do NOT mention LifeOS in the paper
- Do NOT discuss cognitive aspects / responsibility / LLAT
- Keep it purely ML-focused
- Save broader implications for NeurIPS paper
