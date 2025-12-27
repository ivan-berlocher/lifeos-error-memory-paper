# Learning with Persistent Error Memory

> Research artefacts for the ICML 2026 paper on Error-Aware Learning with Persistent Memory.

## Motivation

Standard learning algorithms optimize instantaneous loss but do not explicitly condition future updates on past failures. This leads to:

- **Repeated errors** in similar contexts
- **Inefficient learning** from failure signals
- **No systematic memory** of what went wrong

This work introduces **Persistent Error Memory**, a lightweight mechanism that stores past failures and re-injects them into learning via an error-conditioned update rule.

## Key Contributions

1. **Persistent Error Memory** — A structured, bounded memory for storing failure events
2. **Error-Conditioned Update Rule** — Modified learning that explicitly biases away from past failures
3. **Empirical Validation** — Demonstrated reduction in repeated errors across tasks

## Repository Layout

```
lifeos-error-memory-paper/
├── paper/
│   ├── main.md              # Paper source (Markdown)
│   ├── bibliography.bib     # References
│   └── figures/             # Diagrams and plots
├── experiments/
│   ├── supervised/          # Classification experiments
│   └── rl/                  # Reinforcement learning experiments
├── src/
│   └── error_memory.py      # Python reference implementation
└── docs/
    └── icml-submission.md   # Submission guidelines
```

## Relationship to LifeOS

This work was developed within the **LifeOS** research programme as the foundation for error-aware agent learning.

- **LifeOS Implementation**: [`packages/learning-core`](../lifeos/packages/learning-core)
- **LifeOS Specification**: https://github.com/ivan-berlocher/lifeos-spec

The ICML paper presents the mechanism in a model-agnostic, theory-focused way. LifeOS uses the same primitives for production agent systems.

## Quick Links

- [Paper (Markdown)](paper/main.md)
- [Python Implementation](src/error_memory.py)
- [Experiments](experiments/)

## Citation

```bibtex
@inproceedings{berlocher2026errormemory,
  author    = {Berlocher, Ivan},
  title     = {Learning with Persistent Error Memory for Reducing Repeated Failures},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026}
}
```
