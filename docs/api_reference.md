# API Reference

Detailed documentation of BioGA-X modules and classes.

## Config Module (`biogax.config`)

### `BioGAXConfig`

Central configuration object managing GA hyper-parameters.

```python
class BioGAXConfig:
    seq_type: SequenceType = SequenceType.PROTEIN
    max_seq_len: int = 70
    target_class: int = 1
    num_classes: int = 2
    pop_size: int = 100
    n_gen: int = 100
    base_mut_prob: float = 0.05
    align_mode: str = "left"
    top_k: int = 20
    growth_threshold: float = 0.001
    no_growth_limit: int = 3
    ig_steps: int = 30
    xai_guided_p: float = 0.5
    device: str = "cuda"
```

---

## Models Module (`biogax.models`)

### `BaseModelWrapper`

Abstract base class for wrapping prediction models.

### `TorchModelWrapper`

PyTorch wrapper providing sequence one-hot encoding and Captum Integrated Gradients attribution.

---

## Operators Module (`biogax.operators`)

### Crossover Operators
- `StandardTwoPointCrossover`
- `XAIGuidedCrossover`

### Mutation Operators
- `StandardMutator`
- `XAIGuidedMutator`

---

## Engine Module (`biogax.engine`)

### `EvolutionEngine`

NSGA-II evolution engine managing selection, crossover, mutation, and early stopping.

### `EvolutionResult`

Result container with `best_sequence`, `best_score`, `history_df`, `pareto_front`, and `final_population`.
