# biogax.EvolutionEngine

<div class="signature-box">
<b>biogax.EvolutionEngine</b>(<i>config</i>, <i>model</i>, <i>crossover_strategy=None</i>, <i>mutation_strategy=None</i>)
</div>

The core genetic algorithm engine executing population initialization, multi-objective NSGA-II selection, XAI-guided or RNA synonymous variation, and convergence-based early stopping.

---

## Parameters (`__init__`)

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `config` | `BioGAXConfig` | *Required* | Hyperparameter configuration instance. |
| `model` | `BaseModelWrapper` | *Required* | Model wrapper providing `predict()` and `compute_saliency()`. |
| `crossover_strategy` | `BaseCrossover` | `None` | Custom crossover operator. Defaults to `InFrameCrossover` if `is_rna_syn` is active, otherwise `XAIGuidedCrossover`. |
| `mutation_strategy` | `BaseMutator` | `None` | Custom mutation operator. Defaults to `SynonymousMutator` if `is_rna_syn` is active, otherwise `XAIGuidedMutator`. |

---

## Properties

| Property | Type | Description |
| :--- | :--- | :--- |
| `is_rna_syn` | `bool` | Returns `True` if `seq_type == SequenceType.RNA`, `cds_start is not None`, and `is_synonymous=True`. |

---

## Method: `evolve`

```python
engine.evolve(
    seed_sequence: str,
    seed_mask: Optional[List[bool]] = None
) -> EvolutionResult
```

### Parameters
- **`seed_sequence`** (`str`, Required): Starting template sequence.
- **`seed_mask`** (`List[bool]`, Optional): Boolean mask where `True` positions are protected from mutation and crossover.

### Automatic Features During Evolution
1. **Stop Codon Protection**: If `has_stop_codon=True` and `cds_start` is set, the terminal 3 nucleotides of the CDS are automatically protected in `seed_mask`.
2. **Synonymous Population Seeding**: When `is_rna_syn` is active, initial population variants are generated using `mutate_rna_synonymous_population_seed`.
3. **Multi-Objective Composite Ranking**: Best candidate tracking selects the individual maximizing the weighted composite fitness:
   $$\text{Composite} = w_{\text{cnn}} \cdot S_{\text{cnn}} + w_{\text{sim}} \cdot S_{\text{sim}}$$
   where $(w_{\text{cnn}}, w_{\text{sim}}) = \text{config.normalized\_weights}$.

---

## Example

```python
from biogax import BioGAXConfig, EvolutionEngine
from biogax.models import TorchModelWrapper

config = BioGAXConfig(max_seq_len=60, cnn_weight=0.7, sim_weight=0.3)
wrapper = TorchModelWrapper(model=my_model, config=config)

engine = EvolutionEngine(config=config, model=wrapper)
result = engine.evolve(seed_sequence="MAESKVVVPESVLKKIKRQEEWALAKKDEAVAAKKKSVEARKLIFKRAEQYAKEYAEKD")
```
