# biogax.EvolutionEngine

<div class="signature-box">
<b>biogax.EvolutionEngine</b>(<i>config</i>, <i>model</i>, <i>crossover_strategy=None</i>, <i>mutation_strategy=None</i>)
</div>

The core genetic algorithm engine executing population initialization, multi-objective NSGA-II selection, XAI-guided or RNA synonymous variation, biochemical motif attraction, convergence tracking, and early stopping.

---

## Parameters (`__init__`)

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `config` | `BioGAXConfig` | *Required* | Hyperparameter configuration instance. |
| `model` | `BaseModelWrapper` | *Required* | Model wrapper providing `predict()` and `compute_saliency()`. |
| `crossover_strategy` | `Optional[BaseCrossover]` | `None` | Custom crossover operator. Defaults to `InFrameCrossover` if `is_rna_syn` is active, otherwise `XAIGuidedCrossover`. |
| `mutation_strategy` | `Optional[BaseMutator]` | `None` | Custom mutation operator. Defaults to `SynonymousMutator` if `is_rna_syn` is active, otherwise `XAIGuidedMutator`. |

---

## Properties

| Property | Type | Description |
| :--- | :--- | :--- |
| `is_rna_syn` | `bool` | Returns `True` if `seq_type == SequenceType.RNA`, `cds_start is not None`, and `is_synonymous=True`. |
| `motif_attractor` | `Optional[BiochemicalMotifAttractor]` | Automatically instantiated when `config.target_motif` is provided. |

---

## Method: `evolve`

```python
engine.evolve(
    seed_sequence: str,
    seed_mask: Optional[List[bool]] = None
) -> EvolutionResult
```

### Parameters
- **`seed_sequence`** (`str`, Required): Starting template sequence string.
- **`seed_mask`** (`List[bool]`, Optional): Boolean mask where `True` positions are protected from mutation and crossover.

### Key Automatic Capabilities During Evolution
1. **Target Motif Protection & Attraction**:
   - If `config.target_motif` and `config.protect_motif` are enabled, pre-existing exact matches in `seed_sequence` are automatically protected in `seed_mask`.
   - Initial population seeding scans and protects motifs.
   - During reproduction, offspring individuals undergo candidate window evaluation via `BiochemicalMotifAttractor`. Windows exceeding `config.motif_threshold` trigger instant motif formation and boolean locking.
2. **Stop Codon Protection**:
   - If `has_stop_codon=True` and `cds_start` is set, the terminal 3 nucleotides of the CDS are automatically locked in `seed_mask`.
3. **Comprehensive Generational Trajectory Logging (Including Gen 0)**:
   - Full statistics are recorded from Generation 0 (initial population) onward.
   - Records population means and standard deviations (`mean_cnn`, `std_cnn`, `mean_sim`, `std_sim`).
   - Records elite Top-K right-upper metrics (`ru_cnn`, `ru_cnn_std`, `ru_sim`, `ru_sim_std`).
   - When `target_motif` is configured, tracks motif dynamics (`motif_rate`, `motif_avg_count`, `motif_std_count`).
4. **Multi-Objective Composite Ranking**:
   - Best candidate tracking selects the individual maximizing the weighted composite fitness:
     $$\text{Composite} = w_{\text{cnn}} \cdot S_{\text{cnn}} + w_{\text{sim}} \cdot S_{\text{sim}}$$
     where $(w_{\text{cnn}}, w_{\text{sim}}) = \text{config.normalized\_weights}$.

---

## Examples

### 1. Evolution with Motif Guidance
```python
from biogax import BioGAXConfig, SequenceType, EvolutionEngine
from biogax.models import TorchModelWrapper

config = BioGAXConfig(
    seq_type=SequenceType.DNA,
    max_seq_len=1000,
    target_motif="GAATATTC",
    motif_threshold=0.8,
    protect_motif=True
)
wrapper = TorchModelWrapper(model=my_dna_model, config=config)

engine = EvolutionEngine(config=config, model=wrapper)
result = engine.evolve(seed_sequence=my_promoter_seed)
```

### 2. Standard Protein Evolution
```python
from biogax import BioGAXConfig, EvolutionEngine
from biogax.models import TorchModelWrapper

config = BioGAXConfig(max_seq_len=60, cnn_weight=0.7, sim_weight=0.3)
wrapper = TorchModelWrapper(model=my_model, config=config)

engine = EvolutionEngine(config=config, model=wrapper)
result = engine.evolve(seed_sequence="MAESKVVVPESVLKKIKRQEEWALAKKDEAVAAKKKSVEARKLIFKRAEQYAKEYAEKD")
```
