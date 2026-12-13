<p align="center">
  <a href="https://bioga-x.readthedocs.io/en/latest/index.html">
    <img src="https://raw.githubusercontent.com/bio-it-station/BioGA-X/main/docs/_static/BioGA-X_LOGO.png" alt="BioGA-X Logo" width="85%" />
  </a>
</p>

<h1 align="center">
  <a href="https://bioga-x.readthedocs.io/en/latest/index.html">BioGA-X</a>
</h1>

<p align="center">
  <b>A multi-objective genetic algorithm framework via explainable AI for biological sequence optimization</b>
</p>

[**BioGA-X**](https://bioga-x.readthedocs.io/en/latest/index.html) is a simple, plug-and-play Python tool for optimizing **protein**, **DNA**, and **RNA** sequences. Just provide a trained deep learning model and a starting sequence — BioGA-X combines **Explainable AI (XAI)** with **Multi-Objective Genetic Algorithms (NSGA-II)** to boost predicted biological activity while keeping sequences close to original sequence.

<p align="center">
  <img src="https://raw.githubusercontent.com/bio-it-station/BioGA-X/main/docs/_static/BioGA-X_abstract.png" alt="BioGA-X Workflow" width="100%" />
</p>

---

## Key Features

- **All-in-One Sequence Support**: Optimize **protein**, **DNA**, and **RNA** sequences in one consistent workflow.
- **XAI-Guided Search**: Uses **Integrated Gradients (IG)** to find important sites, protect key positions, and focus edits on flexible regions — running **over 2× faster** than random search.
- **Plug-and-Play Models**: Works with any pre-trained **PyTorch**, **TensorFlow/Keras**, or **ONNX** model (CNNs, Transformers, multi-input models, etc.) without retraining.
- **Multi-Objective Balance (NSGA-II)**: Improves two goals at once:
  1. **Model Score**: Higher predicted biological activity.
  2. **Sequence Similarity**: Stays close to the starting sequence (via Needleman–Wunsch alignment).
- **Built-In Biological Rules**:
  - **Protein**: Lock important residues with a protection mask.
  - **DNA**: Guide mutations to form and lock target binding motifs.
  - **RNA**: Freely tune the 5' UTR while keeping the coding region (CDS) **100% synonymous** so the protein never changes.
- **Built-In Plots**: Generate sequence logos, convergence curves, and Pareto front plots in one line of code.

---

## Installation

```bash
pip install biogax
```

If needed, install the required dependencies:

```bash
pip install torch captum deap biopython pandas numpy matplotlib
```

---

## Quick Start

Running BioGA-X takes three simple steps: **Configure** → **Wrap Model** → **Evolve**.

```python
import torch
from biogax import BioGAXConfig, SequenceType, EvolutionEngine
from biogax.models import TorchModelWrapper

# 1. Configure evolution settings
config = BioGAXConfig(
    seq_type=SequenceType.PROTEIN,  # PROTEIN, DNA, or RNA
    max_seq_len=70,
    pop_size=100,
    n_gen=50,
    target_class=1,
    xai_guided_p=0.5,               # Mix of XAI-guided and random operators
    cnn_weight=0.6,                 # Weight for model score
    sim_weight=0.4,                 # Weight for sequence similarity
    device="cuda",                  # "cuda" or "cpu"
)

# 2. Wrap your trained PyTorch model
# (For TensorFlow/Keras or ONNX models, use biogax.convert_to_pt first)
model_wrapper = TorchModelWrapper(model=my_model, config=config, channel_first=True)

# 3. Run evolution from a starting sequence
engine = EvolutionEngine(config=config, model=model_wrapper)
seed_seq = "MAESKVVVPESVLKKIKRQEEWALAKKDEAVAAKKKSVEARKLIFKRAEQYAKEYAEKD"
seed_mask = [True] + [False] * (len(seed_seq) - 1)  # Optional: protect the first residue

result = engine.evolve(seed_sequence=seed_seq, seed_mask=seed_mask)
print(f"Best Score: {result.best_score:.4f} | Similarity: {result.best_sim_score:.4f}")
print(f"Best Sequence: {result.best_sequence}")
```

### Visualize Results

```python
from biogax import plot_sequence_logo, plot_evolution_history, plot_pareto_scatter

plot_sequence_logo(target=result, ref_seq=seed_seq, config=config, top_k=20, show=True)
plot_evolution_history(history=result, config=config, top_k=20, show=True)
plot_pareto_scatter(target=result, config=config, top_k=20, show=True)
```

---

## Tutorials & Documentation

| Tutorial | Sequence Type | Goal | Highlight |
| :--- | :--- | :--- | :--- |
| **[Protein Optimization](docs/protein_optimization.md)** | Protein (70 aa) | Boost chloroplast targeting (PlastidTP) | XAI search + residue protection mask |
| **[DNA Optimization](docs/dna_optimization.md)** | DNA (1500 bp) | Design a stress-responsive plant promoter (PlantCRE-CNN) | Automatic motif formation & locking |
| **[RNA Optimization](docs/rna_optimization.md)** | mRNA (121 nt) | Improve translation initiation (TISE-Net) | Free 5' UTR tuning + 100% synonymous CDS |

More guides: [About BioGA-X](docs/about.md) · [Quickstart](docs/quickstart.md) · [API Reference](docs/api_reference.md)

---

## Citation

If you use BioGA-X in your research, please cite:

```bibtex
@article{tsai2026biogax,
    title   = {BioGA-X: A Multi-objective Genetic Algorithm via Explainable AI for Biological Sequence Optimization},
    author  = {Coming soon ...},
    year    = {2026},
    note    = {Manuscript in preparation},
}
```

---

## Support

- Found a bug or want a new feature? Open an [Issue](https://github.com/bio-it-station/BioGA-X/issues).
- Have a question or idea? Join [GitHub Discussions](https://github.com/bio-it-station/BioGA-X/discussions).
