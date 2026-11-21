# About BioGA-X

**BioGA-X** is a unified, plug-and-play Python framework for in silico directed evolution and optimization of **protein**, **DNA**, and **RNA** sequences. Built on **PyTorch**, **Captum**, and **DEAP**, it turns any pre-trained deep learning predictor into an interpretable sequence designer—requiring only a trained model and a starting seed sequence.

---

## Why BioGA-X?

Engineering biological sequences in the lab is slow and can only test a tiny fraction of all possible sequence combinations. While deep learning models have become great at predicting biological function from sequence, using them to *design* new sequences still faces three common challenges:

1. **Single-Modality Pipelines**: Most existing design tools are built for just one sequence type (such as proteins only or promoters only) or require training large generative models from scratch on huge datasets.
2. **Blind Random Mutations**: Standard genetic algorithms treat neural networks as black boxes and apply uniform random edits, which frequently break essential motifs or disrupt protein reading frames.
3. **Drift Away from Natural Sequences**: Optimizing solely for a model's predicted score often introduces too many mutations, producing unrealistic sequences that lose the natural structure and viability of the starting template.

**BioGA-X** solves all three challenges in one lightweight framework by combining **Explainable AI (XAI)**, **multi-objective evolutionary search (NSGA-II)**, and **built-in biological constraints**.

---

## How BioGA-X Works

The BioGA-X pipeline runs in three modular stages:

### 1. Initial Population Generation
Starting from a single wild-type or seed sequence (DNA, RNA, or protein), BioGA-X builds a diverse initial pool of candidate sequences (default size `N = 100`) by applying random variations—point substitution, segment shuffling, segment reversal, insertion, and deletion—while strictly respecting any user-defined protection masks and RNA coding-region rules.

### 2. Multi-Objective Evaluation & Selection (NSGA-II)
Every candidate sequence is scored on **two objectives at the same time**:
- **Target Biological Activity (Model Score)**: Predicted by your deep learning model (such as a 1D CNN, multi-input network, or Transformer).
- **Sequence Conservation (Sequence Similarity)**: Measured against the starting seed sequence using the **Needleman–Wunsch** global alignment algorithm, keeping evolved designs close to natural, viable sequences.

Using **NSGA-II** (Non-dominated Sorting Genetic Algorithm II) with crowding distance and crowded binary tournament selection, BioGA-X finds a diverse Pareto front of sequences that achieve high predicted activity without sacrificing sequence conservation.

### 3. XAI-Guided Genetic Operators & Biological Rules
Instead of editing positions blindly, BioGA-X uses **Integrated Gradients (IG)** to compute an importance (attribution) score for every nucleotide or amino acid:

- **XAI-Guided Mutation**: Mutates low-importance (flexible) positions more frequently while protecting high-importance (critical) sites from harmful changes.
- **XAI-Guided Bidirectional Repair Crossover**: Identifies high-importance segments from a donor parent and transfers them into lower-scoring regions of a receiver parent.
- **Balanced Exploration**: By default (`xai_guided_p = 0.5`), BioGA-X mixes XAI-guided operators with standard random operators. In benchmark tests, this balanced strategy accelerates convergence by **over 2×** compared to random search while maintaining top sequence quality.
- **Modality-Specific Constraints**:
  - **Protein**: Protects user-specified residues (such as the N-terminal initiator Methionine `M`) via boolean masks.
  - **Regulatory DNA**: Dynamically detects near-match regions for target transcription factor binding sites (using IUPAC codes and biochemical matrices), guides mutations to complete them, and locks finished motifs into a protection mask.
  - **Coding RNA (mRNA)**: Allows free exploration in the 5' UTR while restricting the Coding Sequence (CDS) to **100% synonymous codon mutations** and **in-frame (codon-boundary) crossovers**, guaranteeing the translated protein stays unchanged.

---

## Validated Applications

BioGA-X has been validated across three biological engineering case studies—each available as an interactive step-by-step guide in the [Tutorials](tutorials.md) section:

| Sequence Type | Biological Task | Deep Learning Model | Key BioGA-X Feature Used |
| :--- | :--- | :--- | :--- |
| **Protein** | Enhancing chloroplast targeting of **Plastid Transit Peptides (pTPs)** | **PlastidTP** (1D CNN) | XAI-guided operators + N-terminal Methionine protection mask |
| **DNA** | Designing phosphate-starvation responsive **plant promoters** | **PlantCRE-CNN** (1D Residual CNN) | Dynamic formation & protection of the `GAATATTC` binding motif |
| **RNA** | Boosting **mRNA translation initiation** efficiency around `AUG` | **TISE-Net** (Multi-input CNN) | Free 5' UTR tuning + synonymous codon & in-frame CDS constraints |

---

## Software Architecture

BioGA-X separates model evaluation from evolutionary search so you can plug in almost any neural network in just three steps:

1. **Configure (`BioGAXConfig`)**: Choose your sequence type, length, population size, multi-objective weights, and biological rules.
2. **Wrap Your Model (`TorchModelWrapper` / `convert_to_pt`)**: Wrap a PyTorch model directly—or convert Keras (`.h5`), ONNX, or `.pth` checkpoints into TorchScript (`.pt`).
3. **Evolve & Analyze (`EvolutionEngine`)**: Run directed evolution until convergence and inspect the results with built-in sequence logos, convergence plots, Pareto scatter plots, and motif distribution maps.

---

## Authors & Affiliations

- **Bing-Shiun Tsai** — Institute of Information Science, Academia Sinica, Taipei, Taiwan
- **En-Hsuan Su** — Institute of Information Science, Academia Sinica; Department of Biomedical Engineering, National Taiwan University, Taipei, Taiwan
- **Ming-Jung Liu** — Agricultural Biotechnology Research Center, Academia Sinica, Taipei, Taiwan
- **Hsou-min Li** — Institute of Molecular Biology, Academia Sinica, Taipei, Taiwan
- **Huai-Kuang Tsai\*** *(Corresponding Author)* — Institute of Information Science, Academia Sinica, Taipei, Taiwan (`hktsai@iis.sinica.edu.tw`)
