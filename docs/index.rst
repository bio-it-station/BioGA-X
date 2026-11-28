.. image:: _static/BioGA-X_LOGO.png
   :alt: BioGA-X Logo
   :align: center
   :width: 85%
   :class: biogax-hero-logo

BioGA-X: A multi-objective genetic algorithm framework via explainable AI for biological sequence optimization
======================================================================================================

.. image:: _static/BioGA-X_abstract.png
   :alt: BioGA-X Workflow
   :align: center
   :width: 100%
   :class: biogax-abstract-img

**BioGA-X** is a lightweight, plug-and-play Python framework for in silico directed evolution and optimization of biological sequences (**protein**, **DNA**, and **RNA**). Requiring only a pre-trained deep learning model and a starting seed sequence, BioGA-X combines **Explainable AI (XAI)** with **Multi-Objective Genetic Algorithms (NSGA-II)** to improve predicted biological activity while preserving sequence conservation and key functional features.

BioGA-X's key features
^^^^^^^^^^^^^^^^^^^^^^
- **XAI-Guided Evolutionary Operators**: Uses Explainable AI (Integrated Gradients) to identify important functional sites and steer crossover and mutation toward flexible regions—accelerating optimization by over 2× compared to unguided search while protecting critical residues.
- **Plug-and-Play Deep Learning Fitness**: Works with any pre-trained PyTorch, TensorFlow/Keras, or ONNX neural network (CNNs, Transformers, multi-input models, etc.) without retraining generative models.
- **Multi-Objective Optimization (NSGA-II)**: Balances two competing goals at once—maximizing predicted biological activity and maintaining sequence similarity (via Needleman–Wunsch global alignment) to keep designs biologically realistic.
- **Domain-Specific Biological Rules**: Supports customizable constraints across modalities, including user-defined residue protection masks for proteins, dynamic motif attraction and protection (using BLOSUM62 / TRANS matrices) for regulatory DNA, and strictly synonymous codon mutation with in-frame crossover for coding RNA.
- **Unified Multi-Modal Support**: Handles protein, DNA, and RNA sequence engineering within a single consistent workflow.
- **Modular & Built-In Visualization**: Easily customize genetic operators and hyperparameters, and inspect results with publication-ready plots (sequence logos, convergence curves, Pareto fronts, and motif maps).

Citing BioGA-X
^^^^^^^^^^^^^^
If you use BioGA-X in your research, please cite our work:

.. code-block:: bibtex

    @article{tsai2026biogax,
        title   = {BioGA-X: A Multi-objective Genetic Algorithm via Explainable AI for Biological Sequence Optimization},
        author  = {Coming soon ...},
        year    = {2026},
        note    = {Manuscript in preparation},
    }

Support
^^^^^^^
Found a bug or would like to see a feature implemented? Feel free to submit an
`issue <https://github.com/brent88310070/BioGA-X/issues>`_. Have a question or would like to start a new discussion? Head over to `GitHub discussions <https://github.com/brent88310070/BioGA-X/discussions>`_. Your help to improve BioGA-X is highly appreciated.

.. toctree::
   :maxdepth: 1
   :caption: User Guide:

   about
   quickstart
   api_reference

.. toctree::
   :maxdepth: 1
   :caption: Tutorials:

   tutorials
