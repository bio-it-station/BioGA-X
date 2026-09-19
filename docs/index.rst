BioGA-X: A Multi-objective Genetic Algorithm via Explainable AI for Biological Sequence Optimization
======================================================================================

.. image:: _static/BioGA-X_abstract.png
   :alt: BioGA-X Workflow
   :align: center
   :width: 100%

**BioGA-X** is a Python framework tailored for directed evolution and in silico optimization of biological sequences (DNA, RNA, and protein). By synergizing deep learning fitness predictors with Explainable AI (XAI) and Multi-Objective Genetic Algorithms (NSGA-II), BioGA-X accelerates functional sequence design while preserving biological viability and evolutionary integrity.

BioGA-X's key features
^^^^^^^^^^^^^^^^^^^^^^
- **XAI-Guided Evolutionary Operators**: Employs Explainable AI (e.g., Integrated Gradients) to pinpoint functional hotspots and salient motifs, steering crossover and mutation operations to avoid destructive edits.
- **Deep Learning Fitness Evaluation**: Seamlessly integrates pre-trained or custom neural networks (CNNs, Transformers, etc.) as objective functions to predict biological activities.
- **Multi-Objective Optimization (NSGA-II)**: Solves Pareto-optimal trade-offs between maximizing predicted model scores and preserving sequence conservation (via Needleman-Wunsch global alignment).
- **Multi-Modal Sequence Engineering**: Supports sequence generation and optimization across DNA, RNA, and protein domains out-of-the-box.
- **Modular & Extensible Architecture**: Easily customize candidate representations, genetic operators, fitness evaluations, and evolutionary hyperparameters.

Citing BioGA-X
^^^^^^^^^^^^^^
If you include or rely on BioGA-X when publishing research, please adhere to the following citation guide:

.. code-block:: bibtex

    @article{
    comming soon
    }


