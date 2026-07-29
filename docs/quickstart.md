# Quickstart Guide

This guide will walk you through setting up BioGA-X and running your first directed sequence evolution workflow.

## Installation

Install the required Python packages:

```bash
pip install torch captum deap biopython pandas numpy matplotlib
```

## Basic Usage

Here is a step-by-step example using PyTorch and BioGA-X:

### 1. Configure Evolution Parameters

```python
from biogax import BioGAXConfig, SequenceType

config = BioGAXConfig(
    seq_type=SequenceType.PROTEIN,
    max_seq_len=70,
    pop_size=100,
    n_gen=50,
    target_class=1,
    top_k=20,
    xai_guided_p=0.5
)
```

### 2. Wrap Your Deep Learning Model

```python
import torch
from biogax.models import TorchModelWrapper
from model import CNNModel

my_model = CNNModel(num_classes=2, seq_len=70)
ckpt = torch.load("./best_model_weights.pth", map_location="cuda")
my_model.load_state_dict(ckpt)

model_wrapper = TorchModelWrapper(
    model=my_model,
    target_class=config.target_class,
    seq_len=config.max_seq_len,
    device="cuda"
)
```

### 3. Run Evolution

```python
from biogax import EvolutionEngine

engine = EvolutionEngine(config=config, model=model_wrapper)

seed_seq = "MAESKVVVPESVLKKIKRQEEWALAKKDEAVAAKKKSVEARKLIFKRAEQYAKEYAEKD"
seed_mask = [True] * 10 + [False] * (len(seed_seq) - 10)

result = engine.evolve(seed_sequence=seed_seq, seed_mask=seed_mask)
print("Evolved Sequence:", result.best_sequence)
```
