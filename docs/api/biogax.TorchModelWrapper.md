# biogax.TorchModelWrapper

<div class="signature-box">
<b>biogax.TorchModelWrapper</b>(<i>model</i>, <i>config</i>, <i>channel_first=True</i>, <i>feature_extractors=None</i>, <i>input_dtypes=None</i>)
</div>

PyTorch model adapter that encapsulates one-hot encoding, batch inference, and residue-level XAI feature attribution via Captum Integrated Gradients.

Supports both standard single-input models (one-hot tensor) and multi-modal models (e.g. one-hot + CGR matrix + codon embeddings).

---

## Parameters (`__init__`)

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `model` | `torch.nn.Module` | *Required* | PyTorch model instance or loaded TorchScript model. |
| `config` | `BioGAXConfig` | *Required* | Configuration instance containing sequence length, target class, and IG steps. |
| `channel_first` | `bool` | `True` | Dimension order for one-hot encoding: `True` for `(B, C, L)`, `False` for `(B, L, C)`. |
| `feature_extractors` | `List[Callable]` | `None` | Transformation functions for multi-input models. Maps a sequence string to a NumPy array. |
| `input_dtypes` | `List[torch.dtype]` | `None` | Tensor dtypes for each feature extractor branch. |

---

## Methods

### `predict(sequences, batch_size=128)`
Computes predicted target class probabilities for a batch of sequences.
- **`sequences`**: `List[Union[str, List[str]]]`
- **`batch_size`**: `int`, default `128`
- **Returns**: `np.ndarray` of shape `(N,)` with probabilities in $[0, 1]$.

### `compute_saliency(sequences, saliency_input_index=0)`
Computes position-level attribution saliency scores using Integrated Gradients.
- **`sequences`**: `List[Union[str, List[str]]]`
- **`saliency_input_index`**: `int`, default `0` (branch index to attribute in multi-input networks).
- **Returns**: `np.ndarray` of shape `(N, max_seq_len)`.

---

## Example

```python
import torch
from biogax import BioGAXConfig
from biogax.models import TorchModelWrapper

model = torch.load("model.pt")
config = BioGAXConfig(max_seq_len=60, target_class=1)

wrapper = TorchModelWrapper(model=model, config=config)
scores = wrapper.predict(["MAESKVVVPESVLKKIKRQEEWALAKKDEAVAAKKKSVEARKLIFKRAEQYAKEYAEKD"])
saliency = wrapper.compute_saliency(["MAESKVVVPESVLKKIKRQEEWALAKKDEAVAAKKKSVEARKLIFKRAEQYAKEYAEKD"])
```
