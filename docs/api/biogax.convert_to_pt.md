---
orphan: true
---

# biogax.convert_to_pt

Utility to convert pre-trained deep learning models from various formats (`.pth`, `.pt`, `.h5`, TensorFlow SavedModel, or `.onnx`) into a self-contained, architecture-independent TorchScript (`.pt`) file.

```python
from biogax import convert_to_pt
```

---

## Signature

```python
convert_to_pt(
    input_path: str,
    output_path: str = "converted_model.pt",
    config: object = None,
    input_shape: tuple = None,
    dtype: torch.dtype = torch.float32,
    is_token_input: bool = None,
    vocab_size: int = None,
) -> str
```

## Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `input_path` | `str` | *Required* | Path to the source model file (`.pth`, `.pt`, `.h5`, `.onnx`) or SavedModel directory. |
| `output_path` | `str` | `"converted_model.pt"` | Path where the output TorchScript model will be saved. |
| `config` | `BioGAXConfig` | `None` | Optional configuration object from which `input_shape` and `vocab_size` can be inferred. |
| `input_shape` | `tuple` | `(1, 3, 224, 224)` | Input tensor shape used for tracing PyTorch (`.pth`) models. |
| `dtype` | `torch.dtype` | `torch.float32` | Input tensor data type for PyTorch tracing. |
| `is_token_input` | `bool` | `False` | Set `True` if the model takes integer token IDs rather than one-hot float tensors. |
| `vocab_size` | `int` | `100` | Upper bound range for dummy token indices during model tracing. |

## Returns
- **`str`**: Path to the generated TorchScript (`.pt`) file.

---

## Examples

```python
from biogax import convert_to_pt, BioGAXConfig

config = BioGAXConfig(max_seq_len=100)
pt_model_path = convert_to_pt("my_tf_model.h5", output_path="model.pt", config=config)
```
