# biogax.BaseModelWrapper

<div class="signature-box">
<b>class biogax.BaseModelWrapper</b>(<i>ABC</i>)
</div>

Abstract Base Class defining the required interface for custom deep learning model wrappers in BioGA-X.

---

## Interface Definition

Custom wrappers must implement `predict` and `compute_saliency`:

```python
from typing import List, Union
import numpy as np
from biogax.models import BaseModelWrapper

class CustomModelWrapper(BaseModelWrapper):
    def predict(self, sequences: List[Union[str, List[str]]], batch_size: int = 128) -> np.ndarray:
        # Return probability array of shape (N,)
        pass

    def compute_saliency(self, sequences: List[Union[str, List[str]]], saliency_input_index: int = 0) -> np.ndarray:
        # Return attribution array of shape (N, seq_len)
        pass
```
