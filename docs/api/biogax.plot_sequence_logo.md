# biogax.plot_sequence_logo

<div class="signature-box">
<b>biogax.plot_sequence_logo</b>(<i>target</i>, <i>ref_seq</i>, <i>config=None</i>, <i>top_k=None</i>, <i>alphabet=None</i>, <i>align_mode=None</i>, <i>max_len=None</i>, <i>window=None</i>, <i>match_colors=['#E0E0E0', '#808080', '#006400']</i>, <i>mismatch_colors=['#E0E0E0', '#FFB6C1', '#B22222']</i>, <i>title=None</i>, <i>ax=None</i>, <i>figsize=None</i>, <i>dpi=300</i>, <i>show_colorbar=True</i>, <i>save_path=None</i>, <i>show=False</i>) &rarr; Tuple[Figure, Axes]
</div>

Generates a publication-quality Sequence Logo visualization with reference axis alignment. Supports DNA, RNA, and Protein sequences with customizable gradients (Match vs. Mutant) and region-of-interest (ROI) zooming.

---

## Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `target` | `Union[EvolutionResult, List[str]]` | *Required* | `EvolutionResult` instance or list of sequence strings. |
| `ref_seq` | `str` | *Required* | Reference sequence for alignment and mutation contrast. |
| `config` | `BioGAXConfig` | `None` | Configuration object to auto-infer alphabet, `align_mode`, and `top_k`. |
| `top_k` | `int` | `None` | Number of top sequences to visualize (defaults to `config.top_k`). |
| `window` | `Tuple[int, int]` | `None` | ROI window slicing `(start_idx, end_idx)` (0-indexed). |
| `save_path` | `str` | `None` | Path to save figure (e.g. `"logo.png"`, `"logo.pdf"`). |
| `show` | `bool` | `False` | Whether to call `plt.show()`. |

---

## Example

```python
from biogax import plot_sequence_logo

fig, ax = plot_sequence_logo(
    target=result,
    ref_seq=seed_sequence,
    config=config,
    window=(10, 50),
    save_path="hotspot_logo.pdf",
    show=True
)
```
