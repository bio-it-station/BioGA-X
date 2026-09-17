---
orphan: true
---

# biogax.plot_sequence_logo

Generates a publication-quality Sequence Logo visualization with reference axis alignment. Supports DNA, RNA, and Protein sequences with customizable gradients (Match vs. Mutant) and region-of-interest (ROI) zooming.

```python
from biogax import plot_sequence_logo
```

---

## Signature

```python
plot_sequence_logo(
    target: Union[EvolutionResult, List[str]],
    ref_seq: str,
    config: Optional[BioGAXConfig] = None,
    top_k: Optional[int] = None,
    alphabet: Optional[List[str]] = None,
    align_mode: Optional[str] = None,
    max_len: Optional[int] = None,
    window: Optional[Tuple[int, int]] = None,
    match_colors: List[str] = ["#E0E0E0", "#808080", "#006400"],
    mismatch_colors: List[str] = ["#E0E0E0", "#FFB6C1", "#B22222"],
    title: Optional[str] = None,
    ax: Optional[matplotlib.axes.Axes] = None,
    figsize: Optional[Tuple[float, float]] = None,
    dpi: int = 300,
    show_colorbar: bool = True,
    save_path: Optional[str] = None,
    show: bool = False
) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
```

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
