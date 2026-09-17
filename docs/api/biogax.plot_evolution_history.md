---
orphan: true
---

# biogax.plot_evolution_history

Plots the generation-by-generation evolution convergence trajectory for Top-K individuals across generations on a dual-axis plot (Model Score vs. Sequence Similarity).

```python
from biogax import plot_evolution_history
```

---

## Signature

```python
plot_evolution_history(
    history: Union[EvolutionResult, pd.DataFrame],
    config: Optional[BioGAXConfig] = None,
    top_k: Optional[int] = None,
    title: Optional[str] = None,
    ax: Optional[matplotlib.axes.Axes] = None,
    figsize: Tuple[float, float] = (8.0, 4.5),
    dpi: int = 300,
    save_path: Optional[str] = None,
    show: bool = False
) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
```

---

## Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `history` | `Union[EvolutionResult, pd.DataFrame]` | *Required* | `EvolutionResult` object or `history_df` DataFrame. |
| `config` | `BioGAXConfig` | `None` | Configuration object used to retrieve `top_k`. |
| `top_k` | `int` | `None` | Top-K threshold to annotate (defaults to `config.top_k` or `20`). |
| `save_path` | `str` | `None` | Filepath to save the plot figure. |
| `show` | `bool` | `False` | Whether to call `plt.show()`. |

---

## Example

```python
from biogax import plot_evolution_history

fig, ax = plot_evolution_history(
    history=result,
    config=config,
    top_k=20,
    save_path="convergence.png",
    show=True
)
```
