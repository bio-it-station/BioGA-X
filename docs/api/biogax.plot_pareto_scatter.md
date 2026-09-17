---
orphan: true
---

# biogax.plot_pareto_scatter

Plots the Pareto front distribution for the final population, highlighting the Top-K right-upper non-dominated individuals based on the multi-objective weighted score.

```python
from biogax import plot_pareto_scatter
```

---

## Signature

```python
plot_pareto_scatter(
    target: Union[EvolutionResult, List, np.ndarray],
    config: Optional[BioGAXConfig] = None,
    top_k: Optional[int] = None,
    w: Optional[float] = None,
    title: Optional[str] = None,
    xlabel: str = "Similarity (Needleman–Wunsch)",
    ylabel: str = "Model score (Target probability)",
    pop_color: str = "#2b5c8f",
    topk_color: str = "#e76f51",
    ax: Optional[matplotlib.axes.Axes] = None,
    figsize: Tuple[float, float] = (7.0, 6.0),
    dpi: int = 300,
    save_path: Optional[str] = None,
    show: bool = False
) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
```

---

## Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `target` | `Union[EvolutionResult, List, np.ndarray]` | *Required* | `EvolutionResult` instance, DEAP individuals list, or `(N, 2)` fitness array. |
| `config` | `BioGAXConfig` | `None` | Configuration object used to infer default `top_k` and `w`. |
| `top_k` | `int` | `None` | Number of top right-upper individuals to highlight. |
| `w` | `Optional[float]` | `None` | Weight for scalarized score: `w * Score + (1.0 - w) * Sim`. When `None`, automatically inferred from `config.normalized_weights[0]` (or `0.5`). |
| `save_path` | `str` | `None` | Filepath to save the plot figure. |
| `show` | `bool` | `False` | Whether to call `plt.show()`. |

---

## Example

```python
from biogax import plot_pareto_scatter

# Automatically highlights Top-K individuals using config.normalized_weights
fig, ax = plot_pareto_scatter(
    target=result,
    config=config,
    top_k=20,
    save_path="pareto_scatter.png",
    show=True
)
```
