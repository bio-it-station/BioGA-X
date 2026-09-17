# biogax.plot_pareto_scatter

<div class="signature-box">
<b>biogax.plot_pareto_scatter</b>(<i>target</i>, <i>config=None</i>, <i>top_k=None</i>, <i>w=None</i>, <i>title=None</i>, <i>xlabel='Similarity (Needleman–Wunsch)'</i>, <i>ylabel='Model score (Target probability)'</i>, <i>pop_color='#2b5c8f'</i>, <i>topk_color='#e76f51'</i>, <i>ax=None</i>, <i>figsize=(7.0, 6.0)</i>, <i>dpi=300</i>, <i>save_path=None</i>, <i>show=False</i>) &rarr; Tuple[Figure, Axes]
</div>

Plots the Pareto front distribution for the final population, highlighting the Top-K right-upper non-dominated individuals based on the multi-objective weighted score.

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
