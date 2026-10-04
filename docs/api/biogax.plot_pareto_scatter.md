# biogax.plot_pareto_scatter

<div class="signature-box">
<b>biogax.plot_pareto_scatter</b>(<i>target</i>, <i>config=None</i>, <i>top_k=None</i>, <i>w=None</i>, <i>title=None</i>, <i>xlabel='Similarity (Needleman–Wunsch)'</i>, <i>ylabel='Model score (Target probability)'</i>, <i>pop_color='#2b5c8f'</i>, <i>topk_color='#e76f51'</i>, <i>ax=None</i>, <i>figsize=(7.0, 6.0)</i>, <i>dpi=300</i>, <i>save_path=None</i>, <i>show=False</i>, <i>**kwargs</i>) &rarr; Tuple[Figure, Axes]
</div>

Plots the Pareto front scatter distribution for the final population, highlighting the Top-K right-upper non-dominated individuals selected by the multi-objective weighted composite score ($w \cdot S_{\text{cnn}} + (1 - w) \cdot S_{\text{sim}}$).

> **Alias:** `biogax.plot_final_pareto_scatter` is an identical alias for this function.

---

## Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `target` | `Union[EvolutionResult, List, np.ndarray]` | *Required* | `EvolutionResult` instance, DEAP individuals list (`final_pop`), or `(N, 2)` fitness array. |
| `config` | `Optional[BioGAXConfig]` | `None` | Configuration object used to infer default `top_k` and normalized objective weight `w`. |
| `top_k` | `Optional[int]` | `None` | Number of top right-upper individuals to highlight with accent markers. |
| `w` | `Optional[float]` | `None` | Weight for scalarized score: $w \cdot \text{Score} + (1.0 - w) \cdot \text{Sim}$. When `None`, automatically inferred from `config.normalized_weights[0]` (or `0.5`). |
| `title` | `Optional[str]` | `None` | Custom plot title. |
| `xlabel` | `str` | `"Similarity (Needleman–Wunsch)"` | Horizontal axis label. |
| `ylabel` | `str` | `"Model score (Target probability)"` | Vertical axis label. |
| `pop_color` | `str` | `"#2b5c8f"` | Scatter point color for the general evolved population (navy blue). |
| `topk_color` | `str` | `"#e76f51"` | Scatter point color and highlight ring for Top-K elite individuals (coral). |
| `ax` | `Optional[plt.Axes]` | `None` | Pre-existing Matplotlib axes for grid integration. |
| `figsize` | `Tuple[float, float]` | `(7.0, 6.0)` | Canvas dimensions in inches `(width, height)`. |
| `dpi` | `int` | `300` | Output image resolution. |
| `save_path` | `Optional[str]` | `None` | Filepath to save the plot figure. |
| `show` | `bool` | `False` | Whether to immediately display the figure via `plt.show()`. |
| `**kwargs` | `Any` | | Backward-compatible parameter aliases (e.g. `final_pop`, `k`). |

---

## Examples

### 1. Basic Pareto Scatter with Config Inference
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

### 2. Custom Weights and Styling
```python
from biogax import plot_final_pareto_scatter

fig, ax = plot_final_pareto_scatter(
    target=result,
    w=0.7,
    top_k=15,
    pop_color="#457b9d",
    topk_color="#e63946",
    title="Custom Weighted Pareto Trade-Off",
    show=True
)
```
