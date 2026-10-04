# biogax.plot_evolution_history

<div class="signature-box">
<b>biogax.plot_evolution_history</b>(<i>history</i>, <i>config=None</i>, <i>mode='top_k'</i>, <i>title=None</i>, <i>ax=None</i>, <i>figsize=(8.0, 4.5)</i>, <i>dpi=300</i>, <i>show_variation=True</i>, <i>variation_alpha=0.18</i>, <i>cnn_std=None</i>, <i>sim_std=None</i>, <i>variation_scale=1.0</i>, <i>show_legend=None</i>, <i>save_path=None</i>, <i>show=False</i>, <i>**kwargs</i>) &rarr; Tuple[Figure, Axes]
</div>

Plots the generation-by-generation evolution convergence trajectory with optional shaded variation bands ($\pm 1\sigma$) on a dual-axis plot (Target Model Score on the primary left axis and Sequence Similarity on the secondary right axis).

Supports plotting elite Top-K individuals, the entire population mean, or both trajectories side-by-side.

---

## Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `history` | `Union[EvolutionResult, pd.DataFrame]` | *Required* | `EvolutionResult` instance or `history_df` DataFrame from `engine.evolve()`. |
| `config` | `Optional[BioGAXConfig]` | `None` | Configuration object used to infer default `top_k` for labeling. |
| `mode` | `str` | `"top_k"` | Trajectory visualization mode: <br>&bull; `"top_k"`: Trajectory for Top-K elite individuals (default). <br>&bull; `"population"` (or `"all"`, `"mean"`): Trajectory for the overall population mean. <br>&bull; `"both"`: Plots both Top-K elite and Population mean curves on the same axes. <br>&bull; `"motif"`: Convenience shortcut dispatching directly to [`plot_motif_trajectory`](biogax.plot_motif_trajectory.md). |
| `title` | `Optional[str]` | `None` | Custom plot title. |
| `ax` | `Optional[plt.Axes]` | `None` | Pre-existing Matplotlib primary axes to render on. |
| `figsize` | `Tuple[float, float]` | `(8.0, 4.5)` | Canvas dimensions in inches `(width, height)`. |
| `dpi` | `int` | `300` | Output image resolution. |
| `show_variation` | `bool` | `True` | Whether to render shaded variation bands ($\pm \sigma$) around trajectory curves. |
| `variation_alpha`| `float` | `0.18` | Transparency opacity for the shaded variation bands. |
| `cnn_std` | `Optional[Union[str, Sequence, float]]` | `None` | Explicit standard deviation array or column name for the model score trajectory. Defaults to auto-detecting `ru_cnn_std` or `std_cnn`. |
| `sim_std` | `Optional[Union[str, Sequence, float]]` | `None` | Explicit standard deviation array or column name for sequence similarity. Defaults to auto-detecting `ru_sim_std` or `std_sim`. |
| `variation_scale`| `float` | `1.0` | Multiplier applied to standard deviation magnitude (e.g. `1.0` for $\pm 1\sigma$, `1.96` for 95% CI). |
| `show_legend` | `Optional[bool]` | `None` | Whether to render a consolidated legend combining primary and secondary axis entries. Defaults to `True` in `"both"` mode. |
| `save_path` | `Optional[str]` | `None` | Filepath to save the plot figure. |
| `show` | `bool` | `False` | Whether to immediately display the figure via `plt.show()`. |
| `**kwargs` | `Any` | | Backward-compatible parameter aliases (e.g. `top_k=20`). |

---

## Examples

### 1. Default Top-K Convergence with Shaded Variation
```python
from biogax import plot_evolution_history

fig, ax = plot_evolution_history(
    history=result,
    config=config,
    top_k=20,
    show_variation=True,
    save_path="convergence_topk.png",
    show=True
)
```

### 2. Side-by-Side Comparison: Top-K vs. Population (`mode="both"`)
```python
from biogax import plot_evolution_history

# Plots both Top-K elite curves (solid) and population mean curves (dashed)
fig, ax = plot_evolution_history(
    history=result,
    config=config,
    mode="both",
    show_variation=True,
    variation_alpha=0.15,
    save_path="convergence_both.png",
    show=True
)
```
