# biogax.plot_motif_trajectory

<div class="signature-box">
<b>biogax.plot_motif_trajectory</b>(<i>history</i>, <i>config=None</i>, <i>motif=None</i>, <i>metric='rate'</i>, <i>as_percentage=True</i>, <i>title=None</i>, <i>color='#e76f51'</i>, <i>count_color='#2b5c8f'</i>, <i>marker='o'</i>, <i>markersize=5.0</i>, <i>fill_area=True</i>, <i>fill_alpha=0.15</i>, <i>show_legend=True</i>, <i>ax=None</i>, <i>figsize=(8.0, 4.5)</i>, <i>dpi=300</i>, <i>save_path=None</i>, <i>show=False</i>, <i>**kwargs</i>) &rarr; Tuple[Figure, Union[Axes, Tuple[Axes, Axes]]]
</div>

Visualizes the evolutionary trajectory of the target functional motif across generations. Plots the population presence rate (proportion of individuals containing the motif) and/or average motif copy number per sequence with optional shaded variation intervals.

---

## Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `history` | `Union[EvolutionResult, pd.DataFrame]` | *Required* | `EvolutionResult` instance or `history_df` DataFrame output by `EvolutionEngine.evolve()`. |
| `config` | `Optional[BioGAXConfig]` | `None` | Configuration object used to automatically infer `target_motif`. |
| `motif` | `Optional[str]` | `None` | Target motif string for plot annotation. Inferred from `config.target_motif` if `None`. |
| `metric` | `str` | `"rate"` | Trajectory metric to render: <br>&bull; `"rate"` (or `"presence"`): Motif presence rate across the population. <br>&bull; `"count"` (or `"avg_count"`): Average motif copy number per sequence. <br>&bull; `"both"`: Dual-axis plot with presence rate on the left and average count on the right. |
| `as_percentage` | `bool` | `True` | Whether to scale presence rate to percentage ($0\% \sim 100\%$) with a `%` formatter. |
| `title` | `Optional[str]` | `None` | Custom plot title. Defaults to an informative auto-generated title. |
| `color` | `str` | `"#e76f51"` | Primary color for motif presence rate curve (coral). |
| `count_color` | `str` | `"#2b5c8f"` | Secondary color for average count curve in `"both"` or `"count"` mode (navy blue). |
| `marker` | `str` | `"o"` | Matplotlib marker style along generation data points. |
| `markersize` | `float` | `5.0` | Marker symbol size. |
| `fill_area` | `bool` | `True` | Whether to fill the area under the trajectory curve or render shaded variation standard deviation bands. |
| `fill_alpha` | `float` | `0.15` | Opacity for shaded background areas. |
| `show_legend` | `bool` | `True` | Whether to display the legend. |
| `ax` | `Optional[plt.Axes]` | `None` | Pre-existing Matplotlib axes for subplot grid integration. |
| `figsize` | `Tuple[float, float]` | `(8.0, 4.5)` | Figure dimensions in inches `(width, height)`. |
| `dpi` | `int` | `300` | Output image resolution. |
| `save_path` | `Optional[str]` | `None` | Filepath to save the exported figure image. |
| `show` | `bool` | `False` | Whether to immediately display the figure via `plt.show()`. |

---

## Returns

- `Tuple[plt.Figure, Union[plt.Axes, Tuple[plt.Axes, plt.Axes]]]`: Figure and axes objects. When `metric="both"`, returns `(fig, (ax_rate, ax_count))` for the dual axes.

---

## Examples

### 1. Dual-Axis Trajectory (Presence Rate + Copy Count)
```python
from biogax import plot_motif_trajectory

# Plots Presence Rate (%) on left axis and Avg Count on right axis
fig, (ax_rate, ax_count) = plot_motif_trajectory(
    history=result,
    config=config,
    metric="both",
    save_path="motif_trajectory_both.png",
    show=True
)
```

### 2. Presence Rate with Custom Colors
```python
from biogax import plot_motif_trajectory

fig, ax = plot_motif_trajectory(
    history=result,
    motif="GAATATTC",
    metric="rate",
    color="#2a9d8f",
    fill_area=True,
    show=True
)
```
