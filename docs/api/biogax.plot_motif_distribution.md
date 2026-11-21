# biogax.plot_motif_distribution

<div class="signature-box">
<b>biogax.plot_motif_distribution</b>(<i>target</i>, <i>motif=None</i>, <i>config=None</i>, <i>zoom_hotspot=True</i>, <i>window=None</i>, <i>flank_size=35</i>, <i>max_hotspots=5</i>, <i>min_rate=0.01</i>, <i>title=None</i>, <i>color='#e76f51'</i>, <i>highlight_color='#2b5c8f'</i>, <i>figsize=None</i>, <i>dpi=300</i>, <i>save_path=None</i>, <i>show=False</i>, <i>**kwargs</i>) &rarr; Tuple[Figure, Union[Axes, Tuple[Axes, Axes]]]
</div>

Visualizes the positional occurrence and density distribution of the target motif across the generated sequence population.

Designed specifically for both short and long biological sequences (e.g., $100 \sim 5000+\text{ bp}$ promoter, enhancer, or genomic constructs):
- **Global Overview Track (Upper Panel)**: Full sequence coordinate space showing occurrence frequency bars, with peak callout badges marking top hotspots.
- **Zoomed ROI Focus Panel (Lower Panel)**: Automatically zooms in on the primary hotspot (or user-specified window) with flanking context and precise motif coordinate spans.

> **Alias:** `biogax.plot_motif_positions` is an identical alias for this function.

---

## Parameters

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `target` | `Union[EvolutionResult, List[str]]` | *Required* | `EvolutionResult` instance or list/tuple of evolved candidate sequence strings. |
| `motif` | `Optional[str]` | `None` | Target motif string to search (supports standard IUPAC nucleotide ambiguity codes for DNA/RNA, e.g. `'CANNTG'`). If `None`, inferred from `config.target_motif`. |
| `config` | `Optional[BioGAXConfig]` | `None` | Configuration object used to infer `target_motif`. |
| `zoom_hotspot` | `bool` | `True` | Whether to automatically generate the dual-panel zoomed focus track when sequence length $> 120\text{ bp}$. |
| `window` | `Optional[Tuple[int, int]]` | `None` | Explicit coordinate range `(start_idx, end_idx)` to zoom in on for the lower panel. |
| `flank_size` | `int` | `35` | Flanking region padding in base pairs on each side of the primary hotspot when auto-zooming. |
| `max_hotspots` | `int` | `5` | Maximum number of top hotspot peaks to annotate with callout tags. |
| `min_rate` | `float` | `0.01` | Minimum population presence rate threshold required to be considered a hotspot peak. |
| `title` | `Optional[str]` | `None` | Custom plot title for the global track. |
| `color` | `str` | `"#e76f51"` | Color for distribution bars and peak callout tags (coral). |
| `highlight_color` | `str` | `"#2b5c8f"` | Bounding box and ROI accent color (navy blue). |
| `figsize` | `Optional[Tuple[float, float]]` | `None` | Custom canvas size `(width, height)`. Defaults to `(11.0, 6.5)` with zoom, or `(10.0, 4.2)` for single-track. |
| `dpi` | `int` | `300` | Output image resolution. |
| `save_path` | `Optional[str]` | `None` | Filepath to save the plot figure. |
| `show` | `bool` | `False` | Whether to call `plt.show()`. |

---

## Returns

- `Tuple[plt.Figure, Union[plt.Axes, Tuple[plt.Axes, plt.Axes]]]`:
  - If zooming is active: `(fig, (ax_main, ax_zoom))`
  - If zooming is inactive: `(fig, ax_main)`

---

## Examples

### 1. Dual-Panel Hotspot Distribution
```python
from biogax import plot_motif_distribution

# Automatically detects primary hotspot and zooms into flanking coordinates
fig, (ax_main, ax_zoom) = plot_motif_distribution(
    target=result,
    config=config,
    flank_size=40,
    save_path="motif_distribution.png",
    show=True
)
```

### 2. Manual ROI Coordinate Window
```python
from biogax import plot_motif_positions

# Focus explicitly on window coordinates [200, 350]
fig, (ax_main, ax_zoom) = plot_motif_positions(
    target=result.final_population,
    motif="GAATATTC",
    window=(200, 350),
    show=True
)
```
