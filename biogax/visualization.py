"""
BioGA-X Visualization Module
Provides high-flexibility visualization tools for GA evolution results (EvolutionResult)
and generated sequence populations.
"""

import re
import warnings
from typing import List, Optional, Sequence, Tuple, Union

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import pandas as pd

from .config import BioGAXConfig, IUPAC_DNA, SequenceType
from .engine import EvolutionResult

try:
    import logomaker
except ImportError:
    logomaker = None


def plot_sequence_logo(
    target: Union[EvolutionResult, List[str]],
    ref_seq: Optional[str] = None,
    config: Optional[BioGAXConfig] = None,
    top_k: Optional[int] = None,
    alphabet: Optional[List[str]] = None,
    align_mode: Optional[str] = None,
    max_len: Optional[int] = None,
    window: Optional[Tuple[int, int]] = None,
    match_colors: Optional[List[str]] = None,
    mismatch_colors: Optional[List[str]] = None,
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Optional[Tuple[float, float]] = None,
    dpi: int = 300,
    show_colorbar: bool = True,
    save_path: Optional[str] = None,
    show: bool = False,
    **kwargs
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Generate a publication-quality Sequence Logo visualization with reference axis alignment.
    Supports DNA, RNA, and Protein sequences with adaptive scaling, customizable gradients,
    and region-of-interest (ROI) zooming.

    Args:
        target (Union[EvolutionResult, List[str]]): EvolutionResult object or a list of sequence strings.
        ref_seq (str, optional): Reference/seed sequence for alignment and mutation contrast.
        config (BioGAXConfig, optional): Configuration object to infer alphabet, align_mode, max_seq_len, top_k.
        top_k (int, optional): Number of top-performing sequences to visualize.
        alphabet (list[str], optional): Custom alphabet list (e.g. ["A", "C", "G", "T"]).
        align_mode (str, optional): Alignment padding direction ("left" or "right").
        max_len (int, optional): Maximum window length L.
        window (Tuple[int, int], optional): Subsequence slice (start_idx, end_idx) (0-indexed).
        match_colors (list[str], optional): Color gradient for reference matches (default: grey to dark green).
        mismatch_colors (list[str], optional): Color gradient for mutations (default: grey to deep red).
        title (str, optional): Custom plot title.
        ax (matplotlib.axes.Axes, optional): Matplotlib axes to render on. Creates new Figure if None.
        figsize (Tuple[float, float], optional): Figure dimension (width, height). Auto-calculated if None.
        dpi (int): Image resolution (default: 300).
        show_colorbar (bool): Whether to show the Match/Mutant frequency colorbar legend (default: True).
        save_path (str, optional): Filepath to save the figure (e.g. "logo.png" or "logo.pdf").
        show (bool): Whether to immediately display the figure via plt.show() (default: False).
        **kwargs: Legacy parameter aliases (e.g. input_seq_str, final_sequences).

    Returns:
        Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: The figure and axes objects.
    """
    if logomaker is None:
        raise ImportError(
            "logomaker is required for sequence logo visualization. "
            "Please install it via `pip install logomaker`."
        )

    # 0. Legacy argument compatibility and target resolution
    if "input_seq_str" in kwargs and ref_seq is None:
        ref_seq = kwargs["input_seq_str"]
    if "final_sequences" in kwargs and (target is None or isinstance(target, str)):
        target = kwargs["final_sequences"]

    if isinstance(target, EvolutionResult):
        sequences = list(target.final_population)
        if top_k is None and config is not None and hasattr(config, "top_k"):
            top_k = config.top_k
    elif isinstance(target, (list, tuple)):
        sequences = list(target)
    else:
        raise ValueError("`target` must be an EvolutionResult object or a list of sequence strings.")

    if top_k is not None:
        sequences = sequences[:top_k]

    if ref_seq is None:
        raise ValueError("`ref_seq` (Reference sequence) is required for alignment and mutation comparison.")

    # 1. Determine alignment mode (explicit > config > default "left")
    if align_mode is not None:
        mode = align_mode.lower()
    elif config is not None and hasattr(config, "align_mode"):
        mode = config.align_mode.lower()
    else:
        mode = "left"

    # 2. Determine alphabet
    if alphabet is not None:
        base_alphabet = alphabet
    elif config is not None and hasattr(config, "alphabet"):
        base_alphabet = config.alphabet
    else:
        unique_chars = sorted(set(ref_seq.upper()))
        if all(c in "ACGTUN" for c in unique_chars):
            base_alphabet = list("ACGU") if "U" in unique_chars else list("ACGT")
        else:
            base_alphabet = list("ACDEFGHIKLMNPQRSTVWY")

    alphabet = list(dict.fromkeys([c.upper() for c in base_alphabet]))

    # 3. Determine alignment window length L
    ref_seq_clean = ref_seq.upper()
    if max_len is not None:
        L = min(max_len, len(ref_seq_clean))
    elif config is not None and hasattr(config, "max_seq_len"):
        L = max(len(ref_seq_clean), max((len(s) for s in sequences), default=0), config.max_seq_len)
    else:
        L = max(len(ref_seq_clean), max((len(s) for s in sequences), default=0))

    # 4. Sequence alignment (left / right padding)
    def _align(s: str, target_len: int, align_right: bool = False) -> str:
        s_up = s.upper()
        if len(s_up) == target_len:
            return s_up
        elif len(s_up) < target_len:
            pad = "-" * (target_len - len(s_up))
            return (pad + s_up) if align_right else (s_up + pad)
        else:
            return s_up[-target_len:] if align_right else s_up[:target_len]

    is_right = (mode == "right")
    aligned_ref = _align(ref_seq_clean, L, align_right=is_right)
    aligned_seqs = [_align(s, L, align_right=is_right) for s in sequences]

    # 5. Region of Interest (ROI) slicing
    if window is not None:
        w_start, w_end = max(0, window[0]), min(L, window[1])
        aligned_ref = aligned_ref[w_start:w_end]
        aligned_seqs = [s[w_start:w_end] for s in aligned_seqs]
        orig_indices = list(range(w_start, w_end))
        L = len(aligned_ref)
    else:
        orig_indices = list(range(L))

    # 6. Calculate position-wise residue frequencies
    n_seqs = max(1, len(aligned_seqs))
    trial_rows = []
    for i in range(L):
        counts = {char: 0 for char in alphabet}
        for seq in aligned_seqs:
            res = seq[i]
            if res in counts:
                counts[res] += 1
        freqs = {char: counts[char] / n_seqs for char in alphabet}
        trial_rows.append(freqs)

    df_generated = pd.DataFrame(trial_rows, columns=alphabet)
    df_generated.index = np.arange(0, L)

    # 7. Setup color gradients
    match_colors = match_colors or ["#E0E0E0", "#808080", "#006400"]
    mismatch_colors = mismatch_colors or ["#E0E0E0", "#FFB6C1", "#B22222"]
    match_cmap = mcolors.LinearSegmentedColormap.from_list("match_grad", match_colors)
    mismatch_cmap = mcolors.LinearSegmentedColormap.from_list("mismatch_grad", mismatch_colors)

    # 8. Initialize or reuse Axes
    if ax is None:
        default_figsize = figsize or (max(12.0, L * 0.22), 4.0)
        fig, ax = plt.subplots(figsize=default_figsize, dpi=dpi)
    else:
        fig = ax.figure

    # 9. Render Sequence Logo
    logo = logomaker.Logo(df_generated, ax=ax, color_scheme="gray", fade_below=0, shade_below=0)

    # Apply per-glyph gradient coloring based on reference identity
    for i in range(L):
        target_char = aligned_ref[i]
        for char in alphabet:
            freq = df_generated.loc[i, char]
            if freq > 0:
                if char == target_char:
                    color_hex = mcolors.to_hex(match_cmap(freq))
                else:
                    color_hex = mcolors.to_hex(mismatch_cmap(freq ** 0.8))
                logo.style_single_glyph(p=i, c=char, color=color_hex)

    # 10. Inset Colorbar Legend
    if show_colorbar:
        try:
            ax_leg = inset_axes(
                ax,
                width="3%",
                height="70%",
                loc="lower left",
                bbox_to_anchor=(1.02, 0.15, 1, 1),
                bbox_transform=ax.transAxes,
                borderpad=0
            )
            leg_img = np.zeros((256, 2, 3))
            for idx, f in enumerate(np.linspace(0, 1, 256)):
                leg_img[idx, 0, :] = mcolors.to_rgb(match_cmap(f))
                leg_img[idx, 1, :] = mcolors.to_rgb(mismatch_cmap(f))

            ax_leg.imshow(leg_img, aspect="auto", origin="lower", extent=[0, 2, 0, 1])
            ax_leg.set_xticks([0.5, 1.5])
            ax_leg.set_xticklabels(["Match", "Mutant"], fontsize=9, rotation=45)
            ax_leg.set_yticks([0, 0.5, 1])
            ax_leg.set_yticklabels(["0.0", "0.5", "1.0"])
            ax_leg.yaxis.tick_right()
            ax_leg.set_title("Freq Scale", fontsize=10, pad=10)
        except Exception as e:
            warnings.warn(f"Could not create Inset Colorbar: {e}")

    # 11. Layout and axis labels
    logo.style_spines(visible=False)
    logo.style_spines(spines=("left", "bottom"), visible=True)

    font_sz = max(5, min(9, int(550 / max(1, L))))
    xtick_labels = [f"{orig_indices[i]+1}\n{aligned_ref[i]}" for i in range(L)]
    ax.set_xticks(range(L))
    ax.set_xticklabels(xtick_labels, fontsize=font_sz, family="monospace")
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_xlim(-0.5, L - 0.5)
    ax.xaxis.grid(True, linestyle=":", alpha=0.3)

    num_seqs = len(sequences)
    main_title = title or f"Sequence Logo (Top {num_seqs} vs Reference | align='{mode}')"
    ax.set_title(main_title, fontsize=13, pad=15)

    # 12. Save and display
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()

    return fig, ax


def plot_evolution_history(
    history: Union[EvolutionResult, pd.DataFrame],
    config: Optional[BioGAXConfig] = None,
    mode: str = "top_k",
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (8.0, 4.5),
    dpi: int = 300,
    show_variation: bool = True,
    variation_alpha: float = 0.18,
    cnn_std: Optional[Union[str, Sequence[float], np.ndarray, float]] = None,
    sim_std: Optional[Union[str, Sequence[float], np.ndarray, float]] = None,
    variation_scale: float = 1.0,
    show_legend: Optional[bool] = None,
    save_path: Optional[str] = None,
    show: bool = False,
    **kwargs
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot GA generation-wise evolution convergence trajectory with optional shaded variation bands.

    Supports plotting Top-K individuals, the entire population, or both side-by-side.
    Plots Target Score on the primary (left) axis and Sequence Similarity on the secondary (right) axis.

    Args:
        history (Union[EvolutionResult, pd.DataFrame]): EvolutionResult object or history DataFrame.
        config (BioGAXConfig, optional): Configuration object to retrieve default top_k.
        mode (str): Plotting target mode. Options:
            - "top_k": Convergence trajectory for Top-K individuals (default).
            - "population" (or "all"): Convergence trajectory for the entire population mean.
            - "both": Plot both Top-K and Population mean curves on the same axes.
        title (str, optional): Custom plot title.
        ax (matplotlib.axes.Axes, optional): Matplotlib axes to render on.
        figsize (Tuple[float, float]): Canvas size (width, height).
        dpi (int): Image resolution.
        show_variation (bool): Whether to render shaded variation bands around curves (default: True).
        variation_alpha (float): Transparency for shaded variation bands (default: 0.18).
        cnn_std (Union[str, Sequence[float], np.ndarray, float], optional):
            Explicit standard deviation/variation for the model score curve.
        sim_std (Union[str, Sequence[float], np.ndarray, float], optional):
            Explicit standard deviation/variation for the sequence similarity curve.
        variation_scale (float): Multiplier applied to the variation magnitude (default: 1.0).
        show_legend (bool, optional): Whether to display a consolidated legend. Defaults to True in "both" mode.
        save_path (str, optional): Filepath to save the plot.
        show (bool): Whether to immediately display the figure via plt.show().
        **kwargs: Legacy argument compatibility (e.g. top_k).

    Returns:
        Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: (fig, ax1)
    """
    if isinstance(history, EvolutionResult):
        df = history.history_df.copy()
    elif isinstance(history, pd.DataFrame):
        df = history.copy()
    else:
        raise ValueError("`history` must be an EvolutionResult object or pd.DataFrame.")

    plot_mode = mode.lower().strip()
    if plot_mode == "motif":
        return plot_motif_trajectory(
            history=history,
            config=config,
            title=title,
            ax=ax,
            figsize=figsize,
            dpi=dpi,
            save_path=save_path,
            show=show,
            **kwargs
        )
    if plot_mode not in ("top_k", "population", "all", "mean", "both"):
        warnings.warn(f"Unknown mode '{mode}', defaulting to 'top_k'.")
        plot_mode = "top_k"

    # Resolve Top-K string for labeling (auto-inferred from config, fallback to kwargs or 'K')
    raw_k = kwargs.get("top_k") or (config.top_k if config is not None and hasattr(config, "top_k") else None)
    k_tag = f"Top-{raw_k}" if raw_k is not None else "Top-K"

    if ax is None:
        fig, ax1 = plt.subplots(figsize=figsize, dpi=dpi)
    else:
        ax1 = ax
        fig = ax1.figure

    # Determine generations
    has_gen = "gen" in df.columns
    is_multi_run = has_gen and df["gen"].duplicated().any()

    # Pre-extract data and auto-std for all potential columns
    def _get_series_and_std(col_name: str):
        if col_name not in df.columns:
            return None, None
        if is_multi_run:
            grouped = df.groupby("gen", sort=True)
            vals = grouped[col_name].mean().to_numpy()
            std = grouped[col_name].std().fillna(0.0).to_numpy()
            return vals, std
        else:
            return df[col_name].to_numpy(dtype=float), None

    if is_multi_run:
        gens = df.groupby("gen", sort=True).mean().index.to_numpy()
    else:
        gens = df["gen"].to_numpy() if has_gen else np.arange(len(df))

    # Helper function to resolve variation (std / spread / custom values)
    def _resolve_var(
        explicit_var: Optional[Union[str, Sequence[float], np.ndarray, float]],
        auto_std: Optional[np.ndarray],
        current_col: str,
        fallback_col: Optional[str] = None
    ) -> Optional[np.ndarray]:
        if explicit_var is not None:
            if isinstance(explicit_var, str):
                if explicit_var in df.columns:
                    return df[explicit_var].to_numpy(dtype=float) * variation_scale
                warnings.warn(f"Variation column '{explicit_var}' not found in DataFrame.")
                return None
            elif isinstance(explicit_var, (int, float)):
                return np.full(len(gens), float(explicit_var)) * variation_scale
            else:
                arr = np.asarray(explicit_var, dtype=float)
                if len(arr) == len(gens):
                    return arr * variation_scale
                warnings.warn("Length of provided variation array does not match generations.")
                return None

        if auto_std is not None:
            return auto_std * variation_scale

        candidate_cols = [
            f"{current_col}_std",
            f"{current_col}_err",
            f"{current_col}_sem",
            f"std_{current_col}",
            "std_cnn" if "cnn" in current_col else "std_sim",
            "ru_cnn_std" if "cnn" in current_col else "ru_sim_std",
            "score_std" if "cnn" in current_col else "sim_std",
            "mean_cnn_std" if "cnn" in current_col else "mean_sim_std"
        ]
        for col_name in candidate_cols:
            if col_name in df.columns:
                return df[col_name].to_numpy(dtype=float) * variation_scale

        if fallback_col is not None and fallback_col in df.columns and fallback_col != current_col:
            spread = np.abs(df[current_col].to_numpy(dtype=float) - df[fallback_col].to_numpy(dtype=float))
            return spread * variation_scale

        return None

    def _safe_bounds(vals: np.ndarray, var: np.ndarray, clip_prob: bool = True):
        lower = vals - var
        upper = vals + var
        if clip_prob and np.all((vals >= 0.0) & (vals <= 1.0)):
            lower = np.clip(lower, 0.0, 1.0)
            upper = np.clip(upper, 0.0, 1.0)
        return lower, upper

    # Prepare secondary axis
    has_sim = any(c in df.columns for c in ("ru_sim", "mean_sim"))
    ax2 = ax1.twinx() if has_sim else None

    # Color palette
    color_topk_cnn, color_pop_cnn = "#2b5c8f", "#6baed6"
    color_topk_sim, color_pop_sim = "#27a770", "#74c476"

    # --- Mode: "both" ---
    if plot_mode == "both":
        # Left axis (CNN Score)
        if "ru_cnn" in df.columns:
            topk_vals, auto_topk_std = _get_series_and_std("ru_cnn")
            ax1.plot(gens, topk_vals, label=f"{k_tag} score", color=color_topk_cnn, linewidth=2.2)
            if show_variation:
                var = _resolve_var(cnn_std, auto_topk_std, "ru_cnn", fallback_col="mean_cnn")
                if var is not None:
                    lo, up = _safe_bounds(topk_vals, var)
                    ax1.fill_between(gens, lo, up, color=color_topk_cnn, alpha=variation_alpha)

        if "mean_cnn" in df.columns:
            pop_vals, auto_pop_std = _get_series_and_std("mean_cnn")
            ax1.plot(gens, pop_vals, label="Pop mean score", color=color_pop_cnn, linewidth=1.8, linestyle="--")
            if show_variation:
                var = _resolve_var(None, auto_pop_std, "mean_cnn")
                if var is not None:
                    lo, up = _safe_bounds(pop_vals, var)
                    ax1.fill_between(gens, lo, up, color=color_pop_cnn, alpha=variation_alpha * 0.7)

        ax1.set_ylabel(f"Model score ({k_tag} vs Pop)", color=color_topk_cnn, fontsize=11, fontweight="semibold")

        # Right axis (Similarity)
        if ax2 is not None:
            if "ru_sim" in df.columns:
                topk_sim_vals, auto_topk_sim_std = _get_series_and_std("ru_sim")
                ax2.plot(gens, topk_sim_vals, label=f"{k_tag} similarity", color=color_topk_sim, linewidth=2.2)
                if show_variation:
                    var = _resolve_var(sim_std, auto_topk_sim_std, "ru_sim", fallback_col="mean_sim")
                    if var is not None:
                        lo, up = _safe_bounds(topk_sim_vals, var)
                        ax2.fill_between(gens, lo, up, color=color_topk_sim, alpha=variation_alpha)

            if "mean_sim" in df.columns:
                pop_sim_vals, auto_pop_sim_std = _get_series_and_std("mean_sim")
                ax2.plot(gens, pop_sim_vals, label="Pop mean similarity", color=color_pop_sim, linewidth=1.8, linestyle="--")
                if show_variation:
                    var = _resolve_var(None, auto_pop_sim_std, "mean_sim")
                    if var is not None:
                        lo, up = _safe_bounds(pop_sim_vals, var)
                        ax2.fill_between(gens, lo, up, color=color_pop_sim, alpha=variation_alpha * 0.7)

            ax2.set_ylabel(f"Seq similarity ({k_tag} vs Pop)", color=color_topk_sim, fontsize=11, fontweight="semibold")

        default_title = f"BioGA-X evolution history ({k_tag} & Population)"
        if show_legend is None:
            show_legend = True

    # --- Mode: "population" / "all" ---
    elif plot_mode in ("population", "all", "mean"):
        score_col = "mean_cnn" if "mean_cnn" in df.columns else "ru_cnn"
        sim_col = "mean_sim" if "mean_sim" in df.columns else "ru_sim"

        score_vals, auto_score_std = _get_series_and_std(score_col)
        score_label = "Population model score"
        ax1.plot(gens, score_vals, label=score_label, color=color_topk_cnn, linewidth=2.2)

        if show_variation:
            var = _resolve_var(cnn_std, auto_score_std, score_col)
            if var is not None:
                lo, up = _safe_bounds(score_vals, var)
                ax1.fill_between(gens, lo, up, color=color_topk_cnn, alpha=variation_alpha)

        ax1.set_ylabel(score_label, color=color_topk_cnn, fontsize=11, fontweight="semibold")

        if ax2 is not None and sim_col in df.columns:
            sim_vals, auto_sim_std = _get_series_and_std(sim_col)
            sim_label = "Population seq similarity"
            ax2.plot(gens, sim_vals, label=sim_label, color=color_topk_sim, linewidth=2.2)

            if show_variation:
                var = _resolve_var(sim_std, auto_sim_std, sim_col)
                if var is not None:
                    lo, up = _safe_bounds(sim_vals, var)
                    ax2.fill_between(gens, lo, up, color=color_topk_sim, alpha=variation_alpha)

            ax2.set_ylabel(sim_label, color=color_topk_sim, fontsize=11, fontweight="semibold")

        default_title = "BioGA-X evolution history (Population convergence)"
        if show_legend is None:
            show_legend = False

    # --- Mode: "top_k" (Default) ---
    else:
        score_col = "ru_cnn" if "ru_cnn" in df.columns else "mean_cnn"
        sim_col = "ru_sim" if "ru_sim" in df.columns else "mean_sim"

        score_vals, auto_score_std = _get_series_and_std(score_col)
        score_label = f"{k_tag} model score"
        ax1.plot(gens, score_vals, label=score_label, color=color_topk_cnn, linewidth=2.2)

        if show_variation:
            var = _resolve_var(cnn_std, auto_score_std, score_col, fallback_col="mean_cnn" if score_col == "ru_cnn" else None)
            if var is not None:
                lo, up = _safe_bounds(score_vals, var)
                ax1.fill_between(gens, lo, up, color=color_topk_cnn, alpha=variation_alpha)

        ax1.set_ylabel(score_label, color=color_topk_cnn, fontsize=11, fontweight="semibold")

        if ax2 is not None and sim_col in df.columns:
            sim_vals, auto_sim_std = _get_series_and_std(sim_col)
            sim_label = f"{k_tag} seq similarity"
            ax2.plot(gens, sim_vals, label=sim_label, color=color_topk_sim, linewidth=2.2)

            if show_variation:
                var = _resolve_var(sim_std, auto_sim_std, sim_col, fallback_col="mean_sim" if sim_col == "ru_sim" else None)
                if var is not None:
                    lo, up = _safe_bounds(sim_vals, var)
                    ax2.fill_between(gens, lo, up, color=color_topk_sim, alpha=variation_alpha)

            ax2.set_ylabel(sim_label, color=color_topk_sim, fontsize=11, fontweight="semibold")

        default_title = f"BioGA-X evolution history ({k_tag} convergence)"
        if show_legend is None:
            show_legend = False

    # Shared axis formatting
    ax1.set_xlabel("Generation", fontsize=11)
    ax1.tick_params(axis="y", labelcolor=color_topk_cnn)
    ax1.grid(True, linestyle=":", alpha=0.5)

    if ax2 is not None:
        ax2.tick_params(axis="y", labelcolor=color_topk_sim)
        ax2.grid(False)

    if show_legend:
        handles1, labels1 = ax1.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels() if ax2 is not None else ([], [])
        ax1.legend(handles1 + handles2, labels1 + labels2, loc="best", framealpha=0.85)

    ax1.set_title(title or default_title, fontsize=12, pad=12)

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()

    return fig, ax1


def plot_pareto_scatter(
    target: Union[EvolutionResult, List, np.ndarray],
    config: Optional[BioGAXConfig] = None,
    top_k: Optional[int] = None,
    w: Optional[float] = None,
    title: Optional[str] = None,
    xlabel: str = "Similarity (Needleman–Wunsch)",
    ylabel: str = "Model score (Target probability)",
    pop_color: str = "#2b5c8f",
    topk_color: str = "#e76f51",
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (7.0, 6.0),
    dpi: int = 300,
    save_path: Optional[str] = None,
    show: bool = False,
    **kwargs
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot Pareto front scatter plot for the final population, highlighting the Top-K right-upper individuals.

    Args:
        target (Union[EvolutionResult, List, np.ndarray]): EvolutionResult object, list of DEAP individuals (final_pop),
            or a numpy array of fitness values of shape (N, 2).
        config (BioGAXConfig, optional): Configuration object to retrieve default top_k.
        top_k (int, optional): Number of top right-upper individuals to highlight.
        w (float): Weight for combined score: w * CNN + (1 - w) * Similarity (default: 0.5).
        title (str, optional): Custom plot title.
        xlabel (str): Label for the horizontal axis (Similarity).
        ylabel (str): Label for the vertical axis (CNN/Model Score).
        pop_color (str): Scatter color for the general population points.
        topk_color (str): Scatter color for the Top-K highlighted points.
        ax (matplotlib.axes.Axes, optional): Matplotlib axes to render on.
        figsize (Tuple[float, float]): Canvas size (width, height).
        dpi (int): Image resolution.
        save_path (str, optional): Filepath to save the plot.
        show (bool): Whether to immediately display the figure via plt.show().
        **kwargs: Legacy parameter aliases (e.g. final_pop, k).

    Returns:
        Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: (fig, ax)
    """
    # 0. Legacy argument compatibility
    if "final_pop" in kwargs and target is None:
        target = kwargs["final_pop"]

    # Extract fitness array of shape (N, 2)
    if isinstance(target, EvolutionResult):
        if target.final_fitness is not None:
            fits = np.asarray(target.final_fitness, dtype=float)
        elif target.final_pop is not None:
            fits = np.array([ind.fitness.values for ind in target.final_pop], dtype=float)
        else:
            raise ValueError(
                "The provided EvolutionResult does not contain fitness data. "
                "Ensure engine.evolve() populated final_fitness or pass final_pop/fits directly."
            )
    elif isinstance(target, (list, tuple)):
        if len(target) > 0 and hasattr(target[0], "fitness"):
            fits = np.array([ind.fitness.values for ind in target], dtype=float)
        else:
            fits = np.asarray(target, dtype=float)
    elif isinstance(target, np.ndarray):
        fits = target
    else:
        raise ValueError(
            "`target` must be an EvolutionResult, a list of DEAP individuals (final_pop), or a (N, 2) array of fitness values."
        )

    if fits.ndim != 2 or fits.shape[1] < 2:
        raise ValueError(f"Fitness array must have shape (N, 2), got shape {fits.shape}")

    cnn_scores = fits[:, 0]
    sim_scores = fits[:, 1]

    # Determine Top-K count
    k = top_k or kwargs.get("k") or (config.top_k if config is not None and hasattr(config, "top_k") else 20)
    k = min(int(k), len(fits))

    # Determine weight w for Top-K scoring (defaults to config.normalized_weights[0] or 0.5)
    if w is None:
        if config is not None and hasattr(config, "normalized_weights"):
            w = config.normalized_weights[0]
        else:
            w = 0.5

    # Calculate Top-K Right-Upper selection indices: w * CNN + (1 - w) * Sim
    scores = w * cnn_scores + (1.0 - w) * sim_scores
    topk_idx = np.argsort(scores)[-k:]

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    else:
        fig = ax.figure

    # Scatter plot of the entire population
    ax.scatter(
        sim_scores,
        cnn_scores,
        s=45,
        c=pop_color,
        alpha=0.6,
        edgecolor="black",
        linewidth=0.6,
        label="Population"
    )

    # Highlight Top-K Right-Upper representative points
    ax.scatter(
        sim_scores[topk_idx],
        cnn_scores[topk_idx],
        s=55,
        c=topk_color,
        alpha=0.9,
        edgecolor="black",
        linewidth=0.8,
        label=f"Top-{k} right-upper"
    )

    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    main_title = title or "Pareto scatter plot"
    ax.set_title(main_title, fontsize=12, pad=12)
    ax.legend(frameon=True, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.3)

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()

    return fig, ax



def plot_motif_trajectory(
    history: Union[EvolutionResult, pd.DataFrame],
    config: Optional[BioGAXConfig] = None,
    motif: Optional[str] = None,
    metric: str = "rate",
    as_percentage: bool = True,
    title: Optional[str] = None,
    color: str = "#e76f51",
    count_color: str = "#2b5c8f",
    marker: str = "o",
    markersize: float = 5.0,
    fill_area: bool = True,
    fill_alpha: float = 0.15,
    show_legend: bool = True,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (8.0, 4.5),
    dpi: int = 300,
    save_path: Optional[str] = None,
    show: bool = False,
    **kwargs
) -> Tuple[plt.Figure, Union[plt.Axes, Tuple[plt.Axes, plt.Axes]]]:
    """
    Plot the evolution trajectory of target motif presence rate and/or average count across generations.

    Args:
        history (Union[EvolutionResult, pd.DataFrame]): EvolutionResult object or history DataFrame.
        config (BioGAXConfig, optional): Configuration object to infer target_motif.
        motif (str, optional): Target motif sequence for labeling. If None, inferred from config.
        metric (str): What metric to plot. Options:
            - "rate" (or "presence"): Proportion / percentage of sequences containing the motif (default).
            - "count" (or "avg_count"): Average copy number of the motif per sequence.
            - "both": Dual-axis plot displaying Presence Rate on the left and Average Count on the right.
        as_percentage (bool): Whether to scale the presence rate y-axis to percentages (0~100%). Defaults to True.
        title (str, optional): Custom plot title.
        color (str): Line and marker color for presence rate (default: "#e76f51" coral).
        count_color (str): Line and marker color for average count (default: "#2b5c8f" blue).
        marker (str): Matplotlib marker style (default: "o").
        markersize (float): Marker size (default: 5.0).
        fill_area (bool): Whether to render a shaded area/variation under the trajectory (default: True).
        fill_alpha (float): Transparency of the shaded area (default: 0.15).
        show_legend (bool): Whether to display the legend (default: True).
        ax (matplotlib.axes.Axes, optional): Matplotlib axes to render on.
        figsize (Tuple[float, float]): Canvas size (width, height).
        dpi (int): Image resolution.
        save_path (str, optional): Filepath to save the plot.
        show (bool): Whether to immediately display the figure via plt.show().

    Returns:
        Tuple[plt.Figure, Union[plt.Axes, Tuple[plt.Axes, plt.Axes]]]: (fig, ax) or (fig, (ax1, ax2))
    """
    if isinstance(history, EvolutionResult):
        df = history.history_df.copy()
    elif isinstance(history, pd.DataFrame):
        df = history.copy()
    else:
        raise ValueError("`history` must be an EvolutionResult object or pd.DataFrame.")

    chosen_metric = metric.lower().strip()
    if chosen_metric not in ("rate", "presence", "percentage", "count", "avg_count", "mean_count", "both"):
        warnings.warn(f"Unknown metric '{metric}', defaulting to 'rate'.")
        chosen_metric = "rate"

    if chosen_metric in ("rate", "presence", "percentage") and "motif_rate" not in df.columns:
        raise ValueError("Column 'motif_rate' not found in history. Ensure `target_motif` was configured in BioGAXConfig.")
    if chosen_metric in ("count", "avg_count", "mean_count") and "motif_avg_count" not in df.columns:
        raise ValueError("Column 'motif_avg_count' not found in history. Ensure `target_motif` was configured in BioGAXConfig.")
    if chosen_metric == "both" and ("motif_rate" not in df.columns or "motif_avg_count" not in df.columns):
        if "motif_rate" in df.columns:
            warnings.warn("Column 'motif_avg_count' not found, falling back to metric='rate'.")
            chosen_metric = "rate"
        else:
            raise ValueError("Motif columns not found in history. Ensure `target_motif` was configured in BioGAXConfig.")

    resolved_motif = motif or (config.target_motif if config is not None and hasattr(config, "target_motif") else None)

    if ax is None:
        fig, ax1 = plt.subplots(figsize=figsize, dpi=dpi)
    else:
        ax1 = ax
        fig = ax1.figure

    has_gen = "gen" in df.columns
    is_multi_run = has_gen and df["gen"].duplicated().any()

    if is_multi_run:
        grouped = df.groupby("gen", sort=True)
        gens = grouped.mean().index.to_numpy()
        rate_vals = grouped["motif_rate"].mean().to_numpy() if "motif_rate" in df.columns else None
        rate_std = grouped["motif_rate"].std().fillna(0.0).to_numpy() if "motif_rate" in df.columns else None
        count_vals = grouped["motif_avg_count"].mean().to_numpy() if "motif_avg_count" in df.columns else None
        count_std = grouped["motif_avg_count"].std().fillna(0.0).to_numpy() if "motif_avg_count" in df.columns else None
    else:
        gens = df["gen"].to_numpy() if has_gen else np.arange(len(df))
        rate_vals = df["motif_rate"].to_numpy(dtype=float) if "motif_rate" in df.columns else None
        rate_std = None
        count_vals = df["motif_avg_count"].to_numpy(dtype=float) if "motif_avg_count" in df.columns else None
        count_std = df["motif_std_count"].to_numpy(dtype=float) if "motif_std_count" in df.columns else None

    # --- Mode 1: Dual-Axis "both" ---
    if chosen_metric == "both":
        ax2 = ax1.twinx()
        scale = 100.0 if as_percentage else 1.0
        y_rates = rate_vals * scale

        line1 = ax1.plot(
            gens, y_rates, color=color, linewidth=2.2, marker=marker, markersize=markersize,
            label=f"Motif '{resolved_motif}' rate (%)" if resolved_motif else "Presence rate (%)"
        )
        if fill_area:
            ax1.fill_between(gens, 0, y_rates, color=color, alpha=fill_alpha)

        ax1.set_xlabel("Generation", fontsize=11)
        ax1.set_ylabel("Motif Presence Rate (%)" if as_percentage else "Motif Presence Rate", fontsize=11, fontweight="semibold", color=color)
        ax1.tick_params(axis="y", labelcolor=color)
        if as_percentage:
            ax1.set_ylim(-2.0, 105.0)
            ax1.yaxis.set_major_formatter(mtick.PercentFormatter(100.0))
        else:
            ax1.set_ylim(-0.02, 1.05)

        # Right axis: Avg Count
        line2 = ax2.plot(
            gens, count_vals, color=count_color, linewidth=2.2, marker="s", markersize=markersize, linestyle="--",
            label=f"Motif '{resolved_motif}' avg count" if resolved_motif else "Avg count (copies/seq)"
        )
        if fill_area and count_std is not None:
            ax2.fill_between(gens, np.maximum(0, count_vals - count_std), count_vals + count_std, color=count_color, alpha=fill_alpha * 0.8)

        ax2.set_ylabel("Avg Motif Count (copies/seq)", fontsize=11, fontweight="semibold", color=count_color)
        ax2.tick_params(axis="y", labelcolor=count_color)
        max_c = np.max(count_vals + (count_std if count_std is not None else 0)) if len(count_vals) > 0 else 1.0
        ax2.set_ylim(0, max(1.5, max_c * 1.25))

        if len(gens) <= 25 and np.all(np.equal(np.mod(gens, 1), 0)):
            ax1.set_xticks(gens.astype(int))

        ax1.grid(True, linestyle=":", alpha=0.5)
        ax2.grid(False)

        if show_legend:
            all_lines = line1 + line2
            all_labels = [l.get_label() for l in all_lines]
            ax1.legend(all_lines, all_labels, loc="upper left", framealpha=0.88)

        default_title = f"BioGA-X Motif Evolution: '{resolved_motif}' (Rate & Avg Count)" if resolved_motif else "BioGA-X Motif Evolution Trajectory"
        ax1.set_title(title or default_title, fontsize=12, pad=12)

        if save_path is not None:
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        if show:
            plt.show()
        return fig, (ax1, ax2)

    # --- Mode 2: "count" (Average count only) ---
    elif chosen_metric in ("count", "avg_count", "mean_count"):
        label = f"Motif '{resolved_motif}' avg count" if resolved_motif else "Average motif count"
        ax1.plot(gens, count_vals, label=label, color=count_color, linewidth=2.2, marker=marker, markersize=markersize)

        if fill_area and count_std is not None:
            lo = np.maximum(0, count_vals - count_std)
            up = count_vals + count_std
            ax1.fill_between(gens, lo, up, color=count_color, alpha=fill_alpha * 1.5)
        elif fill_area:
            ax1.fill_between(gens, 0, count_vals, color=count_color, alpha=fill_alpha)

        ax1.set_xlabel("Generation", fontsize=11)
        ax1.set_ylabel("Average Motif Count (copies/seq)", fontsize=11, fontweight="semibold", color=count_color)
        ax1.tick_params(axis="y", labelcolor=count_color)
        max_c = np.max(count_vals + (count_std if count_std is not None else 0)) if len(count_vals) > 0 else 1.0
        ax1.set_ylim(0, max(1.5, max_c * 1.25))

        if len(gens) <= 25 and np.all(np.equal(np.mod(gens, 1), 0)):
            ax1.set_xticks(gens.astype(int))

        ax1.grid(True, linestyle=":", alpha=0.5)
        if show_legend:
            ax1.legend(loc="upper left", framealpha=0.85)

        default_title = f"BioGA-X Motif Average Count: '{resolved_motif}'" if resolved_motif else "BioGA-X Motif Average Count Trajectory"
        ax1.set_title(title or default_title, fontsize=12, pad=12)

        if save_path is not None:
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        if show:
            plt.show()
        return fig, ax1

    # --- Mode 3: "rate" (Presence rate only, Default) ---
    else:
        scale = 100.0 if as_percentage else 1.0
        y_vals = rate_vals * scale

        label = f"Motif '{resolved_motif}' rate" if resolved_motif else "Motif presence rate"
        ax1.plot(gens, y_vals, label=label, color=color, linewidth=2.2, marker=marker, markersize=markersize)

        if is_multi_run and rate_std is not None:
            y_std = rate_std * scale
            lo = np.clip(y_vals - y_std, 0.0, 100.0 if as_percentage else 1.0)
            up = np.clip(y_vals + y_std, 0.0, 100.0 if as_percentage else 1.0)
            ax1.fill_between(gens, lo, up, color=color, alpha=fill_alpha * 1.5)
        elif fill_area:
            ax1.fill_between(gens, 0, y_vals, color=color, alpha=fill_alpha)

        ax1.set_xlabel("Generation", fontsize=11)
        ylabel = "Motif Presence Rate (%)" if as_percentage else "Motif Presence Rate"
        ax1.set_ylabel(ylabel, fontsize=11, fontweight="semibold", color=color)
        ax1.tick_params(axis="y", labelcolor=color)

        if as_percentage:
            ax1.set_ylim(-2.0, 105.0)
            ax1.yaxis.set_major_formatter(mtick.PercentFormatter(100.0))
        else:
            ax1.set_ylim(-0.02, 1.05)

        if len(gens) <= 25 and np.all(np.equal(np.mod(gens, 1), 0)):
            ax1.set_xticks(gens.astype(int))

        ax1.grid(True, linestyle=":", alpha=0.5)
        if show_legend:
            ax1.legend(loc="best", framealpha=0.85)

        default_title = f"BioGA-X Motif Trajectory: '{resolved_motif}'" if resolved_motif else "BioGA-X Motif Evolution Trajectory"
        ax1.set_title(title or default_title, fontsize=12, pad=12)

        if save_path is not None:
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        if show:
            plt.show()
        return fig, ax1


def plot_motif_distribution(
    target: Union[EvolutionResult, List[str]],
    motif: Optional[str] = None,
    config: Optional[BioGAXConfig] = None,
    zoom_hotspot: bool = True,
    window: Optional[Tuple[int, int]] = None,
    flank_size: int = 35,
    max_hotspots: int = 5,
    min_rate: float = 0.01,
    title: Optional[str] = None,
    color: str = "#e76f51",
    highlight_color: str = "#2b5c8f",
    figsize: Optional[Tuple[float, float]] = None,
    dpi: int = 300,
    save_path: Optional[str] = None,
    show: bool = False,
    **kwargs
) -> Tuple[plt.Figure, Union[plt.Axes, Tuple[plt.Axes, plt.Axes]]]:
    """
    Visualize the positional distribution of the target motif across the generated sequence population.

    Specifically designed for long sequences (e.g. 500 ~ 5000+ bp):
    - Global Track (Upper Panel): Displays the entire sequence landscape, marking hotspot occurrence peaks with callouts.
    - Zoomed ROI (Lower Panel): Automatically magnifies the primary hotspot (or user-defined window) to show exact flanking coordinates.

    Args:
        target (Union[EvolutionResult, List[str]]): EvolutionResult object or a list of sequence strings.
        motif (str, optional): Target motif sequence. Inferred from `config.target_motif` if None.
        config (BioGAXConfig, optional): Configuration object to infer `target_motif`.
        zoom_hotspot (bool): Whether to automatically render a zoomed-in focus panel for the primary hotspot on long sequences (default: True).
        window (Tuple[int, int], optional): Custom coordinate slice (start_idx, end_idx) for the zoomed ROI panel.
        flank_size (int): Flanking window padding (in bp) around the primary hotspot when zooming (default: 35).
        max_hotspots (int): Maximum number of top hotspot peaks to annotate with callouts (default: 5).
        min_rate (float): Minimum presence rate (0.0 ~ 1.0 or percentage) required to be treated as a hotspot (default: 0.01).
        title (str, optional): Custom title for the global overview track.
        color (str): Bar and badge theme color (default: "#e76f51" coral).
        highlight_color (str): Zoom bounding box and accent highlight color (default: "#2b5c8f" blue).
        figsize (Tuple[float, float], optional): Custom canvas dimensions (width, height).
        dpi (int): Output image resolution.
        save_path (str, optional): Filepath to save the plot figure.
        show (bool): Whether to immediately display the figure via plt.show().

    Returns:
        Tuple[plt.Figure, Union[plt.Axes, Tuple[plt.Axes, plt.Axes]]]: (fig, ax) or (fig, (ax_main, ax_zoom))
    """
    import matplotlib.patches as patches

    if isinstance(target, EvolutionResult):
        sequences = target.final_population
    elif isinstance(target, (list, tuple)):
        sequences = list(target)
    else:
        raise ValueError("`target` must be an EvolutionResult object or a list of sequence strings.")

    if not sequences:
        raise ValueError("Input `sequences` is empty.")

    resolved_motif = motif or (config.target_motif if config is not None and hasattr(config, "target_motif") else None)
    if not resolved_motif:
        raise ValueError("`motif` must be specified or provided via `config.target_motif`.")
    resolved_motif = resolved_motif.strip().upper()
    k = len(resolved_motif)

    L = max(len(s) for s in sequences)
    num_seqs = len(sequences)
    counts = np.zeros(max(1, L - k + 1), dtype=float)

    # Determine whether to match with IUPAC nucleotide codes or exact literal residues
    is_nucleotide_motif = False
    if config is not None and hasattr(config, "seq_type"):
        is_nucleotide_motif = config.seq_type in (SequenceType.DNA, SequenceType.RNA)
    else:
        nuc_bases = set("ACGTUN")
        iupac_chars = set(IUPAC_DNA.keys()) | {"U"}
        if all(set(s.upper()).issubset(nuc_bases) for s in sequences) and set(resolved_motif).issubset(iupac_chars):
            is_nucleotide_motif = True

    if is_nucleotide_motif:
        pattern_str = "".join(
            f"[{''.join(IUPAC_DNA[c.replace('U', 'T')])}]"
            if len(IUPAC_DNA[c.replace('U', 'T')]) > 1
            else IUPAC_DNA[c.replace('U', 'T')][0]
            for c in resolved_motif
        )
        lookahead_re = re.compile(f"(?=({pattern_str}))")
    else:
        lookahead_re = re.compile(f"(?=({re.escape(resolved_motif)}))")

    for s in sequences:
        s_norm = s.upper().replace("U", "T") if is_nucleotide_motif else s.upper()
        for m in lookahead_re.finditer(s_norm):
            idx = m.start()
            if idx < len(counts):
                counts[idx] += 1

    rates = (counts / num_seqs) * 100.0
    cutoff = min_rate * 100.0 if min_rate < 1.0 else min_rate
    hotspot_indices = np.where(rates >= cutoff)[0]

    if len(hotspot_indices) > 0:
        sorted_indices = hotspot_indices[np.argsort(-rates[hotspot_indices])][:max_hotspots]
        top_hotspot_idx = sorted_indices[0]
    else:
        sorted_indices = []
        top_hotspot_idx = None

    # Determine if dual-panel zoom is beneficial
    should_zoom = (window is not None) or (zoom_hotspot and L > 120 and top_hotspot_idx is not None)

    if should_zoom:
        default_figsize = (11.0, 6.5) if figsize is None else figsize
        fig, (ax_main, ax_zoom) = plt.subplots(
            2, 1, figsize=default_figsize, dpi=dpi, gridspec_kw={"height_ratios": [1.15, 1.0]}
        )
    else:
        default_figsize = (10.0, 4.2) if figsize is None else figsize
        fig, ax_main = plt.subplots(figsize=default_figsize, dpi=dpi)
        ax_zoom = None

    positions = np.arange(len(rates))
    bar_width = max(1.0, float(k))

    # --- 1. Global Overview Track ---
    ax_main.bar(
        positions + bar_width / 2.0,
        rates,
        width=bar_width,
        color=color,
        alpha=0.85,
        edgecolor="#b23b20",
        linewidth=0.9,
        label=f"Motif '{resolved_motif}' (len={k})"
    )

    # Peak annotations on main track
    for idx in sorted_indices:
        r = rates[idx]
        ax_main.annotate(
            f"Pos {idx} ({r:.1f}%)\n[{idx}:{idx+k}]",
            xy=(idx + bar_width / 2.0, r),
            xytext=(idx + bar_width / 2.0, min(108.0, r + 10.0)),
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff3e0", edgecolor=color, alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#b23b20", lw=1.1)
        )

    ax_main.set_xlim(-L * 0.015, L + L * 0.015)
    ax_main.set_ylim(0, 118)
    ax_main.yaxis.set_major_formatter(mtick.PercentFormatter(100.0))
    ax_main.set_xlabel("Global Sequence Position (bp)", fontsize=10.5)
    ax_main.set_ylabel("Presence Rate (%)", fontsize=10.5, fontweight="semibold")
    ax_main.grid(True, linestyle=":", alpha=0.5)
    main_title = title or f"Global Motif Distribution: '{resolved_motif}' across Population (N={num_seqs}, Length={L} bp)"
    ax_main.set_title(main_title, fontsize=12, pad=10)
    ax_main.legend(framealpha=0.85)

    # --- 2. Zoomed ROI Panel ---
    if should_zoom and ax_zoom is not None:
        if window is not None:
            z_start, z_end = window
        else:
            z_start = max(0, top_hotspot_idx - flank_size)
            z_end = min(L, top_hotspot_idx + k + flank_size)

        # Highlight zoom bounding box on the main overview track
        roi_rect = patches.Rectangle(
            (z_start, 0),
            z_end - z_start,
            110,
            linewidth=1.4,
            edgecolor=highlight_color,
            facecolor=highlight_color,
            alpha=0.12,
            linestyle="--"
        )
        ax_main.add_patch(roi_rect)

        # Render zoomed region
        z_len = z_end - z_start
        z_counts = counts[z_start:min(len(counts), z_end)]
        z_rates = rates[z_start:min(len(rates), z_end)]
        z_positions = np.arange(z_start, z_start + len(z_rates))

        ax_zoom.bar(
            z_positions + 0.5,
            z_rates,
            width=1.0,
            color=color,
            alpha=0.9,
            edgecolor="#b23b20",
            linewidth=0.8
        )

        # Highlight the exact motif span
        if top_hotspot_idx is not None and z_start <= top_hotspot_idx <= z_end:
            motif_box = patches.Rectangle(
                (top_hotspot_idx, 0),
                k,
                max(5.0, rates[top_hotspot_idx]),
                linewidth=1.6,
                edgecolor=highlight_color,
                facecolor="none",
                linestyle="-"
            )
            ax_zoom.add_patch(motif_box)
            ax_zoom.text(
                top_hotspot_idx + k / 2.0,
                min(110.0, rates[top_hotspot_idx] + 6.0),
                f"Primary Hotspot [{top_hotspot_idx}:{top_hotspot_idx+k}] = {resolved_motif}",
                ha="center",
                fontsize=9.5,
                fontweight="bold",
                color=highlight_color,
                bbox=dict(boxstyle="square,pad=0.2", facecolor="#eef5fb", edgecolor=highlight_color, alpha=0.9)
            )

        ax_zoom.set_xlim(z_start - 0.5, z_end + 0.5)
        ax_zoom.set_ylim(0, 118)
        ax_zoom.yaxis.set_major_formatter(mtick.PercentFormatter(100.0))
        ax_zoom.set_xlabel(f"Zoomed Region around Hotspot ({z_start} ~ {z_end} bp | {z_len} bp window)", fontsize=10.5)
        ax_zoom.set_ylabel("Presence Rate (%)", fontsize=10.5, fontweight="semibold")
        ax_zoom.grid(True, linestyle=":", alpha=0.5)

    if should_zoom:
        plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()

    return fig, (ax_main, ax_zoom) if should_zoom else ax_main


plot_motif_positions = plot_motif_distribution
plot_final_pareto_scatter = plot_pareto_scatter
