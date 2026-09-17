"""
BioGA-X Visualization Module
Provides high-flexibility visualization tools for GA evolution results (EvolutionResult)
and generated sequence populations.
"""

import warnings
from typing import List, Optional, Tuple, Union

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import pandas as pd

from .config import BioGAXConfig, SequenceType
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
        if all(c in "ACGTU" for c in unique_chars):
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
    top_k: Optional[int] = None,
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
    figsize: Tuple[float, float] = (8.0, 4.5),
    dpi: int = 300,
    save_path: Optional[str] = None,
    show: bool = False
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot GA generation-wise evolution convergence trajectory for Top-K individuals.
    Plots Top-K Target Score on the primary (left) axis and Top-K Sequence Similarity
    on the secondary (right) axis.

    Args:
        history (Union[EvolutionResult, pd.DataFrame]): EvolutionResult object or history DataFrame.
        config (BioGAXConfig, optional): Configuration object to retrieve top_k.
        top_k (int, optional): The Top-K threshold to annotate and label.
        title (str, optional): Custom plot title.
        ax (matplotlib.axes.Axes, optional): Matplotlib axes to render on.
        figsize (Tuple[float, float]): Canvas size (width, height).
        dpi (int): Image resolution.
        save_path (str, optional): Filepath to save the plot.
        show (bool): Whether to immediately display the figure via plt.show().

    Returns:
        Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: (fig, ax1)
    """
    if isinstance(history, EvolutionResult):
        df = history.history_df
    elif isinstance(history, pd.DataFrame):
        df = history
    else:
        raise ValueError("`history` must be an EvolutionResult object or pd.DataFrame.")

    # Determine Top-K value for annotation
    k = top_k or (config.top_k if config is not None and hasattr(config, "top_k") else 20)

    if ax is None:
        fig, ax1 = plt.subplots(figsize=figsize, dpi=dpi)
    else:
        ax1 = ax
        fig = ax1.figure

    gens = df["gen"] if "gen" in df.columns else range(len(df))

    # Primary axis (Left): Target Score (using Top-K ru_cnn, fallback to mean_cnn)
    color_cnn = "#2b5c8f"
    score_col = "ru_cnn" if "ru_cnn" in df.columns else "mean_cnn"
    ax1.plot(gens, df[score_col], label=f"Top-{k} model score", color=color_cnn, linewidth=2.2)
    ax1.set_xlabel("Generation", fontsize=11)
    ax1.set_ylabel(f"Top-{k} model score", color=color_cnn, fontsize=11, fontweight="semibold")
    ax1.tick_params(axis="y", labelcolor=color_cnn)
    ax1.grid(True, linestyle=":", alpha=0.5)

    # Secondary axis (Right): Sequence Similarity (using Top-K ru_sim, fallback to mean_sim)
    sim_col = "ru_sim" if "ru_sim" in df.columns else ("mean_sim" if "mean_sim" in df.columns else None)
    if sim_col is not None:
        ax2 = ax1.twinx()
        color_sim = "#27a770"
        ax2.plot(gens, df[sim_col], label=f"Top-{k} seq similarity", color=color_sim, linewidth=2.2)
        ax2.set_ylabel(f"Top-{k} seq similarity", color=color_sim, fontsize=11, fontweight="semibold")
        ax2.tick_params(axis="y", labelcolor=color_sim)
        ax2.grid(False)

    main_title = title or f"BioGA-X evolution history (Top-{k} convergence)"
    ax1.set_title(main_title, fontsize=12, pad=12)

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
