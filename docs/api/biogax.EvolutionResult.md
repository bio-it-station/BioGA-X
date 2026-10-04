# biogax.EvolutionResult

<div class="signature-box">
<b>@dataclass class biogax.EvolutionResult</b>(<i>best_sequence</i>, <i>best_score</i>, <i>history_df</i>, <i>pareto_front</i>, <i>final_population</i>, <i>final_fitness=None</i>, <i>final_pop=None</i>, <i>best_sim_score=None</i>)
</div>

Container dataclass storing directed evolution results, best evolved sequence candidates, generation-by-generation trajectory metrics, and final Pareto front populations.

---

## Attributes

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `best_sequence` | `str` | Evolved sequence achieving the highest weighted composite score ($w_{\text{cnn}} \cdot \text{Score} + w_{\text{sim}} \cdot \text{Sim}$). |
| `best_score` | `float` | Target deep learning model prediction score of `best_sequence`. |
| `best_sim_score` | `Optional[float]` | Sequence similarity score (Needleman–Wunsch) of `best_sequence` relative to the starting seed. |
| `history_df` | `pandas.DataFrame` | Trajectory DataFrame logging generation-by-generation statistics (from Gen 0). |
| `pareto_front` | `List[str]` | Non-dominated Pareto-optimal sequences from the final generation. |
| `final_population` | `List[str]` | Complete candidate sequence list from the final generation. |
| `final_fitness` | `Optional[np.ndarray]` | Array of shape `(N, 2)` storing `[model_score, seq_similarity]` for the final population. |
| `final_pop` | `Optional[List]` | Complete list of DEAP individuals from the final generation. |

---

## `history_df` Schema & Columns

The `history_df` DataFrame contains the complete convergence and population distribution history across all generations:

| Column | Description |
| :--- | :--- |
| `gen` | Generation number (`0` corresponds to the initial population). |
| `mean_cnn` | Population-wide mean target model prediction score. |
| `std_cnn` | Standard deviation of model scores across the entire population. |
| `mean_sim` | Population-wide mean Needleman–Wunsch sequence similarity to seed. |
| `std_sim` | Standard deviation of sequence similarities across the entire population. |
| `ru_cnn` | Top-K right-upper elite candidates mean model score. |
| `ru_cnn_std` | Standard deviation of model scores among Top-K elite candidates. |
| `ru_sim` | Top-K right-upper elite candidates mean sequence similarity. |
| `ru_sim_std` | Standard deviation of sequence similarities among Top-K elite candidates. |
| `motif_rate` | *(Present if `target_motif` configured)* Proportion ($0.0 \sim 1.0$) of individuals containing the target motif. |
| `motif_avg_count`| *(Present if `target_motif` configured)* Average motif copy number per sequence in the population. |
| `motif_std_count`| *(Present if `target_motif` configured)* Standard deviation of motif copy numbers. |

---

## Example

```python
# Inspect optimization summary
print(f"Best Sequence  : {result.best_sequence}")
print(f"Best Score     : {result.best_score:.4f}")
print(f"Best Similarity: {result.best_sim_score:.4f}")

# Access convergence history
print(result.history_df.head())
#   gen  mean_cnn   std_cnn  mean_sim   std_sim    ru_cnn  ru_cnn_std    ru_sim  ru_sim_std
# 0   0  0.000300  0.000100  0.997900  0.001200  0.000300    0.000100  0.999000    0.000400
# 1   1  0.001200  0.000400  0.996100  0.001500  0.001800    0.000300  0.998200    0.000500
```
