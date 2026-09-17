# biogax.EvolutionResult

<div class="signature-box">
<b>@dataclass class biogax.EvolutionResult</b>(<i>best_sequence</i>, <i>best_score</i>, <i>history_df</i>, <i>pareto_front</i>, <i>final_population</i>, <i>final_fitness=None</i>, <i>final_pop=None</i>, <i>best_sim_score=None</i>)
</div>

Container dataclass storing directed evolution results, best evolved sequences, and generation-by-generation trajectory metrics.

---

## Attributes

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `best_sequence` | `str` | Evolved sequence achieving the highest weighted composite score ($w_{\text{cnn}} \cdot \text{Score} + w_{\text{sim}} \cdot \text{Sim}$). |
| `best_score` | `float` | Target deep learning model prediction score of `best_sequence`. |
| `best_sim_score` | `Optional[float]` | Sequence similarity score (Needleman–Wunsch) of `best_sequence` relative to the starting seed. |
| `history_df` | `pandas.DataFrame` | Trajectory DataFrame with columns `['gen', 'mean_cnn', 'mean_sim', 'ru_cnn', 'ru_sim']`. |
| `pareto_front` | `List[str]` | Non-dominated Pareto-optimal sequences. |
| `final_population` | `List[str]` | Complete candidate sequence list from the final generation. |
| `final_fitness` | `Optional[np.ndarray]` | Array of shape `(N, 2)` storing `[model_score, seq_similarity]` for the final population. |
| `final_pop` | `Optional[List]` | Complete list of DEAP individuals from the final generation. |
