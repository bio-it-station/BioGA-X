import os
import random
import multiprocessing as mp
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from deap import base, creator, tools
from Bio import Align
from dataclasses import dataclass

from .config import BioGAXConfig, SequenceType
from .models import BaseModelWrapper
from .operators import (
    BaseCrossover, BaseMutator,
    StandardTwoPointCrossover, StandardMutator,
    XAIGuidedCrossover, XAIGuidedMutator,
    InFrameCrossover, SynonymousMutator,
    BackgroundMutations, resolve_cds_boundaries,
    BiochemicalMotifAttractor
)


def _make_nw_aligner() -> Align.PairwiseAligner:
    aligner = Align.PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 1.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    return aligner


_WORKER_ALIGNER: Optional[Align.PairwiseAligner] = None


def _init_nw_worker():
    global _WORKER_ALIGNER
    _WORKER_ALIGNER = _make_nw_aligner()


def _nw_worker_task(args: Tuple[str, str]) -> float:
    seq, ref = args
    global _WORKER_ALIGNER
    if _WORKER_ALIGNER is None:
        _WORKER_ALIGNER = _make_nw_aligner()
    best_alignment = _WORKER_ALIGNER.align(seq, ref)[0]
    aln_len = best_alignment.shape[1]
    return (best_alignment.counts().identities / aln_len) if aln_len > 0 else 0.0


@dataclass
class EvolutionResult:
    """Data structure storing the final evolution results."""
    best_sequence: str
    best_score: float
    history_df: pd.DataFrame
    pareto_front: List[str]
    final_population: List[str]
    final_fitness: Optional[np.ndarray] = None
    final_pop: Optional[List] = None
    best_sim_score: Optional[float] = None


class EvolutionEngine:
    """
    Core evolution engine of BioGA-X.
    Encapsulates underlying DEAP logic, manages GA generational loops, and provides early stopping and logging.
    """
    def __init__(self, 
                 config: BioGAXConfig, 
                 model: BaseModelWrapper,
                 crossover_strategy: BaseCrossover = None,
                 mutation_strategy: BaseMutator = None):
        self.config = config
        self.model = model
        
        # Check whether RNA synonymous evolution mode is active
        self.is_rna_syn = (
            config.seq_type == SequenceType.RNA 
            and config.is_synonymous 
            and config.cds_start is not None
        )

        # Setup crossover and mutation operators
        if self.is_rna_syn:
            self.crossover = crossover_strategy or InFrameCrossover(
                align_mode=config.align_mode,
                cds_start=config.cds_start,
                cds_end=config.cds_end,
                has_stop_codon=config.has_stop_codon,
            )
            self.mutator = mutation_strategy or SynonymousMutator(
                indpb=config.base_mut_prob,
                cds_start=config.cds_start,
                cds_end=config.cds_end,
                has_stop_codon=config.has_stop_codon,
            )
        else:
            self.crossover = crossover_strategy or XAIGuidedCrossover(align_mode=config.align_mode)
            self.mutator = mutation_strategy or XAIGuidedMutator(base_prob=config.base_mut_prob)
        
        # Setup motif attractor and protection operator if configured
        if config.target_motif:
            self.motif_attractor = BiochemicalMotifAttractor(
                target_motif=config.target_motif,
                seq_type=config.seq_type.value if hasattr(config.seq_type, 'value') else str(config.seq_type),
                threshold=config.motif_threshold,
                protect_motif=config.protect_motif,
            )
        else:
            self.motif_attractor = None

        self.toolbox = base.Toolbox()
        self._setup_deap()
        self._aligner = _make_nw_aligner()
        self._sim_cache: Dict[str, float] = {}
        self._nw_pool = None

    def _setup_deap(self):
        # Setup fitness (higher CNN score is better, higher similarity is better)
        if not hasattr(creator, "FitnessMulti"):
            creator.create("FitnessMulti", base.Fitness, weights=(1.0, 1.0))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", list, fitness=creator.FitnessMulti)

    def _init_population(self, seed_sequence: str, seed_mask: List[bool], allow_indels: bool = False) -> List:
        alphabet = self.config.alphabet
        if self.is_rna_syn:
            # Synonymous population initialization respecting CDS boundaries and amino acid conservation
            def init_individual_generator():
                seq_list, mask_list = BackgroundMutations.mutate_rna_synonymous_population_seed(
                    seq=seed_sequence,
                    mask=seed_mask,
                    alphabet=alphabet,
                    cds_start=self.config.cds_start,
                    cds_end=self.config.cds_end,
                    has_stop_codon=self.config.has_stop_codon,
                )
                ind = creator.Individual(seq_list)
                ind.mask = mask_list
                if self.motif_attractor is not None:
                    ind = self.motif_attractor.scan_and_protect(ind)
                return ind
        else:
            if allow_indels:
                op_map = {
                    "mutation": lambda s, m: BackgroundMutations.mutate_substitutions_masked(s, m, alphabet),
                    "insertion": lambda s, m: BackgroundMutations.insertion_masked(s, m, alphabet, self.config.max_seq_len),
                    "deletion": lambda s, m: BackgroundMutations.deletion_masked(s, m, alphabet),
                    "shuffle": BackgroundMutations.shuffle_segment_masked,
                    "reverse": BackgroundMutations.reverse_segment_masked,
                }
            else:
                op_map = {
                    "mutation": lambda s, m: BackgroundMutations.mutate_substitutions_masked(s, m, alphabet),
                    "shuffle": BackgroundMutations.shuffle_segment_masked,
                    "reverse": BackgroundMutations.reverse_segment_masked,
                }
            op_names, op_weights = list(op_map.keys()), [1] * len(op_map)

            def init_individual_generator():
                op = random.choices(op_names, weights=op_weights, k=1)[0]
                seq_list, mask_list = op_map[op](seed_sequence, seed_mask)
                
                ind = creator.Individual(seq_list)
                ind.mask = mask_list
                if self.motif_attractor is not None:
                    ind = self.motif_attractor.scan_and_protect(ind)
                return ind

        self.toolbox.register("individual", init_individual_generator)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        return self.toolbox.population(n=self.config.pop_size)

    def _get_nw_pool(self):
        if self._nw_pool is None:
            try:
                avail_cpus = len(os.sched_getaffinity(0))
            except AttributeError:
                avail_cpus = os.cpu_count() or 1
            n_workers = min(8, avail_cpus)
            if n_workers > 1:
                try:
                    ctx = mp.get_context("forkserver")
                    self._nw_pool = ctx.Pool(processes=n_workers, initializer=_init_nw_worker)
                except Exception:
                    self._nw_pool = False  # Disable pool if forkserver is unavailable
            else:
                self._nw_pool = False
        return self._nw_pool if self._nw_pool is not False else None

    def _close_nw_pool(self):
        if self._nw_pool not in (None, False):
            try:
                self._nw_pool.close()
                self._nw_pool.join()
            except Exception:
                pass
        self._nw_pool = None

    def _needleman_wunsch_similarity(self, seq: str, ref: str) -> float:
        L = len(ref)
        if L == 0:
            return 0.0
        # Exact mathematical shortcut: with match=+1, mismatch=-1, open_gap=-10, extend_gap=-0.5,
        # any gapped alignment of two equal-length strings scores <= L - 21,
        # while ungapped scores L - 2*mismatches. Hence for mismatches <= 10, ungapped is strictly optimal.
        if len(seq) == L:
            seq_b = np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)
            ref_b = np.frombuffer(ref.encode("ascii", "replace"), dtype=np.uint8)
            if len(seq_b) == L and len(ref_b) == L:
                mismatches = int(np.count_nonzero(seq_b != ref_b))
                if mismatches <= 10:
                    return (L - mismatches) / L

        alignments = self._aligner.align(seq, ref)
        best_alignment = alignments[0]
        aln_len = best_alignment.shape[1]

        matches = best_alignment.counts().identities
        return (matches / aln_len) if aln_len > 0 else 0.0

    def _evaluate_population(self, population: List, ref_seq: str):
        valid_inds = [ind for ind in population if not ind.fitness.valid]
        if not valid_inds:
            return

        seqs_str = ["".join(ind) for ind in valid_inds]
        cnn_scores = self.model.predict(seqs_str)

        if getattr(self, "_sim_cache_ref", None) != ref_seq:
            self._sim_cache = {}
            self._sim_cache_ref = ref_seq

        ref_len = len(ref_seq)
        ref_b = np.frombuffer(ref_seq.encode("ascii", "replace"), dtype=np.uint8)
        need_nw: List[str] = []
        seen_need = set()

        for seq in seqs_str:
            if seq in self._sim_cache or seq in seen_need:
                continue
            if ref_len == 0:
                self._sim_cache[seq] = 0.0
                continue
            if len(seq) == ref_len:
                seq_b = np.frombuffer(seq.encode("ascii", "replace"), dtype=np.uint8)
                if len(seq_b) == ref_len and len(ref_b) == ref_len:
                    mismatches = int(np.count_nonzero(seq_b != ref_b))
                    if mismatches <= 10:
                        self._sim_cache[seq] = (ref_len - mismatches) / ref_len
                        continue
            seen_need.add(seq)
            need_nw.append(seq)

        if need_nw:
            pool = self._get_nw_pool() if (len(need_nw) >= 8 and ref_len >= 200) else None
            if pool is not None:
                nw_scores = pool.map(_nw_worker_task, [(s, ref_seq) for s in need_nw])
                for s, sc in zip(need_nw, nw_scores):
                    self._sim_cache[s] = sc
            else:
                for s in need_nw:
                    self._sim_cache[s] = self._needleman_wunsch_similarity(s, ref_seq)

        for ind, cnn_score, seq in zip(valid_inds, cnn_scores, seqs_str):
            ind.fitness.values = (float(cnn_score), float(self._sim_cache[seq]))

    def _select_right_upper_topk(
        self, fits: np.ndarray, w: Optional[float] = None
    ) -> Tuple[float, float, float, float]:
        """Select Top-K right-upper individuals and return (cnn_mean, sim_mean, cnn_std, sim_std)."""
        if w is None:
            w = self.config.normalized_weights[0]
        unique_fits = np.unique(fits, axis=0)
        cnn, sim = unique_fits[:, 0], unique_fits[:, 1]
        score = w * cnn + (1.0 - w) * sim
        k = min(self.config.top_k, len(unique_fits))
        topk_idx = np.argsort(score)[-k:]
        topk_cnn, topk_sim = cnn[topk_idx], sim[topk_idx]
        return float(topk_cnn.mean()), float(topk_sim.mean()), float(topk_cnn.std()), float(topk_sim.std())

    def evolve(self, seed_sequence: str, seed_mask: List[bool] = None) -> EvolutionResult:
        """Execute the complete NSGA-II evolution workflow."""
        try:
            return self._evolve_impl(seed_sequence, seed_mask)
        finally:
            self._close_nw_pool()

    def _evolve_impl(self, seed_sequence: str, seed_mask: List[bool] = None) -> EvolutionResult:
        if seed_mask is None:
            seed_mask = [False] * len(seed_sequence)
        else:
            seed_mask = list(seed_mask)

        # Automatically protect target motif in seed sequence if configured
        if self.motif_attractor is not None and self.config.protect_motif:
            seed_mask = self.motif_attractor.scan_and_protect_mask(seed_sequence, seed_mask)

        # Automatically protect the stop codon if has_stop_codon is True and cds_start is configured
        if self.config.has_stop_codon and self.config.cds_start is not None:
            _, effective_end = resolve_cds_boundaries(
                len(seed_sequence), self.config.cds_start, self.config.cds_end, has_stop_codon=True
            )
            for p in range(max(0, effective_end - 3), effective_end):
                if p < len(seed_mask):
                    seed_mask[p] = True

        # 1. Initialize and evaluate population
        pop = self._init_population(seed_sequence, seed_mask)
        self._evaluate_population(pop, seed_sequence)
        
        # 2. Initial NSGA-II selection
        pop[:] = tools.selNSGA2(pop, self.config.pop_size)

        # Statistics and recording for Gen 0 (Initial Population)
        fits = np.array([x.fitness.values for x in pop], float)
        cnn, sim = fits[:, 0], fits[:, 1]

        mean_cnn, std_cnn = float(cnn.mean()), float(cnn.std())
        mean_sim, std_sim = float(sim.mean()), float(sim.std())
        ru_cnn, ru_sim, ru_cnn_std, ru_sim_std = self._select_right_upper_topk(fits)

        # Initialize evolution trajectory metrics (population & Top-K)
        history = {
            "gen": [0],
            "mean_cnn": [mean_cnn], "std_cnn": [std_cnn],
            "mean_sim": [mean_sim], "std_sim": [std_sim],
            "ru_cnn": [ru_cnn], "ru_cnn_std": [ru_cnn_std],
            "ru_sim": [ru_sim], "ru_sim_std": [ru_sim_std]
        }

        print("===== Gen 0 (Init Pop) =====")
        print(f"  CNN mean={mean_cnn:.4f}±{std_cnn:.4f} | SIM mean={mean_sim:.4f}±{std_sim:.4f}")
        print(f"  Top {self.config.top_k} CNN mean={ru_cnn:.4f}±{ru_cnn_std:.4f} | Top {self.config.top_k} SIM mean={ru_sim:.4f}±{ru_sim_std:.4f}")

        if self.config.target_motif:
            target_m = self.config.target_motif
            ind_counts = [self.motif_attractor.count_matches("".join(x)) for x in pop]
            motif_present = sum(1 for c in ind_counts if c > 0)
            motif_rate = motif_present / len(pop)
            motif_avg_count = float(np.mean(ind_counts))
            motif_std_count = float(np.std(ind_counts))
            history["motif_rate"] = [motif_rate]
            history["motif_avg_count"] = [motif_avg_count]
            history["motif_std_count"] = [motif_std_count]
            print(f"  Motif '{target_m}' rate: {motif_present}/{len(pop)} ({motif_rate*100:.1f}%) | Avg count: {motif_avg_count:.2f}±{motif_std_count:.2f}")

        # Select best initial individual based on weighted composite score
        w_cnn, w_sim = self.config.normalized_weights
        composite = w_cnn * cnn + w_sim * sim
        bi = composite.argmax()
        best_composite_score = composite[bi]
        best_score = cnn[bi]
        best_sim_score = sim[bi]
        best_overall = "".join(pop[bi])

        prev_ru_cnn = prev_ru_sim = None 
        no_growth = 0

        # 3. Generational loop
        for gen in range(1, self.config.n_gen + 1):
            print(f"\n===== Gen {gen} =====")
            
            # Tournament selection for parents
            parents = [self.toolbox.clone(x) for x in tools.selTournamentDCD(pop, self.config.pop_size)]
            
            # Batch compute saliency maps via Model Wrapper
            parents_str = ["".join(ind) for ind in parents]
            sal_maps = self.model.compute_saliency(parents_str)
            
            children = []
            for i in range(0, self.config.pop_size, 2):
                p1, s1 = parents[i], sal_maps[i]
                p2, s2 = (parents[i+1], sal_maps[i+1]) if i+1 < self.config.pop_size else (self.toolbox.clone(p1), s1)

                if self.is_rna_syn:
                    # In RNA synonymous mode, apply in-frame crossover and synonymous mutator directly
                    c1, c2 = self.crossover(self.toolbox.clone(p1), self.toolbox.clone(p2))
                    c1 = self.mutator(c1, self.config.alphabet)
                    c2 = self.mutator(c2, self.config.alphabet)
                else:
                    # Perform crossover
                    if random.random() < self.config.xai_guided_p:
                        c1, c2 = self.crossover(self.toolbox.clone(p1), self.toolbox.clone(p2), s1, s2)
                    else:
                        std_cx = StandardTwoPointCrossover(align_mode=self.config.align_mode)
                        c1, c2 = std_cx(self.toolbox.clone(p1), self.toolbox.clone(p2))

                    # Perform mutation
                    if random.random() < self.config.xai_guided_p:
                        c1 = self.mutator(c1, self.config.alphabet, saliency=s1)
                        c2 = self.mutator(c2, self.config.alphabet, saliency=s2)
                    else:
                        std_mut = StandardMutator(indpb=self.config.base_mut_prob)
                        c1 = std_mut(c1, self.config.alphabet)
                        c2 = std_mut(c2, self.config.alphabet)

                if self.motif_attractor is not None:
                    c1 = self.motif_attractor(c1)
                    c2 = self.motif_attractor(c2)

                if hasattr(c1.fitness, "values"): del c1.fitness.values
                if hasattr(c2.fitness, "values"): del c2.fitness.values
                children += [c1, c2]

            children = children[:self.config.pop_size]
            
            # Evaluate offspring
            self._evaluate_population(children, seed_sequence)
            
            # Combine parents and offspring, select next generation via NSGA-II
            pop[:] = tools.selNSGA2(pop + children, self.config.pop_size)

            # Statistics and recording (Population and Top-K metrics)
            fits = np.array([x.fitness.values for x in pop], float)
            cnn, sim = fits[:, 0], fits[:, 1]

            mean_cnn, std_cnn = float(cnn.mean()), float(cnn.std())
            mean_sim, std_sim = float(sim.mean()), float(sim.std())
            ru_cnn, ru_sim, ru_cnn_std, ru_sim_std = self._select_right_upper_topk(fits)

            history["gen"].append(gen)
            history["mean_cnn"].append(mean_cnn)
            history["std_cnn"].append(std_cnn)
            history["mean_sim"].append(mean_sim)
            history["std_sim"].append(std_sim)
            history["ru_cnn"].append(ru_cnn)
            history["ru_cnn_std"].append(ru_cnn_std)
            history["ru_sim"].append(ru_sim)
            history["ru_sim_std"].append(ru_sim_std)

            print(f"  CNN mean={mean_cnn:.4f}±{std_cnn:.4f} | SIM mean={mean_sim:.4f}±{std_sim:.4f}")
            print(f"  Top {self.config.top_k} CNN mean={ru_cnn:.4f}±{ru_cnn_std:.4f} | Top {self.config.top_k} SIM mean={ru_sim:.4f}±{ru_sim_std:.4f}")

            if self.config.target_motif:
                target_m = self.config.target_motif
                ind_counts = [self.motif_attractor.count_matches("".join(x)) for x in pop]
                motif_present = sum(1 for c in ind_counts if c > 0)
                motif_rate = motif_present / len(pop)
                motif_avg_count = float(np.mean(ind_counts))
                motif_std_count = float(np.std(ind_counts))
                history.setdefault("motif_rate", []).append(motif_rate)
                history.setdefault("motif_avg_count", []).append(motif_avg_count)
                history.setdefault("motif_std_count", []).append(motif_std_count)
                print(f"  Motif '{target_m}' rate: {motif_present}/{len(pop)} ({motif_rate*100:.1f}%) | Avg count: {motif_avg_count:.2f}±{motif_std_count:.2f}")

            # Select best individual based on weighted composite score
            w_cnn, w_sim = self.config.normalized_weights
            composite = w_cnn * cnn + w_sim * sim
            bi = composite.argmax()
            if composite[bi] > best_composite_score:
                best_composite_score = composite[bi]
                best_score = cnn[bi]
                best_sim_score = sim[bi]
                best_overall = "".join(pop[bi])

            # Early stopping check
            if prev_ru_cnn is not None:
                delta_cnn = ru_cnn - prev_ru_cnn
                delta_sim = ru_sim - prev_ru_sim
                
                if (delta_cnn < self.config.growth_threshold) and (delta_sim < self.config.growth_threshold):
                    no_growth += 1
                    print(f"  ⚠ Top-K no-growth {no_growth}/{self.config.no_growth_limit}")
                else:
                    no_growth = 0

            prev_ru_cnn, prev_ru_sim = ru_cnn, ru_sim

            if no_growth >= self.config.no_growth_limit:
                print(f"\n⚠️ Early stopping triggered: Top-K improvement was below threshold for {self.config.no_growth_limit} consecutive generations.\n")
                break
                
        # Finalization: extract Pareto front with deduplication (preserving order)
        front = tools.sortNondominated(pop, len(pop), True)[0]
        best_front_strs = list(dict.fromkeys(["".join(x) for x in front]))
        final_pop_strs = list(dict.fromkeys(["".join(x) for x in pop]))

        final_fits = np.array([ind.fitness.values for ind in pop], dtype=float)

        return EvolutionResult(
            best_sequence=best_overall,
            best_score=float(best_score),
            history_df=pd.DataFrame(history),
            pareto_front=best_front_strs,
            final_population=final_pop_strs,
            final_fitness=final_fits,
            final_pop=pop,
            best_sim_score=float(best_sim_score) if best_sim_score >= 0 else None
        )
