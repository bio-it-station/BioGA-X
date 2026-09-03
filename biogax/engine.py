import random
import numpy as np
import pandas as pd
from typing import List, Optional, Tuple
from deap import base, creator, tools
from Bio import Align
from dataclasses import dataclass

from .config import BioGAXConfig, SequenceType
from .models import BaseModelWrapper
from .operators import (
    BaseCrossover, BaseMutator,
    StandardTwoPointCrossover, StandardMutator,
    XAIGuidedCrossover, XAIGuidedMutator,
    BackgroundMutations
)


@dataclass
class EvolutionResult:
    """保存演化最終結果的資料結構"""
    best_sequence: str
    best_score: float
    history_df: pd.DataFrame
    pareto_front: List[str]
    final_population: List[str]
    final_fitness: Optional[np.ndarray] = None
    final_pop: Optional[List] = None


class EvolutionEngine:
    """
    BioGA-X 的核心演化引擎
    負責隔離底層的 DEAP 邏輯、管理 GA 世代迴圈、並提供 Early Stopping 與 Log
    """
    def __init__(self, 
                 config: BioGAXConfig, 
                 model: BaseModelWrapper,
                 crossover_strategy: BaseCrossover = None,
                 mutation_strategy: BaseMutator = None):
        self.config = config
        self.model = model
        
        # 預設使用 XAI 策略，也可以由外部傳入自訂策略
        self.crossover = crossover_strategy or XAIGuidedCrossover(align_mode=config.align_mode)
        self.mutator = mutation_strategy or XAIGuidedMutator(base_prob=config.base_mut_prob)
        
        self.toolbox = base.Toolbox()
        self._setup_deap()

    def _setup_deap(self):
        # 建立適應度 (CNN Score 越高越好, 相似度越高越好)
        if not hasattr(creator, "FitnessMulti"):
            creator.create("FitnessMulti", base.Fitness, weights=(1.0, 1.0))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", list, fitness=creator.FitnessMulti)

    def _init_population(self, seed_sequence: str, seed_mask: List[bool], allow_indels: bool = False) -> List:
        alphabet = self.config.alphabet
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
            return ind

        self.toolbox.register("individual", init_individual_generator)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        return self.toolbox.population(n=self.config.pop_size)

    def _needleman_wunsch_similarity(self, seq: str, ref: str) -> float:
        aligner = Align.PairwiseAligner()
        aligner.mode = 'global'
        aligner.match_score = 1.0
        aligner.mismatch_score = -1.0
        aligner.open_gap_score = -10
        aligner.extend_gap_score = -0.5
        
        alignments = aligner.align(seq, ref)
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

        for ind, cnn_score, seq in zip(valid_inds, cnn_scores, seqs_str):
            sim_score = self._needleman_wunsch_similarity(seq, ref_seq)
            ind.fitness.values = (float(cnn_score), float(sim_score))

    def _select_right_upper_topk(self, fits: np.ndarray, w: float = 0.5) -> Tuple[float, float]:
        unique_fits = np.unique(fits, axis=0)
        cnn, sim = unique_fits[:, 0], unique_fits[:, 1]
        score = w * cnn + (1 - w) * sim
        k = min(self.config.top_k, len(unique_fits))
        topk_idx = np.argsort(score)[-k:]
        return np.mean(cnn[topk_idx]), np.mean(sim[topk_idx])

    def evolve(self, seed_sequence: str, seed_mask: List[bool] = None) -> EvolutionResult:
        """執行完整 NSGA-II 演化流程"""
        if seed_mask is None:
            seed_mask = [False] * len(seed_sequence)

        # 1. 初始化種群並評估
        pop = self._init_population(seed_sequence, seed_mask)
        self._evaluate_population(pop, seed_sequence)
        
        # 2. 初次 NSGA-II 選擇
        pop[:] = tools.selNSGA2(pop, self.config.pop_size)

        history = {"gen": [], "mean_cnn": [], "mean_sim": [], "ru_cnn": [], "ru_sim": []}
        best_overall = None
        best_score = -1.0

        prev_ru_cnn = prev_ru_sim = None 
        no_growth = 0

        # 3. 世代迴圈
        for gen in range(1, self.config.n_gen + 1):
            print(f"\n===== Gen {gen} =====")
            
            # Tournament 選擇 parent
            parents = [self.toolbox.clone(x) for x in tools.selTournamentDCD(pop, self.config.pop_size)]
            
            # 透過 Model Wrapper 批次計算 Saliency Map
            parents_str = ["".join(ind) for ind in parents]
            sal_maps = self.model.compute_saliency(parents_str)
            
            children = []
            for i in range(0, self.config.pop_size, 2):
                p1, s1 = parents[i], sal_maps[i]
                p2, s2 = (parents[i+1], sal_maps[i+1]) if i+1 < self.config.pop_size else (self.toolbox.clone(p1), s1)

                # 執行交配 (Crossover)
                if random.random() < self.config.xai_guided_p:
                    c1, c2 = self.crossover(self.toolbox.clone(p1), self.toolbox.clone(p2), s1, s2)
                else:
                    std_cx = StandardTwoPointCrossover(align_mode=self.config.align_mode)
                    c1, c2 = std_cx(self.toolbox.clone(p1), self.toolbox.clone(p2))

                # 執行突變 (Mutation)
                if random.random() < self.config.xai_guided_p:
                    c1 = self.mutator(c1, self.config.alphabet, saliency=s1)
                    c2 = self.mutator(c2, self.config.alphabet, saliency=s2)
                else:
                    std_mut = StandardMutator(indpb=self.config.base_mut_prob)
                    c1 = std_mut(c1, self.config.alphabet)
                    c2 = std_mut(c2, self.config.alphabet)

                if hasattr(c1.fitness, "values"): del c1.fitness.values
                if hasattr(c2.fitness, "values"): del c2.fitness.values
                children += [c1, c2]

            children = children[:self.config.pop_size]
            
            # 評估子代
            self._evaluate_population(children, seed_sequence)
            
            # 將親代與子代混合，利用 NSGA-II 挑選出下一代
            pop[:] = tools.selNSGA2(pop + children, self.config.pop_size)

            # 統計與紀錄 (Statistics)
            fits = np.array([x.fitness.values for x in pop], float)
            cnn, sim = fits[:,0], fits[:,1]
            
            mean_cnn, mean_sim = cnn.mean(), sim.mean()
            ru_cnn, ru_sim = self._select_right_upper_topk(fits, w=0.5)
            
            history["gen"].append(gen)
            history["mean_cnn"].append(float(mean_cnn))
            history["mean_sim"].append(float(mean_sim))
            history["ru_cnn"].append(float(ru_cnn))
            history["ru_sim"].append(float(ru_sim))
            
            print(f"  CNN mean={mean_cnn:.4f} | SIM mean={mean_sim:.4f}")
            print(f"  Top {self.config.top_k} CNN mean={ru_cnn:.4f} | Top {self.config.top_k} SIM mean={ru_sim:.4f}")

            bi = cnn.argmax()
            if cnn[bi] > best_score:
                best_score = cnn[bi]
                best_overall = "".join(pop[bi])

            # Early stopping 判斷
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
                print(f"\n⚠️ 由於 Top-K 的進步幅度連續 {self.config.no_growth_limit} 代過小，觸發提早停止機制 (Early Stopping)\n")
                break
                
        # 收尾：提取 Pareto Front 並自動去重 (保留順序)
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
            final_pop=pop
        )
