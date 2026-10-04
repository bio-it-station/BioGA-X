import unittest
import numpy as np
from deap import creator, base
from biogax.config import BioGAXConfig, SequenceType
from biogax.operators import (
    BiochemicalMotifAttractor,
    StandardMutator,
    StandardTwoPointCrossover,
)
from biogax.engine import EvolutionEngine
from biogax.models import BaseModelWrapper


class DummyModel(BaseModelWrapper):
    """Dummy model returning constant score and uniform saliency for testing."""
    def predict(self, sequences):
        return np.array([0.85 for _ in sequences])

    def compute_saliency(self, sequences, target_class=None):
        return [np.ones(len(s)) * 0.5 for s in sequences]


class TestBiochemicalMotifAttractor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(creator, "FitnessTest"):
            creator.create("FitnessTest", base.Fitness, weights=(1.0, 1.0))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", list, fitness=creator.FitnessTest)

    def test_dna_transition_vs_transversion(self):
        att = BiochemicalMotifAttractor(target_motif="GAATATTC", seq_type="DNA", threshold=0.8)
        sim_exact = att.calc_similarity("GAATATTC")
        self.assertAlmostEqual(sim_exact, 1.0, places=4)

        # 1 Transition: A -> G (purine to purine)
        sim_trans = att.calc_similarity("GGATATTC")
        # 1 Transversion: A -> C (purine to pyrimidine)
        sim_transv = att.calc_similarity("GCATATTC")

        # Transition must be penalized less than transversion (higher similarity)
        self.assertGreater(sim_trans, sim_transv)
        self.assertAlmostEqual(sim_trans, 0.975, places=3)
        self.assertAlmostEqual(sim_transv, 0.875, places=3)

    def test_rna_t_u_equivalence(self):
        att_rna = BiochemicalMotifAttractor(target_motif="GAAUAUUC", seq_type="RNA", threshold=0.8)
        sim_u = att_rna.calc_similarity("GAAUAUUC")
        sim_t = att_rna.calc_similarity("GAATATTC")
        self.assertAlmostEqual(sim_u, 1.0, places=4)
        self.assertAlmostEqual(sim_t, 1.0, places=4)

    def test_protein_blosum62_properties(self):
        att = BiochemicalMotifAttractor(target_motif="RGD", seq_type="PROTEIN", threshold=0.8)
        sim_exact = att.calc_similarity("RGD")
        self.assertAlmostEqual(sim_exact, 1.0, places=4)

        # Conservative substitution: K~R (positive charge), E~D (negative charge)
        sim_conservative = att.calc_similarity("KGE")
        # Radical substitution: W (aromatic, bulky hydrophobic) for R & D
        sim_radical = att.calc_similarity("WGW")

        self.assertGreater(sim_conservative, 0.7)
        self.assertLess(sim_radical, 0.4)
        self.assertGreater(sim_conservative, sim_radical)

    def test_instant_motif_snap_and_protection(self):
        target = "GAATATTC"
        att = BiochemicalMotifAttractor(target_motif=target, seq_type="DNA", threshold=0.9, protect_motif=True)

        # Candidate window has 1 transition (sim = 0.975 >= threshold 0.9)
        seq = list("CCCC" + "GGATATTC" + "AAAA")
        ind = creator.Individual(seq)
        ind.mask = [False] * len(seq)

        result_ind = att(ind)
        result_seq = "".join(result_ind)
        self.assertEqual(result_seq, "CCCC" + "GAATATTC" + "AAAA")
        # Indices 4 to 12 must be protected
        self.assertTrue(all(result_ind.mask[4:12]))
        self.assertFalse(any(result_ind.mask[:4]))
        self.assertFalse(any(result_ind.mask[12:]))

    def test_threshold_rejection(self):
        target = "GAATATTC"
        # Set a high threshold so a poor match does not trigger
        att = BiochemicalMotifAttractor(target_motif=target, seq_type="DNA", threshold=0.99, protect_motif=True)

        seq = list("CCCC" + "GCATATTC" + "AAAA")
        ind = creator.Individual(seq)
        ind.mask = [False] * len(seq)

        result_ind = att(ind)
        self.assertEqual("".join(result_ind), "CCCC" + "GCATATTC" + "AAAA")
        self.assertFalse(any(result_ind.mask))

    def test_operator_protection_integrity(self):
        """Ensure protected motif is not altered by StandardMutator or crossover."""
        target = "GAATATTC"
        att = BiochemicalMotifAttractor(target_motif=target, seq_type="DNA", threshold=0.8, protect_motif=True)

        seq = list("AAAAAAAA" + target + "TTTTTTTT")
        ind = creator.Individual(seq)
        ind.mask = [False] * len(seq)
        ind = att.scan_and_protect(ind)

        # Apply aggressive mutation (indpb = 1.0) on all unmasked positions
        mutator = StandardMutator(indpb=1.0)
        mutated_ind = mutator(ind, alphabet=list("ACGT"))

        # The motif segment (index 8 to 16) must remain 100% intact!
        self.assertEqual("".join(mutated_ind[8:16]), target)
        self.assertTrue(all(mutated_ind.mask[8:16]))

    def test_engine_evolution_with_motif(self):
        """Full evolution loop test with target motif."""
        target = "GAATATTC"
        config = BioGAXConfig(
            seq_type=SequenceType.DNA,
            max_seq_len=24,
            pop_size=16, top_k=4,
            n_gen=3,
            target_motif=target,
            motif_threshold=0.8,
            protect_motif=True,
            device="cpu"
        )
        model = DummyModel()
        engine = EvolutionEngine(config=config, model=model)

        # Seed sequence with high similarity segment to target motif
        seed = "CCCC" + "GGATATTC" + "CCCC" + "TTTT"
        result = engine.evolve(seed_sequence=seed)

        self.assertIsNotNone(result.best_sequence)
        # Check history contains motif_rate
        self.assertIn("motif_rate", result.history_df.columns)
        final_motif_rate = result.history_df["motif_rate"].iloc[-1]
        self.assertGreater(final_motif_rate, 0.0)


if __name__ == "__main__":
    unittest.main()
