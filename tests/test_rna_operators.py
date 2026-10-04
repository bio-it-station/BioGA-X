import unittest
import random
from deap import creator, base

from biogax.config import BioGAXConfig, SequenceType
from biogax.operators import (
    CODON_TO_AA,
    STOP_CODONS,
    get_synonymous_codons,
    translate_sequence,
    resolve_cds_boundaries,
    SynonymousMutator,
    InFrameCrossover,
    BackgroundMutations
)
from biogax.engine import EvolutionEngine

class TestRNAOperators(unittest.TestCase):
    def setUp(self):
        random.seed(42)
        if not hasattr(creator, "FitnessMulti"):
            creator.create("FitnessMulti", base.Fitness, weights=(1.0, 1.0))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", list, fitness=creator.FitnessMulti)

        # 5' UTR (12 nt) + CDS (30 nt, starts with ATG, ends with TAA) = 42 nt
        # Translated CDS: Met Ala Lys Asp Met Glu Val Gly Thr Stop
        # Codons: ATG GCA AAA GAT ATG GAG GTT GGT ACT TAA -> MAKDMEVGT*
        self.utr5 = "CTGCACTCTGTT"  # len = 12
        self.cds = "ATGGCAAAAGATATGGAGGTTGGTACTTAA"  # len = 30 (10 codons including stop)
        self.full_dna_seq = self.utr5 + self.cds
        self.full_rna_seq = self.full_dna_seq.replace('T', 'U')

        self.cds_start = 12
        self.cds_end = 42

    def test_synonymous_codons_lookup(self):
        """Test codon lookup table and synonymous generation."""
        # Met (ATG) has no synonyms
        self.assertEqual(get_synonymous_codons("ATG"), [])
        self.assertEqual(get_synonymous_codons("AUG"), [])

        # Trp (TGG) has no synonyms
        self.assertEqual(get_synonymous_codons("TGG"), [])
        self.assertEqual(get_synonymous_codons("UGG"), [])

        # Glu: GAA and GAG
        syn_gaa = get_synonymous_codons("GAA")
        self.assertIn("GAG", syn_gaa)
        self.assertNotIn("GAA", syn_gaa)

        # RNA U representation
        syn_phe = get_synonymous_codons("UUU")
        self.assertIn("UUC", syn_phe)

    def test_translate_sequence(self):
        """Test translation accuracy for DNA and RNA strings."""
        prot_dna = translate_sequence(self.full_dna_seq, cds_start=self.cds_start, cds_end=self.cds_end)
        prot_rna = translate_sequence(self.full_rna_seq, cds_start=self.cds_start, cds_end=self.cds_end)
        
        expected = "MAKDMEVGT*"
        self.assertEqual(prot_dna, expected)
        self.assertEqual(prot_rna, expected)

    def test_synonymous_mutator_protein_invariance(self):
        """Test that SynonymousMutator 100% preserves translated amino acid sequence."""
        mutator = SynonymousMutator(
            indpb=0.5, # high mutation rate to ensure multiple mutations occur
            cds_start=self.cds_start,
            cds_end=self.cds_end,
            has_stop_codon=True
        )
        alphabet = list("ACGT")
        orig_prot = translate_sequence(self.full_dna_seq, cds_start=self.cds_start, cds_end=self.cds_end)

        mutated_count = 0
        for _ in range(50):
            ind = creator.Individual(list(self.full_dna_seq))
            ind.mask = [False] * len(ind)
            new_ind = mutator(ind, alphabet)
            new_seq = "".join(new_ind)

            # 1. Protein sequence must be 100% identical
            new_prot = translate_sequence(new_seq, cds_start=self.cds_start, cds_end=self.cds_end)
            self.assertEqual(new_prot, orig_prot)

            # 2. Stop codon must be locked and unchanged (TAA)
            self.assertEqual(new_seq[self.cds_end-3:self.cds_end], "TAA")

            # 3. Check if mutations occurred in CDS or UTR
            if new_seq != self.full_dna_seq:
                mutated_count += 1

        self.assertGreater(mutated_count, 40, "Mutator should generate mutations with high indpb")

    def test_synonymous_mutator_without_stop_codon(self):
        """Test that when has_stop_codon=False, no stop codons are introduced."""
        # Truncated CDS without terminal stop codon
        cds_trunc = "ATGGCAAAAGATATGGAGGTTGGTACT" # 9 codons, no stop
        seq = self.utr5 + cds_trunc
        mutator = SynonymousMutator(
            indpb=0.8,
            cds_start=self.cds_start,
            cds_end=len(seq),
            has_stop_codon=False
        )
        alphabet = list("ACGT")
        orig_prot = translate_sequence(seq, cds_start=self.cds_start, cds_end=len(seq))

        for _ in range(30):
            ind = creator.Individual(list(seq))
            ind.mask = [False] * len(ind)
            new_ind = mutator(ind, alphabet)
            new_seq = "".join(new_ind)

            new_prot = translate_sequence(new_seq, cds_start=self.cds_start, cds_end=len(new_seq))
            self.assertEqual(new_prot, orig_prot)
            self.assertNotIn("*", new_prot, "Premature stop codon should never be generated")

    def test_in_frame_crossover(self):
        """Test InFrameCrossover preserves reading frames and never shifts frames."""
        # Create two parents with synonymous mutations in CDS
        # P1: ATG GCA AAA GAT ATG GAG GTT GGT ACT TAA -> MAKDMEVGT*
        p1_seq = list("CTGCACTCTGTTATGGCAAAAGATATGGAGGTTGGTACTTAA")
        # P2: ATG GCT AAG GAC ATG GAA GTC GGC ACA TAA -> MAKDMEVGT*
        p2_seq = list("CTGCACTCTGTTATGGCTAAGGACATGGAAGTCGGCACATAA")
        
        # Verify both parents translate to same protein
        p1_prot = translate_sequence("".join(p1_seq), cds_start=12, cds_end=42)
        p2_prot = translate_sequence("".join(p2_seq), cds_start=12, cds_end=42)
        self.assertEqual(p1_prot, p2_prot)

        cx = InFrameCrossover(
            min_k=3,
            max_k=9,
            cds_start=12,
            cds_end=42,
            has_stop_codon=True
        )

        for _ in range(50):
            ind1 = creator.Individual(list(p1_seq))
            ind2 = creator.Individual(list(p2_seq))
            c1, c2 = cx(ind1, ind2)

            self.assertEqual(len(c1), len(p1_seq))
            self.assertEqual(len(c2), len(p2_seq))

            # Both children must translate to the exact same protein without any frameshift
            c1_prot = translate_sequence("".join(c1), cds_start=12, cds_end=42)
            c2_prot = translate_sequence("".join(c2), cds_start=12, cds_end=42)
            self.assertEqual(c1_prot, p1_prot)
            self.assertEqual(c2_prot, p2_prot)

    def test_background_synonymous_population(self):
        """Test that initial population generation preserves translated protein 100%."""
        seq = self.full_dna_seq
        mask = [False] * len(seq)
        orig_prot = translate_sequence(seq, cds_start=self.cds_start, cds_end=self.cds_end)

        diverse_count = 0
        for _ in range(50):
            ind_seq, ind_mask = BackgroundMutations.mutate_rna_synonymous_population_seed(
                seq=seq,
                mask=mask,
                alphabet=list("ACGT"),
                cds_start=self.cds_start,
                cds_end=self.cds_end,
                has_stop_codon=True
            )
            ind_str = "".join(ind_seq)
            prot = translate_sequence(ind_str, cds_start=self.cds_start, cds_end=self.cds_end)
            
            # Translated protein must remain identical
            self.assertEqual(prot, orig_prot)
            # Stop codon intact
            self.assertEqual(ind_str[self.cds_end-3:self.cds_end], "TAA")
            if ind_str != seq:
                diverse_count += 1

        self.assertGreater(diverse_count, 35, "Initial individuals must have diverse mutations")

    def test_engine_integration(self):
        """Test that EvolutionEngine initializes correctly with RNA synonymous operators."""
        class DummyModel:
            def predict(self, seqs):
                return [0.8] * len(seqs)
            def compute_saliency(self, seqs):
                return [[0.1] * len(s) for s in seqs]

        config = BioGAXConfig(
            seq_type=SequenceType.RNA,
            cds_start=12,
            cds_end=42,
            has_stop_codon=True,
            is_synonymous=True,
            pop_size=16,
            n_gen=2
        )
        engine = EvolutionEngine(config=config, model=DummyModel())
        self.assertTrue(engine.is_rna_syn)
        self.assertIsInstance(engine.mutator, SynonymousMutator)
        self.assertIsInstance(engine.crossover, InFrameCrossover)

        pop = engine._init_population(self.full_dna_seq, [False]*len(self.full_dna_seq))
        self.assertEqual(len(pop), 16)
        orig_prot = translate_sequence(self.full_dna_seq, cds_start=12, cds_end=42)
        for ind in pop:
            ind_str = "".join(ind)
            self.assertEqual(translate_sequence(ind_str, cds_start=12, cds_end=42), orig_prot)

    def test_engine_evolve_full_loop(self):
        """Test a full 3-generation evolution loop ensuring protein preservation at all gens."""
        class DummyModel:
            def predict(self, seqs):
                return [0.75 + 0.01 * (len(s) % 5) for s in seqs]
            def compute_saliency(self, seqs):
                return [[0.1] * len(s) for s in seqs]

        config = BioGAXConfig(
            seq_type=SequenceType.RNA,
            cds_start=12,
            cds_end=42,
            has_stop_codon=True,
            is_synonymous=True,
            pop_size=16,
            n_gen=3,
            base_mut_prob=0.2
        )
        engine = EvolutionEngine(config=config, model=DummyModel())
        res = engine.evolve(seed_sequence=self.full_dna_seq)

        orig_prot = translate_sequence(self.full_dna_seq, cds_start=12, cds_end=42)
        # Check all individuals in final population
        for seq_str in res.final_population:
            prot = translate_sequence(seq_str, cds_start=12, cds_end=42)
            self.assertEqual(prot, orig_prot)
            self.assertEqual(seq_str[12:15], "ATG")
            self.assertEqual(seq_str[39:42], "TAA")

if __name__ == "__main__":
    unittest.main()
