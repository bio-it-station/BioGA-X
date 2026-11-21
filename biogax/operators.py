import numpy as np
import random
import re
from typing import List, Optional, Tuple, Set
from deap import creator
from .config import IUPAC_DNA, IUPAC_RNA

def smooth_array(arr, window_size):
    kernel = np.ones(window_size)
    return np.convolve(arr, kernel, mode='valid')

# =============================================================================
# Genetic Code and Codon Helpers
# =============================================================================
CODON_TO_AA = {
    'ATA': 'I', 'ATC': 'I', 'ATT': 'I', 'ATG': 'M',
    'ACA': 'T', 'ACC': 'T', 'ACG': 'T', 'ACT': 'T',
    'AAC': 'N', 'AAT': 'N', 'AAA': 'K', 'AAG': 'K',
    'AGC': 'S', 'AGT': 'S', 'AGA': 'R', 'AGG': 'R',
    'CTA': 'L', 'CTC': 'L', 'CTG': 'L', 'CTT': 'L',
    'CCA': 'P', 'CCC': 'P', 'CCG': 'P', 'CCT': 'P',
    'CAC': 'H', 'CAT': 'H', 'CAA': 'Q', 'CAG': 'Q',
    'CGA': 'R', 'CGC': 'R', 'CGG': 'R', 'CGT': 'R',
    'GTA': 'V', 'GTC': 'V', 'GTG': 'V', 'GTT': 'V',
    'GCA': 'A', 'GCC': 'A', 'GCG': 'A', 'GCT': 'A',
    'GAC': 'D', 'GAT': 'D', 'GAA': 'E', 'GAG': 'E',
    'GGA': 'G', 'GGC': 'G', 'GGG': 'G', 'GGT': 'G',
    'TCA': 'S', 'TCC': 'S', 'TCG': 'S', 'TCT': 'S',
    'TTC': 'F', 'TTT': 'F', 'TTA': 'L', 'TTG': 'L',
    'TAC': 'Y', 'TAT': 'Y', 'TAA': '*', 'TAG': '*',
    'TGC': 'C', 'TGT': 'C', 'TGA': '*', 'TGG': 'W',
}

STOP_CODONS_DNA: Set[str] = {'TAA', 'TAG', 'TGA'}
STOP_CODONS_RNA: Set[str] = {'UAA', 'UAG', 'UGA'}
STOP_CODONS: Set[str] = STOP_CODONS_DNA | STOP_CODONS_RNA

# Precompute amino acid to codons lookup
AA_TO_CODONS = {}
for codon, aa in CODON_TO_AA.items():
    AA_TO_CODONS.setdefault(aa, []).append(codon)


def get_synonymous_codons(codon: str) -> List[str]:
    """
    Return a list of synonymous codons for a given triplet codon (excluding itself).
    Preserves RNA (U) or DNA (T) representation of the input codon.
    """
    if len(codon) != 3:
        return []
    use_u = 'U' in codon.upper()
    std_codon = codon.upper().replace('U', 'T')
    aa = CODON_TO_AA.get(std_codon)
    if aa is None:
        return []

    synonyms = [c for c in AA_TO_CODONS.get(aa, []) if c != std_codon]
    if use_u:
        synonyms = [c.replace('T', 'U') for c in synonyms]
    return synonyms


def translate_sequence(seq: str, cds_start: int = 0, cds_end: Optional[int] = None) -> str:
    """
    Translate a nucleotide sequence (or substring) into an amino acid sequence.
    """
    if cds_end is None:
        cds_end = len(seq)
    cds = "".join(seq[cds_start:cds_end]).upper().replace('U', 'T')
    protein = []
    for i in range(0, len(cds) - len(cds) % 3, 3):
        codon = cds[i:i+3]
        protein.append(CODON_TO_AA.get(codon, '?'))
    return "".join(protein)


def resolve_cds_boundaries(seq_len: int, cds_start: Optional[int], cds_end: Optional[int], has_stop_codon: bool) -> Tuple[int, int]:
    """
    Helper to resolve and validate (cds_start, cds_end) boundaries.
    """
    if cds_start is None:
        return 0, seq_len

    start = max(0, min(cds_start, seq_len))
    if cds_end is not None:
        end = max(start, min(cds_end, seq_len))
    elif has_stop_codon:
        end = seq_len
    else:
        num_codons = (seq_len - start) // 3
        end = start + num_codons * 3

    return start, end


# =============================================================================
# Crossover Strategies
# =============================================================================
class BaseCrossover:
    """Base class for crossover strategies."""
    def __call__(self, ind1, ind2, saliency1=None, saliency2=None):
        raise NotImplementedError


class StandardTwoPointCrossover(BaseCrossover):
    """Standard two-point crossover strategy (mask-aware)."""
    def __init__(self, min_k=3, max_k=8, align_mode="left"):
        self.min_k = min_k
        self.max_k = max_k
        self.align_mode = align_mode

    def __call__(self, ind1, ind2, saliency1=None, saliency2=None):
        L1, L2 = len(ind1), len(ind2)
        
        L_min = min(L1, L2)
        max_k = min(self.max_k, L_min)

        if max_k < self.min_k:
            return ind1, ind2

        if self.align_mode == "right":
            offset1, offset2 = L1 - L_min, L2 - L_min
        else:
            offset1, offset2 = 0, 0

        seg_len = random.randint(self.min_k, max_k)
        
        valid_starts = []
        m1 = getattr(ind1, 'mask', [False]*L1)
        m2 = getattr(ind2, 'mask', [False]*L2)
        
        for i in range(L_min - seg_len + 1):
            idx1 = offset1 + i
            idx2 = offset2 + i
            if not any(m1[idx1:idx1+seg_len]) and not any(m2[idx2:idx2+seg_len]):
                valid_starts.append((idx1, idx2))
                
        if not valid_starts:
            return ind1, ind2
            
        idx1, idx2 = random.choice(valid_starts)
        
        c1_seq = list(ind1[:idx1]) + list(ind2[idx2:idx2+seg_len]) + list(ind1[idx1+seg_len:])
        c1_mask = m1[:idx1] + m2[idx2:idx2+seg_len] + m1[idx1+seg_len:]
        
        c2_seq = list(ind2[:idx2]) + list(ind1[idx1:idx1+seg_len]) + list(ind2[idx2+seg_len:])
        c2_mask = m2[:idx2] + m1[idx1:idx1+seg_len] + m2[idx2+seg_len:]
        
        c1 = creator.Individual(c1_seq)
        c1.mask = c1_mask
        c2 = creator.Individual(c2_seq)
        c2.mask = c2_mask
            
        return c1, c2


class InFrameCrossover(BaseCrossover):
    """
    For RNA sequence.
    In-frame crossover operator protecting reading frames:
    - 5' UTR: arbitrary cut sites allowed.
    - CDS region: cut sites and exchanged segments are strictly aligned to codon boundaries (cds_start + 3*k),
      with segment lengths that are multiples of 3.
    - 3' UTR: arbitrary cut sites allowed.
    Avoids introducing frameshift mutations into the coding sequence.
    """
    def __init__(self, min_k: int = 3, max_k: int = 9, align_mode: str = "left",
                 cds_start: Optional[int] = None, cds_end: Optional[int] = None, has_stop_codon: bool = False):
        self.min_k = min_k
        self.max_k = max_k
        self.align_mode = align_mode
        self.cds_start = cds_start
        self.cds_end = cds_end
        self.has_stop_codon = has_stop_codon

    def __call__(self, ind1, ind2, saliency1=None, saliency2=None):
        L1, L2 = len(ind1), len(ind2)
        L_min = min(L1, L2)
        if L_min < self.min_k:
            return ind1, ind2

        m1 = getattr(ind1, 'mask', [False] * L1)
        m2 = getattr(ind2, 'mask', [False] * L2)

        # Fallback to standard two-point crossover if cds_start is not specified
        if self.cds_start is None:
            fallback = StandardTwoPointCrossover(self.min_k, self.max_k, self.align_mode)
            return fallback(ind1, ind2, saliency1, saliency2)

        cds_start, cds_end = resolve_cds_boundaries(L_min, self.cds_start, self.cds_end, self.has_stop_codon)
        effective_cds_end = cds_end - 3 if self.has_stop_codon and (cds_end - cds_start) >= 3 else cds_end

        # Collect candidate segments: (start_idx, seg_len)
        candidates = []

        # 1. Candidate segments entirely within 5' UTR
        if cds_start >= self.min_k:
            for k in range(self.min_k, min(self.max_k, cds_start) + 1):
                for start in range(0, cds_start - k + 1):
                    if not any(m1[start:start+k]) and not any(m2[start:start+k]):
                        candidates.append((start, k))

        # 2. Candidate segments strictly inside CDS on codon boundaries with length multiple of 3
        cds_len = max(0, effective_cds_end - cds_start)
        min_codons = max(1, (self.min_k + 2) // 3)
        max_codons = max(min_codons, self.max_k // 3)
        
        for n_codons in range(min_codons, max_codons + 1):
            seg_len = n_codons * 3
            if seg_len > cds_len:
                continue
            for start in range(cds_start, effective_cds_end - seg_len + 1, 3):
                if not any(m1[start:start+seg_len]) and not any(m2[start:start+seg_len]):
                    candidates.append((start, seg_len))

        # 3. Candidate segments entirely within 3' UTR
        utr3_len = L_min - cds_end
        if utr3_len >= self.min_k:
            for k in range(self.min_k, min(self.max_k, utr3_len) + 1):
                for start in range(cds_end, L_min - k + 1):
                    if not any(m1[start:start+k]) and not any(m2[start:start+k]):
                        candidates.append((start, k))

        if not candidates:
            return ind1, ind2

        idx, seg_len = random.choice(candidates)

        c1_seq = list(ind1[:idx]) + list(ind2[idx:idx+seg_len]) + list(ind1[idx+seg_len:])
        c1_mask = m1[:idx] + m2[idx:idx+seg_len] + m1[idx+seg_len:]

        c2_seq = list(ind2[:idx]) + list(ind1[idx:idx+seg_len]) + list(ind2[idx+seg_len:])
        c2_mask = m2[:idx] + m1[idx:idx+seg_len] + m2[idx+seg_len:]

        c1 = creator.Individual(c1_seq)
        c1.mask = c1_mask
        c2 = creator.Individual(c2_seq)
        c2.mask = c2_mask

        return c1, c2


class XAIGuidedCrossover(BaseCrossover):
    """XAI-guided crossover strategy: exchanges gene segments based on saliency map differences."""
    def __init__(self, min_k=3, max_k=8, align_mode="left"):
        self.min_k = min_k
        self.max_k = max_k
        self.align_mode = align_mode
        self.fallback_crossover = StandardTwoPointCrossover(min_k, max_k, align_mode)

    def _repair_individual(self, receiver_ind, donor_ind, receiver_sal_full, donor_sal_full):
        rec_seq = list(receiver_ind)
        don_seq = list(donor_ind)
        rec_mask = getattr(receiver_ind, 'mask', [False]*len(receiver_ind))
        don_mask = getattr(donor_ind, 'mask', [False]*len(donor_ind))
        
        L_rec, L_don = len(rec_seq), len(don_seq)
        if L_rec == 0 or L_don == 0:
            return False, receiver_ind
            
        rec_sal = receiver_sal_full[:L_rec]
        don_sal = donor_sal_full[:L_don]
        
        L_min = min(L_rec, L_don)
        if self.align_mode == "right":
            rec_aligned_sal = rec_sal[-L_min:]
            don_aligned_sal = don_sal[-L_min:]
            rec_idx_offset = L_rec - L_min
            don_idx_offset = L_don - L_min
        else:
            rec_aligned_sal = rec_sal[:L_min]
            don_aligned_sal = don_sal[:L_min]
            rec_idx_offset = don_idx_offset = 0

        diff_map = don_aligned_sal - rec_aligned_sal
        best_gain, best_start_idx, best_len = -float('inf'), -1, -1
        
        real_max_k = min(L_min, self.max_k)
        if L_min < self.min_k:
            return False, receiver_ind

        for k in range(self.min_k, real_max_k + 1):
            gain_arr = smooth_array(diff_map, k)
            for idx in range(len(gain_arr)):
                rec_start = rec_idx_offset + idx
                don_start = don_idx_offset + idx
                if any(rec_mask[rec_start:rec_start+k]) or any(don_mask[don_start:don_start+k]):
                    continue
                    
                val = gain_arr[idx]
                if val > best_gain:
                    best_gain, best_start_idx, best_len = val, idx, k
        
        if best_gain > 0 and best_start_idx != -1:
            rec_cut_start = rec_idx_offset + best_start_idx
            rec_cut_end = rec_cut_start + best_len
            don_cut_start = don_idx_offset + best_start_idx
            don_cut_end = don_cut_start + best_len
            
            new_seq = list(receiver_ind[:rec_cut_start]) + list(donor_ind[don_cut_start:don_cut_end]) + list(receiver_ind[rec_cut_end:])
            new_mask = getattr(receiver_ind, 'mask', [False]*len(receiver_ind))[:rec_cut_start] + \
                       getattr(donor_ind, 'mask', [False]*len(donor_ind))[don_cut_start:don_cut_end] + \
                       getattr(receiver_ind, 'mask', [False]*len(receiver_ind))[rec_cut_end:]
                       
            ind = creator.Individual(new_seq)
            ind.mask = new_mask
            return True, ind
            
        return False, receiver_ind

    def __call__(self, ind1, ind2, saliency1, saliency2):
        success1, child1 = self._repair_individual(ind1, ind2, saliency1, saliency2)
        success2, child2 = self._repair_individual(ind2, ind1, saliency2, saliency1)

        # Fallback to standard two-point crossover if XAI crossover fails
        if not success1 and not success2:
            return self.fallback_crossover(ind1, ind2, saliency1, saliency2)

        return child1, child2


# =============================================================================
# Mutation Strategies
# =============================================================================
class BaseMutator:
    """Base class for mutation strategies."""
    def __call__(self, individual, alphabet, saliency=None):
        raise NotImplementedError


class StandardMutator(BaseMutator):
    """Standard random mutation."""
    def __init__(self, indpb=0.05):
        self.indpb = indpb

    def __call__(self, individual, alphabet, saliency=None):
        seq = list(individual)
        mask = getattr(individual, 'mask', [False]*len(seq))
        
        for i in range(len(seq)):
            if not mask[i] and random.random() < self.indpb:
                choices = [aa for aa in alphabet if aa != seq[i]]
                if choices:
                    seq[i] = random.choice(choices)
                
        ind = creator.Individual(seq)
        ind.mask = list(mask)
        return ind


class SynonymousMutator(BaseMutator):
    """
    Synonymous mutation operator for RNA / coding sequences.
    
    - 5' UTR (0 to cds_start) and 3' UTR (cds_end to L): Mutates individual unmasked nucleotides with prob `indpb`.
    - CDS region (cds_start to cds_end): Iterates over codons (3-mers). Mutates codon to an alternative
      synonymous codon for the same amino acid, ensuring 100% preservation of translated protein sequence.
    - Stop codon protection: If has_stop_codon is True, the terminal 3 nucleotides (stop codon) are locked and not mutated.
      If has_stop_codon is False, mutations never introduce any stop codon.
    """
    def __init__(self, indpb: float = 0.05, cds_start: Optional[int] = None, cds_end: Optional[int] = None, has_stop_codon: bool = False):
        self.indpb = indpb
        self.cds_start = cds_start
        self.cds_end = cds_end
        self.has_stop_codon = has_stop_codon

    def __call__(self, individual, alphabet, saliency=None):
        seq = list(individual)
        mask = getattr(individual, 'mask', [False] * len(seq))
        L = len(seq)
        if L == 0:
            ind = creator.Individual(seq)
            ind.mask = list(mask)
            return ind

        # Determine nucleotide style (T vs U)
        use_u = 'U' in seq or 'u' in seq
        current_alphabet = [b.replace('T', 'U') if use_u and b == 'T' else b for b in alphabet]

        # If cds_start is not defined, fall back to standard mutation across sequence
        if self.cds_start is None:
            for i in range(L):
                if not mask[i] and random.random() < self.indpb:
                    choices = [b for b in current_alphabet if b != seq[i]]
                    if choices:
                        seq[i] = random.choice(choices)
            ind = creator.Individual(seq)
            ind.mask = list(mask)
            return ind

        cds_start, cds_end = resolve_cds_boundaries(L, self.cds_start, self.cds_end, self.has_stop_codon)

        # 1. 5' UTR regular nucleotide mutation
        for i in range(0, cds_start):
            if not mask[i] and random.random() < self.indpb:
                choices = [b for b in current_alphabet if b != seq[i]]
                if choices:
                    seq[i] = random.choice(choices)

        # 2. CDS synonymous codon mutation
        # If has_stop_codon is True, lock the terminal 3 nucleotides (stop codon)
        effective_cds_end = cds_end - 3 if self.has_stop_codon and (cds_end - cds_start) >= 3 else cds_end

        for pos in range(cds_start, effective_cds_end - (effective_cds_end - cds_start) % 3, 3):
            # If any base in codon is masked, skip
            if any(mask[pos:pos+3]):
                continue

            if random.random() < self.indpb:
                codon = "".join(seq[pos:pos+3])
                synonyms = get_synonymous_codons(codon)
                # When has_stop_codon is False, strictly avoid generating premature stop codons
                if not self.has_stop_codon:
                    synonyms = [c for c in synonyms if c.upper() not in STOP_CODONS]
                if synonyms:
                    chosen = random.choice(synonyms)
                    seq[pos:pos+3] = list(chosen)

        # 3. 3' UTR regular nucleotide mutation
        for i in range(cds_end, L):
            if not mask[i] and random.random() < self.indpb:
                choices = [b for b in current_alphabet if b != seq[i]]
                if choices:
                    seq[i] = random.choice(choices)

        ind = creator.Individual(seq)
        ind.mask = list(mask)
        return ind


class XAIGuidedMutator(BaseMutator):
    """XAI-guided mutation: positions with lower saliency (less important) have higher mutation probabilities."""
    def __init__(self, base_prob=0.05, factor=3):
        self.base_prob = base_prob
        self.factor = factor

    def __call__(self, individual, alphabet, saliency):
        seq = list(individual)
        mask = getattr(individual, 'mask', [False]*len(seq))
        
        L = len(seq)
        if L == 0:
            ind = creator.Individual(seq)
            ind.mask = list(mask)
            return ind

        sal = np.asarray(saliency)[:L]
        if len(sal) < L:
            L = len(sal)

        min_val, max_val = sal.min(), sal.max()
        norm_sal = np.zeros_like(sal, dtype=float) if max_val - min_val < 1e-6 else (sal - min_val) / (max_val - min_val)

        mutation_probs = self.base_prob * self.factor * (1.0 - norm_sal)
        for i in range(L):
            if not mask[i] and random.random() < mutation_probs[i]:
                old = seq[i]
                choices = [aa for aa in alphabet if aa != old]
                if choices:
                    seq[i] = random.choice(choices)

        ind = creator.Individual(seq)
        ind.mask = list(mask)
        return ind


# =============================================================================
# Background Random Mutations (Used for Population Initialization)
# =============================================================================
class BackgroundMutations:
    """Various background mutation operations to provide diversity during population initialization."""
    
    @staticmethod
    def mutate_substitutions_masked(seq, mask, alphabet, min_k=1, max_k=5):
        s, m = list(seq), list(mask)
        valid_positions = [i for i, is_protected in enumerate(m) if not is_protected]
        if not valid_positions: return s, m
        k = min(random.randint(min_k, max_k), len(valid_positions))
        positions = random.sample(valid_positions, k=k)
        for pos in positions:
            choices = [aa for aa in alphabet if aa != s[pos]]
            if choices: s[pos] = random.choice(choices)
        return s, m

    @staticmethod
    def insertion_masked(seq, mask, alphabet, max_seq_len, min_k=1, max_k=5):
        s, m = list(seq), list(mask)
        k = random.randint(min_k, max_k)
        for _ in range(k):
            if len(s) >= max_seq_len: break
            pos = random.randrange(1 if m and m[0] else 0, len(s) + 1)
            s.insert(pos, random.choice(alphabet))
            m.insert(pos, False)
        return s, m

    @staticmethod
    def deletion_masked(seq, mask, alphabet, min_k=1, max_k=5, min_len=5):
        s, m = list(seq), list(mask)
        if len(s) <= min_len: return s, m
        for _ in range(random.randint(min_k, max_k)):
            valid_positions = [i for i in range(0, len(s)) if not m[i]]
            if not valid_positions: break
            pos = random.choice(valid_positions)
            del s[pos]
            del m[pos]
        return s, m

    @staticmethod
    def shuffle_segment_masked(seq, mask, min_len=3, max_len=8):
        s, m = list(seq), list(mask)
        L = len(s)
        seg_len = random.randint(min_len, min(max_len, L))
        i = random.randint(0, max(0, L - seg_len))
        j = i + seg_len - 1
        if any(m[i : j+1]): return s, m
        seg, m_seg = s[i : j+1], m[i : j+1]
        combined = list(zip(seg, m_seg))
        random.shuffle(combined)
        seg, m_seg = zip(*combined)
        s[i : j+1], m[i : j+1] = list(seg), list(m_seg)
        return s, m

    @staticmethod
    def reverse_segment_masked(seq, mask, min_len=3, max_len=8):
        s, m = list(seq), list(mask)
        L = len(s)
        seg_len = random.randint(min_len, min(max_len, L))
        i = random.randint(0, max(0, L - seg_len))
        j = i + seg_len - 1
        if any(m[i : j+1]): return s, m
        s[i : j+1] = s[i : j+1][::-1]
        m[i : j+1] = m[i : j+1][::-1]
        return s, m

    # -------------------------------------------------------------------------
    # RNA-specific synonymous background mutations
    # -------------------------------------------------------------------------
    @staticmethod
    def mutate_synonymous_codons_masked(seq, mask, cds_start, cds_end=None, has_stop_codon=False, min_k=1, max_k=5):
        """
        Mutate 1 to k codons in the CDS to synonymous codons, strictly preserving translated protein sequence.
        """
        s, m = list(seq), list(mask)
        L = len(s)
        start, end = resolve_cds_boundaries(L, cds_start, cds_end, has_stop_codon)
        effective_end = end - 3 if has_stop_codon and (end - start) >= 3 else end
        
        valid_codon_starts = []
        for pos in range(start, effective_end - (effective_end - start) % 3, 3):
            if not any(m[pos:pos+3]):
                codon = "".join(s[pos:pos+3])
                if get_synonymous_codons(codon):
                    valid_codon_starts.append(pos)
                    
        if not valid_codon_starts:
            return s, m

        k = min(random.randint(min_k, max_k), len(valid_codon_starts))
        chosen_positions = random.sample(valid_codon_starts, k=k)
        for pos in chosen_positions:
            codon = "".join(s[pos:pos+3])
            synonyms = get_synonymous_codons(codon)
            if not has_stop_codon:
                synonyms = [c for c in synonyms if c.upper() not in STOP_CODONS]
            if synonyms:
                chosen = random.choice(synonyms)
                s[pos:pos+3] = list(chosen)
        return s, m

    @staticmethod
    def mutate_utr_substitutions_masked(seq, mask, cds_start, cds_end=None, has_stop_codon=False, alphabet=None, min_k=1, max_k=5):
        """
        Mutate 1 to k nucleotides in 5' UTR or 3' UTR without touching CDS.
        """
        s, m = list(seq), list(mask)
        L = len(s)
        start, end = resolve_cds_boundaries(L, cds_start, cds_end, has_stop_codon)
        
        valid_positions = [i for i in range(0, start) if not m[i]] + [i for i in range(end, L) if not m[i]]
        if not valid_positions or not alphabet:
            return s, m
            
        use_u = 'U' in s or 'u' in s
        curr_alphabet = [b.replace('T', 'U') if use_u and b == 'T' else b for b in alphabet]
        
        k = min(random.randint(min_k, max_k), len(valid_positions))
        positions = random.sample(valid_positions, k=k)
        for pos in positions:
            choices = [b for b in curr_alphabet if b != s[pos]]
            if choices:
                s[pos] = random.choice(choices)
        return s, m

    @staticmethod
    def shuffle_utr_segment_masked(seq, mask, cds_start, cds_end=None, has_stop_codon=False, min_len=3, max_len=8):
        """
        Shuffle a segment confined strictly within 5' UTR or 3' UTR.
        """
        s, m = list(seq), list(mask)
        L = len(s)
        start, end = resolve_cds_boundaries(L, cds_start, cds_end, has_stop_codon)
        
        regions = []
        if start >= min_len:
            regions.append((0, start))
        if L - end >= min_len:
            regions.append((end, L))
            
        if not regions:
            return s, m
            
        reg_start, reg_end = random.choice(regions)
        reg_len = reg_end - reg_start
        seg_len = random.randint(min_len, min(max_len, reg_len))
        i = random.randint(reg_start, reg_end - seg_len)
        j = i + seg_len - 1
        
        if any(m[i:j+1]):
            return s, m
            
        seg = s[i:j+1]
        m_seg = m[i:j+1]
        combined = list(zip(seg, m_seg))
        random.shuffle(combined)
        seg, m_seg = zip(*combined)
        s[i:j+1], m[i:j+1] = list(seg), list(m_seg)
        return s, m

    @staticmethod
    def reverse_utr_segment_masked(seq, mask, cds_start, cds_end=None, has_stop_codon=False, min_len=3, max_len=8):
        """
        Reverse a segment confined strictly within 5' UTR or 3' UTR.
        """
        s, m = list(seq), list(mask)
        L = len(s)
        start, end = resolve_cds_boundaries(L, cds_start, cds_end, has_stop_codon)
        
        regions = []
        if start >= min_len:
            regions.append((0, start))
        if L - end >= min_len:
            regions.append((end, L))
            
        if not regions:
            return s, m
            
        reg_start, reg_end = random.choice(regions)
        reg_len = reg_end - reg_start
        seg_len = random.randint(min_len, min(max_len, reg_len))
        i = random.randint(reg_start, reg_end - seg_len)
        j = i + seg_len - 1
        
        if any(m[i:j+1]):
            return s, m
            
        s[i:j+1] = s[i:j+1][::-1]
        m[i:j+1] = m[i:j+1][::-1]
        return s, m

    @staticmethod
    def mutate_rna_synonymous_population_seed(seq, mask, alphabet, cds_start, cds_end=None, has_stop_codon=False):
        """
        Generate a diverse individual for population initialization:
        - Applies synonymous codon mutations in CDS.
        - Optionally applies nucleotide substitutions or shuffles in UTRs.
        - Guarantees 100% preservation of translated amino acids.
        """
        s, m = list(seq), list(mask)
        # Always mutate synonymous codons in CDS
        s, m = BackgroundMutations.mutate_synonymous_codons_masked(
            s, m, cds_start=cds_start, cds_end=cds_end, has_stop_codon=has_stop_codon, min_k=1, max_k=5
        )
        # Randomly perform UTR modifications if UTR exists
        start, end = resolve_cds_boundaries(len(s), cds_start, cds_end, has_stop_codon)
        has_utr = (start > 0) or (len(s) > end)
        if has_utr and random.random() < 0.7:
            op = random.choice(["sub", "shuffle", "reverse"])
            if op == "sub":
                s, m = BackgroundMutations.mutate_utr_substitutions_masked(
                    s, m, cds_start=cds_start, cds_end=cds_end, has_stop_codon=has_stop_codon, alphabet=alphabet
                )
            elif op == "shuffle":
                s, m = BackgroundMutations.shuffle_utr_segment_masked(
                    s, m, cds_start=cds_start, cds_end=cds_end, has_stop_codon=has_stop_codon
                )
            else:
                s, m = BackgroundMutations.reverse_utr_segment_masked(
                    s, m, cds_start=cds_start, cds_end=cds_end, has_stop_codon=has_stop_codon
                )
        return s, m


# =============================================================================
# Biochemical Motif Attractor and Protection
# =============================================================================
class BiochemicalMotifAttractor:
    """
    Biochemical motif attractor and protection operator.
    
    1. Motif Protection:
       Identifies matches of target_motif in the sequence (supporting standard IUPAC
       nucleotide ambiguity codes such as R, Y, S, W, K, M, B, D, H, V, N for DNA/RNA).
       If protect_motif is True, marks the motif region as masked (mask[idx:idx+k] = True)
       so that crossovers and mutators will not alter or disrupt it.
       
    2. Biochemical Substitution Matrix Similarity:
       - DNA/RNA: Evaluated using Transition vs Transversion weights via Bio.Align.substitution_matrices TRANS.
         For degenerate IUPAC positions, similarity is the maximum TRANS score across all allowed bases.
       - PROTEIN: Evaluated using physicochemical properties via BLOSUM62.
       - Evaluates candidate sliding windows across the sequence that are not already masked.
       
    3. Instant Attraction Trigger:
       If a candidate window's biochemical similarity exceeds threshold, the window is instantly
       resolved to a valid concrete motif sequence (preserving bases that already satisfy IUPAC
       positions and selecting the biochemically closest valid base for mismatches), and if
       protect_motif is True, locked in place.
    """
    def __init__(self, target_motif: str, seq_type: str = "DNA", threshold: float = 0.8, protect_motif: bool = True):
        self.target_motif = target_motif.strip().upper()
        self.seq_type = str(seq_type).upper()
        self.is_protein = "PROTEIN" in self.seq_type
        self.threshold = threshold
        self.protect_motif = protect_motif
        self.k = len(self.target_motif)
        
        from Bio.Align import substitution_matrices
        if self.is_protein:
            self.matrix = substitution_matrices.load("BLOSUM62")
            self.alphabet = list("ACDEFGHIKLMNPQRSTVWY")
            self._dna_allowed: List[Tuple[str, ...]] = []
            self._match_pattern = re.compile(re.escape(self.target_motif)) if self.k > 0 else None
        else:
            self.matrix = substitution_matrices.load("TRANS")
            self.alphabet = list("ACGT")
            if "RNA" in self.seq_type:
                self.target_motif = self.target_motif.replace('T', 'U')
                valid_chars = set(IUPAC_RNA.keys())
            else:
                self.target_motif = self.target_motif.replace('U', 'T')
                valid_chars = set(IUPAC_DNA.keys())

            invalid = [c for c in self.target_motif if c not in valid_chars]
            if invalid:
                raise ValueError(
                    f"Target motif '{self.target_motif}' contains invalid IUPAC characters for {self.seq_type}: {set(invalid)}"
                )

            self._dna_allowed = [IUPAC_DNA[c.replace('U', 'T')] for c in self.target_motif]
            if self.k > 0:
                regex_body = "".join(
                    f"[{''.join(bases)}]" if len(bases) > 1 else bases[0]
                    for bases in self._dna_allowed
                )
                self._match_pattern = re.compile(regex_body)
            else:
                self._match_pattern = None

        # Precompute fast dict lookup (avoids Biopython Array.__contains__ rebuilding keys() on every lookup)
        mat_alpha = self.matrix.alphabet
        self._matrix_dict = {
            (c1, c2): float(self.matrix[c1, c2])
            for c1 in mat_alpha
            for c2 in mat_alpha
        }

        # Precompute (k, 128) ASCII lookup table for O(k * L) vectorized sliding-window similarity
        self._pos_score_lut = np.zeros((self.k, 128), dtype=np.float64)
        if self.k > 0:
            if self.is_protein:
                self._norm_denom = float(self.k)
                for j, b in enumerate(self.target_motif):
                    max_s = self._matrix_dict[(b, b)]
                    min_s = min(self._matrix_dict[(x, b)] for x in self.alphabet)
                    range_s = max_s - min_s
                    if range_s > 0:
                        for code in range(128):
                            ch = chr(code)
                            curr_s = self._matrix_dict.get((ch, b), min_s)
                            self._pos_score_lut[j, code] = (curr_s - min_s) / range_s
            else:
                # In TRANS: match score is 5.0, transversion is 0.0
                self._norm_denom = float(self.k * 5.0)
                for j, allowed in enumerate(self._dna_allowed):
                    for code in range(128):
                        base_a = chr(code).upper().replace('U', 'T')
                        self._pos_score_lut[j, code] = max(
                            self._matrix_dict.get((base_a, cand), 0.0)
                            for cand in allowed
                        )
        else:
            self._norm_denom = 1.0

    def calc_similarity(self, window_seq: str) -> float:
        """
        Calculate normalized biochemical similarity (0.0 to 1.0) between window_seq and target_motif.
        """
        if len(window_seq) != self.k or self.k == 0:
            return 0.0

        lut = self._pos_score_lut
        total = 0.0
        for j, ch in enumerate(window_seq):
            code = ord(ch)
            total += lut[j, code if code < 128 else 0]
        return float(total / self._norm_denom)

    def resolve_motif_window(self, window_seq: List[str], use_u: bool = False) -> List[str]:
        """
        Resolve a candidate window into a concrete sequence matching target_motif.
        For IUPAC nucleotide codes, keeps bases that already satisfy the code and
        replaces mismatches with the biochemically closest valid base (ties broken randomly).
        """
        if self.is_protein:
            return list(self.target_motif)

        resolved: List[str] = []
        mat_dict = self._matrix_dict
        for a, allowed in zip(window_seq, self._dna_allowed):
            base_a = a.upper().replace('U', 'T')
            if base_a in allowed:
                chosen = base_a
            else:
                scored = [
                    (mat_dict.get((base_a, c), 0.0), c)
                    for c in allowed
                ]
                max_score = max(s for s, _ in scored)
                best_candidates = [c for s, c in scored if s == max_score]
                chosen = random.choice(best_candidates)
            if use_u and chosen == 'T':
                chosen = 'U'
            resolved.append(chosen)
        return resolved

    def find_match_positions(self, seq_str: str, overlapping: bool = False) -> List[int]:
        """
        Find start indices where target_motif matches in seq_str (supports IUPAC codes for DNA/RNA).
        """
        if self.k == 0 or len(seq_str) < self.k or self._match_pattern is None:
            return []
        norm = seq_str.upper() if self.is_protein else seq_str.upper().replace('U', 'T')
        if overlapping:
            return [m.start() for m in re.finditer(f"(?=({self._match_pattern.pattern}))", norm)]
        return [m.start() for m in self._match_pattern.finditer(norm)]

    def count_matches(self, seq_str: str) -> int:
        """
        Count non-overlapping occurrences of target_motif in seq_str (supports IUPAC codes for DNA/RNA).
        """
        return len(self.find_match_positions(seq_str, overlapping=False))

    def scan_and_protect_mask(self, seq_str: str, mask: List[bool]) -> List[bool]:
        """
        Scan sequence for matches of target_motif and protect them in mask.
        """
        m = list(mask)
        L = len(seq_str)
        if self.k == 0 or L < self.k or not self.protect_motif:
            return m
            
        for idx in self.find_match_positions(seq_str, overlapping=False):
            for p in range(idx, idx + self.k):
                if p < len(m):
                    m[p] = True
        return m

    def scan_and_protect(self, individual):
        """
        Scan an individual for target_motif and mark mask as protected.
        """
        seq = list(individual)
        mask = list(getattr(individual, 'mask', [False] * len(seq)))
        seq_str = "".join(seq)
        new_mask = self.scan_and_protect_mask(seq_str, mask)
        ind = creator.Individual(seq)
        ind.mask = new_mask
        return ind

    def __call__(self, individual):
        """
        Apply motif attractor and protection on individual.
        """
        seq = list(individual)
        mask = list(getattr(individual, 'mask', [False] * len(seq)))
        L = len(seq)
        if L < self.k or self.k == 0:
            ind = creator.Individual(seq)
            ind.mask = mask
            return ind

        # 1. First, protect any already matching motifs in the sequence
        seq_str = "".join(seq)
        mask = self.scan_and_protect_mask(seq_str, mask)

        # 2. Vectorized sliding window across sequence to find the best unmasked candidate window
        best_sim = -1.0
        best_idx = -1

        n_win = L - self.k + 1
        mask_arr = np.zeros(L, dtype=np.int32)
        if mask:
            m_len = min(len(mask), L)
            mask_arr[:m_len] = mask[:m_len]
        cs = np.empty(L + 1, dtype=np.int32)
        cs[0] = 0
        np.cumsum(mask_arr, out=cs[1:])
        invalid = (cs[self.k:] - cs[:-self.k]) > 0

        if not np.all(invalid):
            codes = np.frombuffer(seq_str.encode("ascii", "replace"), dtype=np.uint8)
            sims = np.zeros(n_win, dtype=np.float64)
            lut = self._pos_score_lut
            for j in range(self.k):
                sims += lut[j, codes[j : j + n_win]]
            sims /= self._norm_denom
            sims[invalid] = -1.0
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])

        # 3. If best candidate reaches or exceeds threshold, trigger instant motif formation
        if best_sim >= self.threshold and best_idx != -1:
            use_u = ("RNA" in self.seq_type) and (
                ("U" in seq or "u" in seq) or ("T" not in seq and "t" not in seq)
            )
            seq[best_idx : best_idx + self.k] = self.resolve_motif_window(
                seq[best_idx : best_idx + self.k], use_u=use_u
            )
            if self.protect_motif:
                for p in range(best_idx, best_idx + self.k):
                    mask[p] = True

        ind = creator.Individual(seq)
        ind.mask = mask
        return ind
