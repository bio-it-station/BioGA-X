import numpy as np
import random
from deap import creator

def smooth_array(arr, window_size):
    kernel = np.ones(window_size)
    return np.convolve(arr, kernel, mode='valid')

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
