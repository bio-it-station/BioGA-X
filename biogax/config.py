from dataclasses import dataclass
from enum import Enum
from typing import List

class SequenceType(str, Enum):
    DNA = "DNA"
    RNA = "RNA"
    PROTEIN = "PROTEIN"

@dataclass
class BioGAXConfig:
    """
    Core configuration for the BioGA-X evolution engine.
    Consolidates global variables originally scattered across notebooks for easier management and IDE auto-completion.
    """
    # Sequence and task settings
    seq_type: SequenceType = SequenceType.PROTEIN
    max_seq_len: int = 100
    target_class: int = 1
    num_classes: int = 2
    
    # Basic GA parameters
    pop_size: int = 100
    n_gen: int = 100
    base_mut_prob: float = 0.05
    align_mode: str = "left"
    
    # Early stopping and Top-K evaluation parameters
    top_k: int = 20
    growth_threshold: float = 0.001
    no_growth_limit: int = 3
    
    # XAI (Captum IG) settings
    ig_steps: int = 30
    xai_guided_p: float = 0.5  # Probability of using XAI-guided operators (crossover/mutation)
    
    # Hardware device
    device: str = "cuda"  # Default string, converted to torch.device in Wrapper or Engine

    @property
    def alphabet(self) -> List[str]:
        """Automatically returns the corresponding alphabet based on sequence type (replaces SequenceConfig)."""
        if self.seq_type == SequenceType.DNA or self.seq_type == SequenceType.RNA:
            return list("ACGT")
        elif self.seq_type == SequenceType.PROTEIN:
            return list("ACDEFGHIKLMNPQRSTVWY")
        else:
            raise ValueError(f"Unsupported sequence type: {self.seq_type}")
