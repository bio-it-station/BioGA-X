from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

class SequenceType(str, Enum):
    DNA = "DNA"
    RNA = "RNA"
    PROTEIN = "PROTEIN"

# Standard IUPAC Nucleotide Ambiguity Codes (DNA and RNA)
IUPAC_DNA: Dict[str, Tuple[str, ...]] = {
    "A": ("A",),
    "C": ("C",),
    "G": ("G",),
    "T": ("T",),
    "R": ("A", "G"),
    "Y": ("C", "T"),
    "S": ("G", "C"),
    "W": ("A", "T"),
    "K": ("G", "T"),
    "M": ("A", "C"),
    "B": ("C", "G", "T"),
    "D": ("A", "G", "T"),
    "H": ("A", "C", "T"),
    "V": ("A", "C", "G"),
    "N": ("A", "C", "G", "T"),
}

IUPAC_RNA: Dict[str, Tuple[str, ...]] = {
    k.replace("T", "U"): tuple(b.replace("T", "U") for b in v)
    for k, v in IUPAC_DNA.items()
}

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

    # Multi-objective weights (CNN model score vs Sequence similarity)
    cnn_weight: float = 0.5   # Weight for model target score (default: 0.5)
    sim_weight: float = 0.5   # Weight for sequence similarity (default: 0.5)

    # RNA / CDS region and synonymous evolution settings
    cds_start: Optional[int] = None  # 0-indexed start position of CDS (e.g. ATG/AUG index). If None, treated without CDS boundary constraints.
    cds_end: Optional[int] = None    # Exclusive end position of CDS. If None, determined based on has_stop_codon and sequence length.
    has_stop_codon: bool = False     # Whether sequence/CDS ends with a stop codon. If True, terminal 3 nucleotides are locked (protected).
    is_synonymous: bool = True       # Whether to enforce synonymous mutations in CDS when cds_start is provided.
    
    # Motif attraction & protection settings
    target_motif: Optional[str] = None   # Target motif sequence to attract and protect (supports IUPAC nucleotide codes for DNA/RNA, e.g. 'GAATATTC', 'CANNTG', or 'RGD')
    motif_threshold: float = 0.8         # Biochemical similarity threshold (0.0 to 1.0) to trigger instant motif formation
    protect_motif: bool = True           # Whether to lock and protect formed motif from crossover/mutation

    # XAI (Captum IG) settings
    ig_steps: int = 30
    xai_guided_p: float = 0.5  # Probability of using XAI-guided operators (crossover/mutation)
    
    # Hardware device
    device: str = "cuda"  # Default string, converted to torch.device in Wrapper or Engine

    def __post_init__(self):
        if self.target_motif:
            self.target_motif = self.target_motif.strip().upper()
            if self.seq_type == SequenceType.RNA:
                self.target_motif = self.target_motif.replace('T', 'U')
                valid_chars = set(IUPAC_RNA.keys())
            elif self.seq_type == SequenceType.DNA:
                self.target_motif = self.target_motif.replace('U', 'T')
                valid_chars = set(IUPAC_DNA.keys())
            else:
                valid_chars = set(self.alphabet)
            invalid = [c for c in self.target_motif if c not in valid_chars]
            if invalid:
                raise ValueError(
                    f"Target motif '{self.target_motif}' contains invalid characters for {self.seq_type}: {set(invalid)}"
                )

    @property
    def normalized_weights(self) -> Tuple[float, float]:
        """Automatically normalizes objective weights to sum to 1.0 (w_cnn, w_sim)."""
        total = self.cnn_weight + self.sim_weight
        if total <= 0:
            return (0.5, 0.5)
        return (self.cnn_weight / total, self.sim_weight / total)

    @property
    def alphabet(self) -> List[str]:
        """Automatically returns the corresponding alphabet based on sequence type (replaces SequenceConfig)."""
        if self.seq_type == SequenceType.DNA or self.seq_type == SequenceType.RNA:
            return list("ACGT")
        elif self.seq_type == SequenceType.PROTEIN:
            return list("ACDEFGHIKLMNPQRSTVWY")
        else:
            raise ValueError(f"Unsupported sequence type: {self.seq_type}")
