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
    BioGA-X 演化引擎的核心參數設定 (Configuration)
    統整原本散落在 main.ipynb 的全域變數，方便使用者管理與 IDE 自動補全。
    """
    # 序列與任務設定
    seq_type: SequenceType = SequenceType.PROTEIN
    max_seq_len: int = 100
    target_class: int = 1
    num_classes: int = 2
    
    # GA 基礎參數
    pop_size: int = 100
    n_gen: int = 100
    base_mut_prob: float = 0.05
    align_mode: str = "left"
    
    # 提早停止 (Early Stopping) 與 Top-K 評估參數
    top_k: int = 20
    growth_threshold: float = 0.001
    no_growth_limit: int = 3
    
    # XAI (Captum IG) 相關設定
    ig_steps: int = 30
    xai_guided_p: float = 0.5  # 決定使用 XAI引導 (Crossover/Mutation) 的機率
    
    # 硬體設備
    device: str = "cuda"  # 預設字串，後續可在 Wrapper 或 Engine 轉為 torch.device

    @property
    def alphabet(self) -> List[str]:
        """根據序列類型自動返回對應的字母表 (取代原本的 SequenceConfig)"""
        if self.seq_type == SequenceType.DNA or self.seq_type == SequenceType.RNA:
            return list("ACGT")
        elif self.seq_type == SequenceType.PROTEIN:
            return list("ACDEFGHIKLMNPQRSTVWY")
        else:
            raise ValueError(f"不支援的序列類型: {self.seq_type}")
