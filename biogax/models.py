import abc
import numpy as np
from typing import List, Union
import torch
from captum.attr import IntegratedGradients

class BaseModelWrapper(abc.ABC):
    """
    模型適配層的基礎類別 (Base Interface)
    所有要接入 BioGA-X 框架的模型都必須繼承此類別，並實作以下兩個方法。
    這確保了框架底層完全不在乎使用的是哪一種深度學習框架 (PyTorch/TensorFlow)。
    """
    
    @abc.abstractmethod
    def predict(self, sequences: List[Union[str, List[str]]]) -> np.ndarray:
        """
        給定一批序列，預測目標類別的機率。
        回傳值應該是形狀為 (BatchSize,) 的 1D numpy array。
        """
        pass

    @abc.abstractmethod
    def compute_saliency(self, sequences: List[Union[str, List[str]]]) -> np.ndarray:
        """
        給定一批序列，計算其對於目標類別的重要性分數 (Saliency Map)。
        回傳值應該是形狀為 (BatchSize, SequenceLength) 的 2D numpy array。
        """
        pass


class TorchModelWrapper(BaseModelWrapper):
    """
    PyTorch 專用的模型包裝器。
    內建序列轉 One-hot 的邏輯，並使用 Captum 計算 Integrated Gradients。
    """
    def __init__(self, model: torch.nn.Module, target_class: int, seq_len: int = 70, 
                 device: str = "cuda", batch_size: int = 128, ig_steps: int = 30):
        self.model = model.to(device)
        self.model.eval()
        self.target_class = target_class
        self.seq_len = seq_len
        self.device = device
        self.batch_size = batch_size
        self.ig_steps = ig_steps
        
        # 內建氨基酸字母表對應 (未來也可從 Config 傳入)
        self.aa_list = list('AGILMPVFWYCNSTQDEHKR')
        self.aa_to_idx = {aa: i for i, aa in enumerate(self.aa_list)}

    def _seq_to_onehot(self, seq: Union[str, List[str]]) -> np.ndarray:
        """輔助函數：將單一序列轉換為 One-hot matrix"""
        if isinstance(seq, list):
            seq = "".join(seq) # 若傳入的是 GA 個體(字元列表)，轉成字串
            
        onehot = np.zeros((20, self.seq_len), dtype=np.float32)
        for i, char in enumerate(seq[:self.seq_len]):
            if char in self.aa_to_idx:
                onehot[self.aa_to_idx[char], i] = 1.0
        return onehot

    def _prepare_batch(self, sequences: List[Union[str, List[str]]]) -> torch.Tensor:
        """輔助函數：將一批序列轉換為 PyTorch Tensor"""
        onehot_list = [self._seq_to_onehot(seq) for seq in sequences]
        X = np.stack(onehot_list)
        return torch.tensor(X, dtype=torch.float32).to(self.device)

    def predict(self, sequences: List[Union[str, List[str]]]) -> np.ndarray:
        """推論，計算出這批序列屬於 target_class 的機率"""
        scores = []
        with torch.no_grad():
            for i in range(0, len(sequences), self.batch_size):
                batch_seqs = sequences[i:i+self.batch_size]
                batch_tensor = self._prepare_batch(batch_seqs)
                
                logits = self.model(batch_tensor)
                probs = torch.softmax(logits, dim=1)[:, self.target_class]
                scores.extend(probs.cpu().numpy())
                
        return np.array(scores)

    def compute_saliency(self, sequences: List[Union[str, List[str]]]) -> np.ndarray:
        """計算這批序列的 Saliency Map (Captum IG)"""
        self.model.zero_grad()
        
        input_tensor = self._prepare_batch(sequences)
        baseline_tensor = torch.zeros_like(input_tensor).to(self.device)
        
        ig = IntegratedGradients(self.model)
        attributions, delta = ig.attribute(
            inputs=input_tensor,
            baselines=baseline_tensor,
            target=self.target_class,
            n_steps=self.ig_steps,
            return_convergence_delta=True,
            internal_batch_size=min(32, len(sequences))
        )
        
        # 依照序列維度加總 (Shape: [Batch, 20, SeqLen] -> [Batch, SeqLen])
        saliency_map = attributions.sum(dim=1)
        return saliency_map.detach().cpu().numpy()
