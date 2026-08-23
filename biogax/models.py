import numpy as np
from dataclasses import dataclass
from enum import Enum
import abc
import inspect
from typing import Callable, List, Optional, Union
import torch
from captum.attr import IntegratedGradients
from biogax import BioGAXConfig, SequenceType

# 一個 feature extractor：吃一條序列字串，回傳「單一序列」(不含 batch 維度) 的 numpy array
FeatureFn = Callable[[Union[str, List[str]]], np.ndarray]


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


def _infer_num_model_inputs(model: torch.nn.Module) -> Optional[int]:
    """嘗試從模型本身推斷 forward() 預期的輸入數量（排除 self）。

    依序嘗試：
    1. TorchScript 模型的 forward.schema（trace/script 存出來的模型都有）
    2. TorchScript 模型的 graph.inputs()（schema 拿不到時的備援）
    3. 一般 nn.Module 用 inspect.signature 讀 forward 的參數

    都推斷不出來就回傳 None（呼叫端應該跳過檢查，不強行擋下去）。
    """
    try:
        schema = model.forward.schema
        return len(schema.arguments) - 1  # 扣掉 self
    except Exception:
        pass

    try:
        return len(list(model.graph.inputs())) - 1
    except Exception:
        pass

    try:
        sig = inspect.signature(model.forward)
        params = [
            p for name, p in sig.parameters.items()
            if name != "self" and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        return len(params)
    except Exception:
        pass

    return None


class TorchModelWrapper:
    """
    BioGA-X 專用 PyTorch 模型包裝器。
    支援兩種模式：

    1. 單輸入模型（預設，向後相容原本行為）：
       序列 -> one-hot -> 單一 tensor -> self.model(tensor)

    2. 多輸入模型（例如同一條序列要同時餵 one-hot / CGR 矩陣 / codon index
       等多個分支給模型，像 TIS-CNN 這類多模態架構）：
       透過 `feature_extractors` 傳入一個函式清單，每個函式各自把序列轉成
       一個分支的 numpy array，wrapper 會自動組成對應數量的 tensor，
       用 self.model(t1, t2, ..., tN) 呼叫。

    範例（三輸入的 TIS-CNN 模型）：

        from my_tis_cnn_adapter import onehot_pre, cgr_matrix, encode_post_codons

        feature_extractors = [
            lambda seq: onehot_pre(seq, pre=100, seq_type="RNA"),
            lambda seq: cgr_matrix(seq, grid_size=12, seq_type="RNA"),
            lambda seq: encode_post_codons(seq, pre=100, post=21, seq_type="RNA"),
        ]

        model_wrapper = TorchModelWrapper(
            model=my_model,
            config=config,
            feature_extractors=feature_extractors,
        )

    不需要自己把 encode_post_codons 回傳的 int32 array 轉成 float32——
    wrapper 在組 tensor 時會依照 `input_dtypes`（預設全部 float32）自動轉型。
    """

    def __init__(
        self,
        model: torch.nn.Module,
        config: 'BioGAXConfig',
        channel_first: bool = True,
        feature_extractors: Optional[List[FeatureFn]] = None,
        input_dtypes: Optional[List[torch.dtype]] = None,
    ):
        """
        Args:
            model: PyTorch 模型或 TorchScript 模型
            config: BioGAXConfig 設定物件
            channel_first: 只影響「預設單輸入 one-hot 分支」的排列方式：
                           - True (預設): (B, C, L)
                           - False: (B, L, C)
                           指定了 feature_extractors 時這個參數不會被用到。
            feature_extractors: 見上方 class docstring。不填就沿用舊的
                           單一 one-hot 分支行為。
            input_dtypes: 每個分支對應的 torch dtype，長度需跟
                           feature_extractors 一致。不填則全部預設
                           torch.float32（涵蓋大多數情況，包括把 token
                           index 存成 float32 的模型）。
        """
        self.config = config
        self.channel_first = channel_first
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")

        # 1. 載入模型並轉移至指定硬體設備
        self.model = model.to(self.device)
        self.model.eval()

        # 2. 建立序列編碼對應字典 (直接取用 Config 中的動態 alphabet)
        self.alphabet = config.alphabet
        self.num_channels = len(self.alphabet)
        self.char_to_idx = {char: idx for idx, char in enumerate(self.alphabet)}

        # 相容小寫字母 (e.g. 'a', 'c', 'g', 't')
        for char in list(self.alphabet):
            self.char_to_idx[char.lower()] = self.char_to_idx[char]

        # 3. 多輸入設定：沒指定就沿用舊行為（單一 one-hot 分支）
        self.feature_extractors: List[FeatureFn] = feature_extractors or [self._seq_to_onehot]
        n_inputs = len(self.feature_extractors)

        if input_dtypes is None:
            input_dtypes = [torch.float32] * n_inputs
        if len(input_dtypes) != n_inputs:
            raise ValueError(
                f"input_dtypes 長度 ({len(input_dtypes)}) 必須跟 feature_extractors 長度 ({n_inputs}) 一致。"
            )
        self.input_dtypes = input_dtypes

        # 4. 保險檢查：模型宣告需要的輸入數量跟這裡設定的是否一致，
        #    不一致就提早報錯，而不是等到 forward() 才噴 missing argument。
        expected = _infer_num_model_inputs(self.model)
        if expected is not None and expected != n_inputs:
            raise ValueError(
                f"模型宣告需要 {expected} 個輸入，但目前設定了 {n_inputs} 個 feature_extractors。"
                " 請透過 feature_extractors 參數提供對應數量、對應順序的編碼函式。"
            )

    def _seq_to_onehot(self, seq: Union[str, List[str]]) -> np.ndarray:
        """預設的單輸入 one-hot 編碼分支（沿用原本行為）"""
        if isinstance(seq, list):
            seq = "".join(seq)

        # 建立基本矩陣 (SeqLen, Channels)
        onehot = np.zeros((self.config.max_seq_len, self.num_channels), dtype=np.float32)
        for i, char in enumerate(seq[:self.config.max_seq_len]):
            if char in self.char_to_idx:
                onehot[i, self.char_to_idx[char]] = 1.0

        # 如果需要 (C, L) 格式則轉置
        if self.channel_first:
            onehot = onehot.T  # Shape 變成 (num_channels, max_seq_len)

        return onehot

    def _prepare_batch(self, sequences: List[Union[str, List[str]]]) -> List[torch.Tensor]:
        """
        將一批序列轉換成一組 tensor（每個 feature_extractor 各對應一個），
        每個 tensor 的 shape 是 (Batch, *單一序列輸出的 shape)。
        """
        tensors = []
        for fn, dtype in zip(self.feature_extractors, self.input_dtypes):
            arrs = [np.asarray(fn(seq)) for seq in sequences]
            stacked = np.stack(arrs)
            tensors.append(torch.tensor(stacked, dtype=dtype).to(self.device))
        return tensors

    def predict(self, sequences: List[Union[str, List[str]]], batch_size: int = 128) -> np.ndarray:
        """推論函數：計算序列屬於目標類別的機率分數"""
        scores = []
        with torch.no_grad():
            for i in range(0, len(sequences), batch_size):
                batch_seqs = sequences[i:i + batch_size]
                batch_tensors = self._prepare_batch(batch_seqs)

                logits = self.model(*batch_tensors)

                # 自動適應單輸出 (Binary Sigmoid) 或是多類別輸出 (Multi-class Softmax)
                if logits.ndim == 1 or logits.shape[-1] == 1:
                    logits_sq = logits.squeeze(-1)
                    # 若模型輸出已經是 [0, 1] 之間的機率值 (例如模型最後一層已含 Sigmoid)，不再重複做 sigmoid
                    if torch.all((logits_sq >= 0.0) & (logits_sq <= 1.0)):
                        probs = logits_sq
                    else:
                        probs = torch.sigmoid(logits_sq)
                else:
                    probs = torch.softmax(logits, dim=1)[:, self.config.target_class]

                scores.extend(probs.cpu().numpy())

        return np.array(scores)

    def compute_saliency(
        self,
        sequences: List[Union[str, List[str]]],
        saliency_input_index: int = 0,
    ) -> np.ndarray:
        """使用 Captum Integrated Gradients 計算序列 Saliency Map。

        多輸入模型下，Captum 只需要對「其中一個」輸入分支算歸因，
        其餘分支當成固定的輔助輸入（透過 additional_forward_args 傳入，
        正常參與 forward 計算，但不會被納入梯度歸因）。用
        `saliency_input_index` 指定要分析哪一個分支（預設 0，即
        feature_extractors 裡的第一個，單輸入模型下就是唯一的分支）。
        """
        self.model.zero_grad()
        batch_tensors = self._prepare_batch(sequences)

        target_tensor = batch_tensors[saliency_input_index]
        baseline_tensor = torch.zeros_like(target_tensor).to(self.device)
        other_tensors = tuple(
            t for idx, t in enumerate(batch_tensors) if idx != saliency_input_index
        )

        def forward_fn(x, *others):
            args = list(others)
            args.insert(saliency_input_index, x)
            return self.model(*args)

        # 測試模型輸出 shape，決定 Captum attribute 的 target 參數
        with torch.no_grad():
            sample_args = [t[:1] for t in batch_tensors]
            sample_out = self.model(*sample_args)
            is_single_output = (sample_out.ndim == 1 or sample_out.shape[-1] == 1)

        target_param = None if is_single_output else self.config.target_class

        ig = IntegratedGradients(forward_fn)

        # 計算 Integrated Gradients
        attributions, _ = ig.attribute(
            inputs=target_tensor,
            baselines=baseline_tensor,
            additional_forward_args=other_tensors,
            target=target_param,
            n_steps=self.config.ig_steps,
            return_convergence_delta=True,
            internal_batch_size=min(32, len(sequences))  # 防範 GPU OOM
        )

        # 根據排列佈局自動對 Channel 維度進行 sum 加總：
        # channel_first=True  : (B, C, L) -> 對 dim=1 (Channels) 加總 -> (B, L)
        # channel_first=False : (B, L, C) -> 對 dim=-1 (Channels) 加總 -> (B, L)
        # 注意：這個加總邏輯是針對「(B, C, L)-like 的序列分支」設計的；
        # 如果 saliency_input_index 指到的是 CGR 矩陣或 codon index 這種
        # 形狀不同的分支，這裡的 sum_dim 可能要另外調整，先確認
        # target_tensor.shape 符合預期再用回傳結果。
        # 自動判斷 Channel 維度：若最後一維長度等於 num_channels (如 4)，則對最後一維 Sum
        if target_tensor.ndim == 3 and target_tensor.shape[-1] == self.num_channels:
            sum_dim = -1
        else:
            sum_dim = 1 if self.channel_first else -1

        saliency_map = attributions.sum(dim=sum_dim)
        sal_np = saliency_map.detach().cpu().numpy()

        # 自動零補齊 (Padding) 至 max_seq_len，確保與 GA 序列長度完全對齊
        if sal_np.shape[1] < self.config.max_seq_len:
            padded_sal = np.zeros((sal_np.shape[0], self.config.max_seq_len), dtype=np.float32)
            padded_sal[:, :sal_np.shape[1]] = sal_np
            return padded_sal

        return sal_np
