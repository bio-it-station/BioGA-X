import numpy as np
from dataclasses import dataclass
from enum import Enum
import abc
import inspect
from typing import Callable, List, Optional, Union
import torch
from captum.attr import IntegratedGradients
from .config import BioGAXConfig, SequenceType

# Feature extractor: takes a sequence string and returns a numpy array for a single sequence (without batch dimension)
FeatureFn = Callable[[Union[str, List[str]]], np.ndarray]


class BaseModelWrapper(abc.ABC):
    """
    Base interface for model adapters.
    All models integrated into the BioGA-X framework must inherit from this class and implement the two methods below.
    This ensures that the underlying framework is completely agnostic to the specific deep learning framework used (PyTorch/TensorFlow).
    """

    @abc.abstractmethod
    def predict(self, sequences: List[Union[str, List[str]]]) -> np.ndarray:
        """
        Given a batch of sequences, predict the probability of the target class.
        Returns a 1D numpy array of shape (BatchSize,).
        """
        pass

    @abc.abstractmethod
    def compute_saliency(self, sequences: List[Union[str, List[str]]]) -> np.ndarray:
        """
        Given a batch of sequences, compute importance scores (saliency map) for the target class.
        Returns a 2D numpy array of shape (BatchSize, SequenceLength).
        """
        pass


def _infer_num_model_inputs(model: torch.nn.Module) -> Optional[int]:
    """Attempt to infer the expected number of inputs for forward() from the model (excluding self).

    Attempts in order:
    1. TorchScript model forward.schema (present in models saved via trace/script)
    2. TorchScript model graph.inputs() (fallback when schema is unavailable)
    3. Standard nn.Module using inspect.signature to read forward parameters

    Returns None if inference fails (callers should skip verification without blocking).
    """
    try:
        schema = model.forward.schema
        return len(schema.arguments) - 1  # exclude self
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
    BioGA-X PyTorch model wrapper.
    Supports two modes:

    1. Single-input model (default, backward-compatible):
       sequence -> one-hot -> single tensor -> self.model(tensor)

    2. Multi-input model (e.g. feeding multiple branches such as one-hot / CGR matrix / codon index
       simultaneously, as in multimodal architectures like TIS-CNN):
       Pass a list of functions via `feature_extractors`, each transforming the sequence
       into a branch's numpy array. The wrapper automatically constructs the corresponding tensors
       and calls self.model(t1, t2, ..., tN).

    Example (3-input TIS-CNN model):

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

    No need to manually convert int32 arrays returned by encode_post_codons to float32—
    the wrapper automatically casts tensors according to `input_dtypes` (defaults to float32).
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
            model: PyTorch model or TorchScript model.
            config: BioGAXConfig configuration object.
            channel_first: Affects layout only for the default single-input one-hot branch:
                           - True (default): (B, C, L)
                           - False: (B, L, C)
                           This parameter is not used when feature_extractors is specified.
            feature_extractors: See class docstring above. If not provided, falls back to
                           the default single one-hot branch behavior.
            input_dtypes: Torch dtype corresponding to each branch; length must match
                           feature_extractors. Defaults to torch.float32 for all branches
                           (covers most use cases, including models storing token indices as float32).
        """
        self.config = config
        self.channel_first = channel_first
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")

        # 1. Load model and transfer to specified device
        self.model = model.to(self.device)
        self.model.eval()

        # 2. Build character-to-index mapping dictionary (using dynamic alphabet from Config)
        self.alphabet = config.alphabet
        self.num_channels = len(self.alphabet)
        self.char_to_idx = {char: idx for idx, char in enumerate(self.alphabet)}

        # Support lowercase letters (e.g. 'a', 'c', 'g', 't')
        for char in list(self.alphabet):
            self.char_to_idx[char.lower()] = self.char_to_idx[char]

        # Precompute 128-entry ASCII lookup table for vectorized one-hot encoding
        self._char_lut = np.full(128, -1, dtype=np.int32)
        for char, idx in self.char_to_idx.items():
            code = ord(char)
            if code < 128:
                self._char_lut[code] = idx

        # 3. Multi-input configuration: fallback to default behavior (single one-hot branch) if unspecified
        self.feature_extractors: List[FeatureFn] = feature_extractors or [self._seq_to_onehot]
        n_inputs = len(self.feature_extractors)

        if input_dtypes is None:
            input_dtypes = [torch.float32] * n_inputs
        if len(input_dtypes) != n_inputs:
            raise ValueError(
                f"Length of input_dtypes ({len(input_dtypes)}) must match length of feature_extractors ({n_inputs})."
            )
        self.input_dtypes = input_dtypes

        # 4. Safety check: ensure declared number of model inputs matches configuration,
        #    raising an error early instead of throwing a missing argument error during forward().
        expected = _infer_num_model_inputs(self.model)
        if expected is not None and expected != n_inputs:
            raise ValueError(
                f"Model declares {expected} inputs, but {n_inputs} feature_extractors were configured. "
                "Please provide matching encoding functions via the feature_extractors parameter."
            )

    def _seq_to_onehot(self, seq: Union[str, List[str]]) -> np.ndarray:
        """Default single-input one-hot encoding branch (preserves original behavior)."""
        if isinstance(seq, list):
            seq = "".join(seq)

        # Initialize base matrix (SeqLen, Channels)
        onehot = np.zeros((self.config.max_seq_len, self.num_channels), dtype=np.float32)
        trunc = seq[:self.config.max_seq_len]
        if trunc:
            codes = np.frombuffer(trunc.encode("ascii", "replace"), dtype=np.uint8)
            idx = self._char_lut[codes]
            valid = idx >= 0
            onehot[np.nonzero(valid)[0], idx[valid]] = 1.0

        # Transpose to (C, L) format if needed
        if self.channel_first:
            onehot = onehot.T  # Shape becomes (num_channels, max_seq_len)

        return onehot

    def _prepare_batch(self, sequences: List[Union[str, List[str]]]) -> List[torch.Tensor]:
        """
        Convert a batch of sequences into a list of tensors (one per feature_extractor).
        Each tensor has shape (Batch, *single_sequence_output_shape).
        """
        tensors = []
        for fn, dtype in zip(self.feature_extractors, self.input_dtypes):
            arrs = [np.asarray(fn(seq)) for seq in sequences]
            stacked = np.stack(arrs)
            tensors.append(torch.tensor(stacked, dtype=dtype).to(self.device))
        return tensors

    def predict(self, sequences: List[Union[str, List[str]]], batch_size: int = 128) -> np.ndarray:
        """Inference function: predict probability scores for the target class."""
        scores = []
        with torch.no_grad():
            for i in range(0, len(sequences), batch_size):
                batch_seqs = sequences[i:i + batch_size]
                batch_tensors = self._prepare_batch(batch_seqs)

                logits = self.model(*batch_tensors)

                # Automatically adapt to single output (Binary Sigmoid) or multi-class output (Multi-class Softmax)
                if logits.ndim == 1 or logits.shape[-1] == 1:
                    logits_sq = logits.squeeze(-1)
                    # If model output is already a probability in [0, 1] (e.g., last layer contains Sigmoid), do not re-apply sigmoid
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
        """Compute sequence saliency maps using Captum Integrated Gradients.

        In multi-input models, Captum only computes attributions for one target input branch,
        while other branches serve as fixed additional inputs (passed via additional_forward_args,
        participating normally in forward pass without receiving gradient attributions).
        Use `saliency_input_index` to specify which branch to analyze (default is 0,
        the first feature_extractor, which is the sole branch in single-input models).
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

        # Test model output shape to determine the target parameter for Captum attribute
        with torch.no_grad():
            sample_args = [t[:1] for t in batch_tensors]
            sample_out = self.model(*sample_args)
            is_single_output = (sample_out.ndim == 1 or sample_out.shape[-1] == 1)

        target_param = None if is_single_output else self.config.target_class

        ig = IntegratedGradients(forward_fn)

        # Compute Integrated Gradients
        attributions, _ = ig.attribute(
            inputs=target_tensor,
            baselines=baseline_tensor,
            additional_forward_args=other_tensors,
            target=target_param,
            n_steps=self.config.ig_steps,
            return_convergence_delta=True,
            internal_batch_size=max(1, len(sequences))  # Process 1 step at a time to prevent OOM without triggering Captum warning
        )

        # Sum along channel dimension according to tensor layout:
        # channel_first=True  : (B, C, L) -> sum over dim=1 (Channels)  -> (B, L)
        # channel_first=False : (B, L, C) -> sum over dim=-1 (Channels) -> (B, L)
        # Note: this summation logic is designed for (B, C, L)-like sequence branches;
        # if saliency_input_index points to a different branch shape (such as CGR matrix or codon index),
        # sum_dim may need adjustment. Verify target_tensor.shape before using results.
        # Automatically detect channel dimension: if last dimension equals num_channels (e.g. 4), sum over last dim
        if target_tensor.ndim == 3 and target_tensor.shape[-1] == self.num_channels:
            sum_dim = -1
        else:
            sum_dim = 1 if self.channel_first else -1

        saliency_map = attributions.sum(dim=sum_dim)
        sal_np = saliency_map.detach().cpu().numpy()

        # Zero-pad to max_seq_len to ensure exact alignment with GA sequence length
        if sal_np.shape[1] < self.config.max_seq_len:
            padded_sal = np.zeros((sal_np.shape[0], self.config.max_seq_len), dtype=np.float32)
            padded_sal[:, :sal_np.shape[1]] = sal_np
            return padded_sal

        return sal_np
