import os
import sys
import torch

# Filter out ~/.local user site-packages from sys.path to prevent old/conflicting
# user-installed packages (e.g. protobuf) from shadowing conda environment packages.
sys.path = [p for p in sys.path if not ("/.local/" in p and "/site-packages" in p)]

# ---------------------------------------------------------------------------
# Helper Functions & Validation
# ---------------------------------------------------------------------------

def is_torchscript(model_path: str) -> bool:
    """Check if the provided file is a valid TorchScript model."""
    try:
        torch.jit.load(model_path, map_location="cpu")
        return True
    except Exception:
        return False


def validate_pytorch_file(model_path: str) -> object:
    """Validate PyTorch file to ensure it contains architecture + weights,

    not just state_dict.
    """
    try:
        loaded = torch.load(model_path, map_location="cpu")
    except Exception as e:
        raise ValueError(
            f"Failed to load PyTorch file '{model_path}': {e}"
        ) from e

    # Check if loaded object is only a state_dict (weights-only dict)
    if isinstance(loaded, dict) and not isinstance(
        loaded, torch.nn.Module
    ):
        if any(
            isinstance(v, torch.Tensor) for v in loaded.values()
        ) or "state_dict" in loaded:
            raise ValueError(
                f"Validation Error: '{model_path}' appears to be a weights-only file (state_dict). "
                "Both model architecture and weights are required."
            )

    if not isinstance(loaded, torch.nn.Module):
        raise ValueError(
            f"Validation Error: Loaded object from '{model_path}' is not a PyTorch Module or TorchScript model."
        )

    return loaded


def _convert_tf_to_onnx(tf_model_path: str, temp_onnx_path: str) -> None:
    """Convert TensorFlow (.h5 / SavedModel) to ONNX using tf2onnx."""
    try:
        import numpy as np
        # Restore numpy aliases removed in numpy>=1.24 that tf2onnx still expects.
        if not hasattr(np, "bool"):
            np.bool = bool
        if not hasattr(np, "object"):
            np.object = object
        if not hasattr(np, "int"):
            np.int = int

        # Quiet TF/absl logs. Must be set before `import tensorflow`.
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")
        try:
            import absl.logging
            absl.logging.set_verbosity(absl.logging.ERROR)
        except ImportError:
            pass

        import tf2onnx
    except ImportError as e:
        raise ImportError(
            "Failed to import TensorFlow/tf2onnx (or one of their dependencies). "
            "If they're already installed, this is likely a dependency version "
            "conflict (e.g. protobuf) rather than a missing package. "
            f"Original error: {e}"
        ) from e

    print(f"[Biogax] Loading TensorFlow/Keras model from '{tf_model_path}'...")
    try:
        keras_model = tf.keras.models.load_model(tf_model_path)
    except Exception as e:
        raise ValueError(
            f"Failed to load TensorFlow model from '{tf_model_path}'. "
            "Ensure the file contains full architecture and weights: "
            f"{e}"
        ) from e

    # Build a TensorSpec per model input, so any number of inputs is supported.
    input_signature = [
        tf.TensorSpec(inp.shape, inp.dtype, name=inp.name.split(":")[0])
        for inp in keras_model.inputs
    ]
    print(f"[Biogax] Detected {len(input_signature)} input(s): {input_signature}")

    print("[Biogax] Converting Keras model to ONNX...")
    model_proto, _ = tf2onnx.convert.from_keras(
        keras_model, input_signature=input_signature, output_path=temp_onnx_path
    )
    if not os.path.exists(temp_onnx_path):
        raise RuntimeError("Failed to generate intermediate ONNX file.")


# ---------------------------------------------------------------------------
# ONNX -> PyTorch (supports any number of inputs)
# ---------------------------------------------------------------------------

# Common ONNX TensorProto.DataType -> torch dtype mapping
_ONNX_DTYPE_TO_TORCH = {
    1: torch.float32,   # FLOAT
    2: torch.uint8,     # UINT8
    3: torch.int8,      # INT8
    5: torch.int16,     # INT16
    6: torch.int32,     # INT32
    7: torch.int64,     # INT64
    9: torch.bool,      # BOOL
    10: torch.float16,  # FLOAT16
    11: torch.float64,  # DOUBLE
    16: torch.bfloat16, # BFLOAT16
}


def _build_dummy_inputs_from_onnx(onnx_path: str, vocab_size: int = 100) -> tuple:
    """Read the ONNX graph's real inputs (excluding weight initializers) and
    build dummy tensors matching each input's shape/dtype, for tracing.

    Values are always generated in [0, vocab_size) and cast to each input's
    dtype. This is harmless for plain numeric inputs (images, one-hot, etc.)
    and avoids out-of-range errors when an input feeds an embedding/gather
    op, even if that input's dtype is float rather than int.
    """
    import onnx

    model = onnx.load(onnx_path)
    initializer_names = {init.name for init in model.graph.initializer}

    dummy_inputs = []
    for inp in model.graph.input:
        if inp.name in initializer_names:
            continue  # weight, not an actual input

        dims = [
            d.dim_value if d.dim_value > 0 else 1
            for d in inp.type.tensor_type.shape.dim
        ] or [1]

        torch_dtype = _ONNX_DTYPE_TO_TORCH.get(
            inp.type.tensor_type.elem_type, torch.float32
        )
        tensor = torch.randint(0, vocab_size, dims).to(torch_dtype)

        print(f"[Biogax]   input '{inp.name}': shape={dims}, dtype={torch_dtype}")
        dummy_inputs.append(tensor)

    if not dummy_inputs:
        raise RuntimeError(f"No non-weight inputs found in ONNX graph '{onnx_path}'.")

    return tuple(dummy_inputs)


def _convert_onnx_to_pt(onnx_path: str, output_pt_path: str, vocab_size: int = 100) -> None:
    """Convert an ONNX model (any number of inputs) to TorchScript .pt via onnx2torch."""

    try:
        from onnx2torch import convert
    except ImportError as e:
        raise ImportError(
            f"Failed to import onnx2torch (or one of its dependencies). Original error: {e}"
        ) from e

    print(f"[Biogax] Converting ONNX model from '{onnx_path}' to PyTorch...")
    pt_model = convert(onnx_path)
    pt_model.eval()

    print("[Biogax] Building dummy inputs from ONNX graph for tracing...")
    dummy_inputs = _build_dummy_inputs_from_onnx(onnx_path, vocab_size=vocab_size)

    print(f"[Biogax] Tracing PyTorch model into TorchScript (.pt) with {len(dummy_inputs)} input(s)...")
    traced_model = torch.jit.trace(pt_model, dummy_inputs)
    traced_model.save(output_pt_path)


# ---------------------------------------------------------------------------
# Core Function for Jupyter Notebook API
# ---------------------------------------------------------------------------


def convert_to_pt(
    input_path: str,
    output_path: str = "converted_model.pt",
    config: object = None,
    input_shape: tuple = None,
    dtype: torch.dtype = torch.float32,
    is_token_input: bool = None,
    vocab_size: int = None,
) -> str:
    """Convert a model file (.pth, .h5, SavedModel, .onnx) to a self-contained

    TorchScript (.pt) file that can be loaded without the original model class.

    Parameters:
    -----------
    input_path : str
        Path to the input model file or directory.
    output_path : str
        Path to save the generated .pt file (default: 'converted_model.pt').
    config : object, optional
        Convenience object to supply input_shape/vocab_size in one go instead
        of passing them individually. Reads:
          - config.max_seq_len -> input_shape = (1, max_seq_len)
          - config.alphabet    -> vocab_size = len(alphabet), and sets
                                   is_token_input = True
        Any input_shape / vocab_size / is_token_input passed explicitly takes
        priority; config only fills in what's missing.
    input_shape : tuple, optional
        Only used for the .pth/.pt (non-TorchScript) branch, since those files
        don't carry input shape info the way ONNX does. Defaults to
        (1, 3, 224, 224) if not given (directly or via config).
    dtype : torch.dtype
        Only used for the .pth/.pt branch (default: torch.float32).
    is_token_input : bool, optional
        Only used for the .pth/.pt branch. True means the input is a discrete
        token id.
    vocab_size : int, optional
        Upper bound for generating dummy trace inputs, used across all
        formats (see `_build_dummy_inputs_from_onnx`). Defaults to 100.

    For .h5 / SavedModel / .onnx, input shape and dtype are read automatically
    from the model itself, with automatic multi-input support — usually only
    input_path and output_path are needed.

    Returns:
    --------
    str : Path to the ready-to-use TorchScript (.pt) model file.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"Input file or directory not found: '{input_path}'"
        )

    # Fill in unset params from config (explicit args always win)
    if config is not None:
        if input_shape is None and hasattr(config, "max_seq_len"):
            input_shape = (1, config.max_seq_len)
        if vocab_size is None and hasattr(config, "alphabet"):
            vocab_size = len(config.alphabet)
        if is_token_input is None and hasattr(config, "alphabet"):
            is_token_input = True

    # Fall back to defaults if still unset
    if input_shape is None:
        input_shape = (1, 3, 224, 224)
    if vocab_size is None:
        vocab_size = 100
    if is_token_input is None:
        is_token_input = False

    # 1. Check if the file is already a valid TorchScript (.pt)
    if is_torchscript(input_path):
        print(
            f"[Biogax] '{input_path}' is already a valid TorchScript (.pt) file. Ready to use!"
        )
        return input_path

    # 2. PyTorch (.pth / .pt non-scripted) — no auto-detected input info, needs manual shape
    if input_path.endswith((".pth", ".pt")):
        print(f"[Biogax] Validating PyTorch model file '{input_path}'...")
        pt_model = validate_pytorch_file(input_path)
        pt_model.eval()

        if is_token_input:
            dummy_input = torch.randint(0, vocab_size, input_shape, dtype=torch.long)
        else:
            dummy_input = torch.randn(*input_shape, dtype=dtype)

        print("[Biogax] Tracing PyTorch model into TorchScript (.pt)...")
        traced_model = torch.jit.trace(pt_model, dummy_input)
        traced_model.save(output_path)
        print(
            f"[Biogax] SUCCESS: Saved TorchScript model to '{output_path}'."
        )
        return output_path

    # 3. TensorFlow / Keras (.h5 / SavedModel folder) — fully automatic, multi-input
    elif input_path.endswith(".h5") or os.path.isdir(input_path):
        temp_onnx = "temp_intermediate_model.onnx"
        try:
            _convert_tf_to_onnx(input_path, temp_onnx)
            _convert_onnx_to_pt(temp_onnx, output_path, vocab_size=vocab_size)
            print(
                f"[Biogax] SUCCESS: Converted TensorFlow model to TorchScript at '{output_path}'."
            )
            return output_path
        finally:
            if os.path.exists(temp_onnx):
                os.remove(temp_onnx)

    # 4. Standalone ONNX (.onnx) — fully automatic, multi-input
    elif input_path.endswith(".onnx"):
        _convert_onnx_to_pt(input_path, output_path, vocab_size=vocab_size)
        print(
            f"[Biogax] SUCCESS: Converted ONNX model to TorchScript at '{output_path}'."
        )
        return output_path

    else:
        raise ValueError(
            f"Unsupported file format for '{input_path}'. "
            "Supported formats: .pt, .pth, .h5, ONNX, or TensorFlow SavedModel folder."
        )