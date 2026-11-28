"""Typed errors that always carry an actionable hint (printed by the CLI)."""


class LDKitError(Exception):
    exit_code = 1

    def __init__(self, message, hint=None):
        super().__init__(message)
        self.hint = hint


class ConfigError(LDKitError):
    exit_code = 2


class ModelLoadError(LDKitError):
    pass


class LayerDiscoveryError(LDKitError):
    pass


class DataError(LDKitError):
    pass


class DistillError(LDKitError):
    pass


class EvalError(LDKitError):
    pass


def explain(exc):
    """Map well-known third-party failures to a hint a user can act on (None if unknown)."""
    msg = str(exc).lower()
    name = type(exc).__name__
    if "out of memory" in msg or name == "OutOfMemoryError":
        return ("GPU/CPU memory exhausted. Lower distill.batch_size or distill.seq_len, keep student.checkpoint: true, "
                "use student.expand: 1, or choose a smaller model.")
    if "gated" in msg or "401" in msg or "403" in msg:
        return "The model is gated or private. Accept its license on the Hugging Face page and run `hf auth login`."
    if "connection" in msg or "resolve" in msg or "offline" in msg or "timed out" in msg:
        return "No route to huggingface.co. Check the network, or download the model first and set model.name to the local folder."
    if ("cuda" in msg or "hip" in msg or "xpu" in msg) and ("available" in msg or "driver" in msg):
        return "The accelerator is not usable. Run `ldkit devices`; set model.device: cpu, or fix the driver."
    return None


class BackendError(LDKitError):
    """The requested accelerator (CUDA / ROCm / Intel XPU / MPS) cannot be used."""
