"""Fetch a model to disk first (resumable, safetensors only), so training loads from a local folder and a flaky network
can never break a run halfway through. Weights go disk -> GPU at load time, never through a full CPU copy."""
import os
import shutil

from .errors import LDKitError

PATTERNS = ["*.json", "*.safetensors", "*.model", "*.txt", "tokenizer*", "*.tiktoken", "*.py"]


class DownloadError(LDKitError):
    pass


def download(repo_id, target_dir="models", revision=None, out=print):
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise DownloadError("huggingface_hub is not installed", hint="pip install huggingface_hub")
    dest = os.path.join(target_dir, repo_id.split("/")[-1])
    os.makedirs(dest, exist_ok=True)
    free = shutil.disk_usage(dest).free / 2 ** 30
    if free < 8:
        raise DownloadError("only %.1f GiB free on the target disk" % free,
                            hint="A 1.7B model needs ~4 GiB (bf16 safetensors). Free space or pass --dir on a bigger disk.")
    out("downloading %s -> %s (resumable: re-run the same command if it is interrupted)" % (repo_id, dest))
    try:
        path = snapshot_download(repo_id=repo_id, local_dir=dest, revision=revision, allow_patterns=PATTERNS)
    except Exception as e:
        m = str(e).lower()
        hint = "Check the network and the model id; re-run to resume."
        if "gated" in m or "401" in m:
            hint = "Gated model: accept its license on huggingface.co and run `hf auth login`."
        elif "403" in m or "forbidden" in m or "proxy" in m:
            hint = ("Access denied: either a gated model (accept its license, `hf auth login`) or a firewall/proxy that blocks "
                    "huggingface.co. Download on another network and copy the folder.")
        raise DownloadError("download failed: %s" % e, hint=hint)
    if not any(f.endswith(".safetensors") for f in os.listdir(path)):
        raise DownloadError("no .safetensors weights found in %s" % path,
                            hint="This repo only ships .bin/.gguf weights; choose a repo with safetensors.")
    out("done. Use:  model.name: %s" % path)
    return path
