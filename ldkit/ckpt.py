"""Crash-safe files. A checkpoint is MAGIC + sha256(payload) + payload, written to a temp file, fsync'd, renamed over the
target, then the directory is fsync'd. A power cut therefore leaves either the old file or the complete new one; a torn or
bit-rotted file fails the checksum and is never loaded."""
import hashlib
import io
import os

import torch

from .errors import LDKitError

MAGIC = b"LDKC1\n"


class CheckpointError(LDKitError):
    pass


def fsync_dir(d):
    try:
        fd = os.open(d or ".", os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass  # not supported on this OS/filesystem (e.g. Windows)


def atomic_write(path, data):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    fsync_dir(os.path.dirname(path))


def to_cpu(o):
    if torch.is_tensor(o):
        return o.detach().cpu().clone()
    if isinstance(o, dict):
        return {k: to_cpu(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_cpu(v) for v in o]
    return o


def save(path, obj):
    buf = io.BytesIO()
    torch.save(to_cpu(obj), buf)
    payload = buf.getvalue()
    atomic_write(path, MAGIC + hashlib.sha256(payload).digest() + payload)


def load(path):
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as e:
        raise CheckpointError("cannot read %s: %s" % (path, e))
    n = len(MAGIC)
    if raw[:n] != MAGIC or len(raw) < n + 32:
        raise CheckpointError("%s is not a valid checkpoint (bad header / truncated)" % path)
    digest, payload = raw[n:n + 32], raw[n + 32:]
    if hashlib.sha256(payload).digest() != digest:
        raise CheckpointError("%s failed its checksum (corrupt or torn write)" % path,
                              hint="Use `ldkit verify` and `ldkit rollback`; the loader already falls back to the previous checkpoint.")
    try:
        return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    except Exception as e:
        raise CheckpointError("%s payload unreadable: %s" % (path, e))
