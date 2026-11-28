"""Accelerator abstraction. This sandbox has no GPU, so device-specific branches are exercised with stand-ins; nothing here proves
behaviour on real AMD/Intel hardware."""
import types

import pytest
import torch

from ldkit import backends, memory
from ldkit.errors import BackendError, ModelLoadError
from ldkit.trainer import classify


def test_auto_without_gpu_is_cpu_and_cpu_always_works():
    assert backends.resolve("cpu") == "cpu"
    if not (backends.has_cuda() or backends.has_xpu() or backends.has_mps()):
        assert backends.resolve("auto") == "cpu"


@pytest.mark.parametrize("name,needle", [("xpu", "oneAPI"), ("sycl", "oneAPI"), ("intel", "oneAPI"), ("mps", "Apple"),
                                         ("cuda", "PyTorch"), ("rocm", "PyTorch"), ("amd", "PyTorch")])
def test_missing_accelerator_gives_an_install_hint(name, needle, monkeypatch):
    for fn in ("has_cuda", "has_xpu", "has_mps"):
        monkeypatch.setattr(backends, fn, lambda: False)
    with pytest.raises(BackendError) as e:
        backends.resolve(name)
    assert needle in e.value.hint


def test_unknown_device_and_bad_index(monkeypatch):
    with pytest.raises(BackendError):
        backends.resolve("tpu")
    monkeypatch.setattr(backends, "has_xpu", lambda: True)
    monkeypatch.setattr(backends, "count", lambda t: 1)
    assert backends.resolve("xpu") == "xpu" and backends.resolve("xpu:0") == "xpu:0"
    with pytest.raises(BackendError):
        backends.resolve("xpu:3")


def test_auto_prefers_cuda_then_xpu(monkeypatch):
    monkeypatch.setattr(backends, "has_cuda", lambda: False)
    monkeypatch.setattr(backends, "has_xpu", lambda: True)
    monkeypatch.setattr(backends, "has_mps", lambda: True)
    assert backends.resolve("auto") == "xpu"
    monkeypatch.setattr(backends, "has_cuda", lambda: True)
    assert backends.resolve("auto") == "cuda"


def test_rocm_is_reported_as_rocm_but_uses_the_cuda_device_type(monkeypatch):
    monkeypatch.setattr(backends, "is_rocm", lambda: True)
    assert backends.kind_of("cuda:0") == "rocm" and backends.torch_type("cuda:0") == "cuda"
    assert backends.device_map_name("cuda") == "cuda:0" and backends.device_map_name("xpu") == "xpu:0"
    assert backends.device_map_name("mps") == "mps" and backends.device_map_name("cpu") == "cpu"


def test_xpu_memory_falls_back_to_properties_when_mem_get_info_is_missing(monkeypatch):
    fake = types.SimpleNamespace(get_device_properties=lambda d: types.SimpleNamespace(total_memory=16 * 2 ** 30),
                                 memory_reserved=lambda d: 4 * 2 ** 30)
    monkeypatch.setattr(backends, "_xpu", lambda: fake)
    free, total = backends.mem_info("xpu:0")
    assert total == 16 * 2 ** 30 and free == 12 * 2 ** 30


def test_mem_info_never_raises():
    monkeypatch_free = backends.mem_info("xpu:0")  # no XPU in this sandbox: must be None, not an exception
    assert monkeypatch_free is None or len(monkeypatch_free) == 2
    assert backends.mem_info("cpu") is None


def test_fit_check_is_vendor_neutral(monkeypatch):
    monkeypatch.setattr(backends, "mem_info", lambda d: (1 * 2 ** 30, 8 * 2 ** 30))
    with pytest.raises(ModelLoadError) as e:
        memory.check_fits(int(1.7e9), "float32", "xpu")
    assert "xpu-smi" in e.value.hint and "VRAM" in str(e.value)
    monkeypatch.setattr(backends, "mem_info", lambda d: None)  # backend cannot report: proceed with a note
    assert memory.check_fits(int(1.7e9), "bfloat16", "xpu")


def test_dtype_auto_follows_backend_capability(monkeypatch):
    monkeypatch.setattr(backends, "is_gpu", lambda d: True)
    monkeypatch.setattr(backends, "bf16_supported", lambda d: True)
    assert memory.resolve_dtype("auto", "xpu") == "bfloat16"
    monkeypatch.setattr(backends, "bf16_supported", lambda d: False)
    assert memory.resolve_dtype("auto", "mps") == "float16"


@pytest.mark.parametrize("msg,kind", [
    ("HIP error: invalid device function", "gpu"), ("hipErrorOutOfMemory: HIP out of memory. Tried to allocate", "oom"),
    ("UR_RESULT_ERROR_DEVICE_LOST", "gpu"), ("XPU out of memory. Tried to allocate 2 GiB", "oom"),
    ("CUDA error: an illegal memory access was encountered", "gpu"), ("CUDA out of memory", "oom"),
    ("level_zero backend failed", "gpu"), ("ZeroDivisionError: division by zero", "software")])
def test_error_classification_across_vendors(msg, kind):
    assert classify(RuntimeError(msg)) == kind


def test_bundled_examples_are_valid_configs():
    import importlib.resources as ir
    from ldkit.config import load_config
    root = ir.files("ldkit").joinpath("configs")
    names = [p.name for p in root.iterdir() if p.name.endswith(".yaml")]
    assert len(names) >= 4
    for n in names:
        with ir.as_file(root.joinpath(n)) as p:
            cfg = load_config(str(p))
            assert cfg["train"]["layers"] and cfg["stop"]["max_steps"]
