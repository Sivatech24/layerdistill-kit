"""Opt-in: run the whole CLI chain on REAL pretrained weights. Needs network (or a local copy) and some RAM.

    LDKIT_REAL_MODELS="HuggingFaceTB/SmolLM2-135M,Qwen/Qwen2.5-0.5B" pytest tests/test_real_models.py -v -s
    LDKIT_REAL_DEVICE=cuda   (default cpu)    LDKIT_REAL_DTYPE=bfloat16   (default float32)

Training uses random tokens (no dataset download) for a few steps: it checks that loading, hooks, swap, decoding and every command work
on the real architecture, not that the students are good."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import arch_models as A  # noqa: E402

MODELS = [m.strip() for m in os.environ.get("LDKIT_REAL_MODELS", "").split(",") if m.strip()]


@pytest.mark.skipif(not MODELS, reason="set LDKIT_REAL_MODELS to a comma-separated list of model ids or folders")
@pytest.mark.parametrize("model", MODELS or ["none"])
def test_real_model_end_to_end(model, tmp_path):
    from ldkit.adapters import HybridController
    from ldkit import memory
    n = HybridController(memory.meta_model({"name": model}), None, None).n_layers
    layers = (n // 3, n // 2)
    steps = A.run_cli_chain(model, tmp_path, layers=layers, dtype=os.environ.get("LDKIT_REAL_DTYPE", "float32"),
                            device=os.environ.get("LDKIT_REAL_DEVICE", "cpu"), steps=10, lengths=(64, 128), needle_len=192)
    for c, rc, out in steps:
        print("\n== %s rc=%s\n%s" % (c, rc, out[-400:]))
    bad = [(c, rc) for c, rc, _ in steps if rc != 0]
    assert not bad, bad
