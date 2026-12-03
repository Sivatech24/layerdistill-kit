"""Does ldkit work on many different model architectures? Tiny random-weight models built offline from each architecture's own
config class; see arch_models.py. (Real pretrained weights: tests/test_real_models.py, opt-in.)"""
import os
import sys

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
import arch_models as A  # noqa: E402

NAMES = list(A.ARCH)


@pytest.mark.parametrize("name", NAMES)
def test_arch_discovery_capture_distill_swap_and_cached_decoding(name):
    r = A.probe(name)
    assert r["loss_last"] < 0.8 * r["loss_first"], r           # the student really learns from the captured activations
    tol = 1e-3 * max(1.0, r["logit_scale"])
    assert r["teacher_cache_err"] < tol and r["hybrid_cache_err"] < tol, r   # recurrent-state decoding == full recompute


@pytest.mark.parametrize("name", NAMES)
def test_arch_cli_end_to_end(name, tmp_path):
    mp = A.save_model_folder(name, str(tmp_path / "model"))
    steps = A.run_cli_chain(mp, tmp_path)
    bad = [(c, rc, o[-300:]) for c, rc, o in steps if rc != 0]
    assert not bad, bad
    outs = {c: o for c, _, o in steps}
    assert "hybrid" in outs["evaluate"] and "teacher" in outs["evaluate"]
    assert "recall by length" in outs["needle"] and "converted 2 of 4 layers" in outs["bench"]


def test_bf16_model_end_to_end(tmp_path):
    mp = A.save_model_folder("llama", str(tmp_path / "model"))
    bad = [(c, rc, o[-300:]) for c, rc, o in A.run_cli_chain(mp, tmp_path, dtype="bfloat16") if rc != 0]
    assert not bad, bad


def test_converting_layer0_trains_and_falls_back_to_recompute(tmp_path):
    mp = A.save_model_folder("llama", str(tmp_path / "model"))
    steps = {c: (rc, o) for c, rc, o in A.run_cli_chain(mp, tmp_path, layers=(0, 2))}
    for c in ("train", "evaluate", "verify", "compare", "needle"):
        assert steps[c][0] == 0, (c, steps[c])
    rc, out = steps["bench"]
    assert rc != 0 and "layer 0" in out                       # a clear refusal, not a crash


def _tiny_vlm():
    from transformers import Gemma3Config, Gemma3ForConditionalGeneration, Gemma3TextConfig, SiglipVisionConfig
    tc = Gemma3TextConfig(vocab_size=A.V, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                          num_key_value_heads=2, head_dim=16, sliding_window=16, query_pre_attn_scalar=16, **A.SPECIAL)
    vc = SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, image_size=28, patch_size=14)
    torch.manual_seed(0)
    return Gemma3ForConditionalGeneration(Gemma3Config(text_config=tc, vision_config=vc, mm_tokens_per_image=4)).eval()


def test_multimodal_wrapper_picks_the_text_decoder_not_the_vision_tower(tmp_path):
    from ldkit.adapters import HybridController, text_cfg
    m = _tiny_vlm()
    ctrl = HybridController(m, None, None)
    assert "language_model" in ctrl.layers_path and "vision" not in ctrl.layers_path and ctrl.n_layers == 4
    assert text_cfg(m).hidden_size == 64
    mp = str(tmp_path / "vlm")
    m.save_pretrained(mp)
    A.make_tokenizer(mp)
    bad = [(c, rc, o[-300:]) for c, rc, o in A.run_cli_chain(mp, tmp_path) if rc != 0]
    assert not bad, bad


def test_pure_state_space_model_is_refused_with_a_clear_message():
    import transformers as T
    from ldkit.adapters import HybridController
    from ldkit.errors import LayerDiscoveryError
    m = T.MambaForCausalLM(T.MambaConfig(vocab_size=A.V, hidden_size=64, num_hidden_layers=3, state_size=8))
    with pytest.raises(LayerDiscoveryError) as e:
        HybridController(m, None, None)
    assert "no decoder blocks with a softmax-attention module" in str(e.value) and "layers_path" in e.value.hint


def test_wrong_layers_path_lists_the_candidates():
    from ldkit.adapters import HybridController
    from ldkit.errors import LayerDiscoveryError
    m = _tiny_vlm()
    with pytest.raises(LayerDiscoveryError) as e:
        HybridController(m, "model.nope", None)
    assert "language_model" in e.value.hint and "blocks" in e.value.hint


def test_hybrid_model_with_non_attention_layer_zero():
    from ldkit.adapters import HybridController
    from ldkit.errors import LayerDiscoveryError

    class Block(nn.Module):
        def __init__(self, attn):
            super().__init__()
            if attn:
                self.self_attn = nn.Linear(8, 8)
            else:
                self.mixer = nn.Linear(8, 8)

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Block(False), Block(True), Block(True), Block(False)])

    ctrl = HybridController(M(), None, None)
    assert ctrl.attn_attr == "self_attn"
    ctrl.check_index(1)
    for bad in (0, 3):
        with pytest.raises(LayerDiscoveryError):
            ctrl.check_index(bad)
