"""ldkit shrink: layer + vocabulary pruning, distillation, plain-HF fp16 export (CPU, tiny model)."""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import arch_models as A  # noqa: E402


def _folder(tmp_path):
    mp = A.save_model_folder("qwen3", str(tmp_path / "teacher"))
    from ldkit.needle import FILLER
    with open(tmp_path / "text.txt", "w") as f:
        f.write(" ".join(FILLER * 60))
    return mp, str(tmp_path / "text.txt")


def test_prune_tokenizer_round_trips_and_maps_ids(tmp_path):
    from transformers import AutoTokenizer
    from ldkit.shrink import prune_tokenizer
    mp, _ = _folder(tmp_path)
    old_of, dropped = prune_tokenizer(mp, str(tmp_path / "tk"), 280)
    tok = AutoTokenizer.from_pretrained(str(tmp_path / "tk"))
    ids = tok("Hello world, the secret code is 12345 ünï")["input_ids"]
    assert max(ids) < len(old_of) and tok.decode(ids) == "Hello world, the secret code is 12345 ünï"
    assert old_of[:280] == list(range(280)) and dropped >= 0


def test_shrink_end_to_end_and_reload(tmp_path):
    from transformers import AutoModelForCausalLM
    from ldkit.shrink import shrink
    mp, text = _folder(tmp_path)
    work = str(tmp_path / "w")
    res = shrink(work, mp, layers=2, pick="loss", vocab=290, data=("file:" + text,), n_seq=40, seq_len=32, bs=2, accum=1, lr=1e-3, steps=8,
                 eval_every=4, ckpt_every=4, device="cpu", eval_windows=4, pick_windows=4, out=lambda m: None)
    assert res["export_check_top1"] > 0.95
    assert res["kept_layers"][0] == 0 and res["kept_layers"][-1] == 3 and len(res["kept_layers"]) == 2
    assert res["student_params"] < res["teacher_params"] and res["vocab"] < res["teacher_vocab"]
    m = AutoModelForCausalLM.from_pretrained(res["export_dir"], dtype=torch.float16)
    assert m.config.num_hidden_layers == 2 and m.config.vocab_size == res["vocab"]
    assert {p.dtype for p in m.parameters()} == {torch.float16}
    for f in ("config.json", "model.safetensors", "tokenizer.json"):
        assert os.path.exists(os.path.join(res["export_dir"], f))
    # resume: same plan, continues from last.pt, no new training needed
    res2 = shrink(work, steps=8, device="cpu", out=lambda m: None)
    assert res2["steps"] == 8 and res2["kept_layers"] == res["kept_layers"]


def test_uniform_pick_keeps_first_and_last():
    from ldkit.shrink import pick_layers

    class C:  # only config.num_hidden_layers is needed for the uniform choice
        num_hidden_layers = 28

    class M:
        config = C()
    keep, _ = pick_layers(M(), 14, "uniform", None, 1, "cpu")
    assert keep[0] == 0 and keep[-1] == 27 and len(keep) == 14 and keep == sorted(set(keep))


def test_a_broken_data_source_is_skipped_when_another_works(tmp_path):
    from transformers import AutoTokenizer
    from ldkit.shrink import build_pool
    mp, text = _folder(tmp_path)
    msgs = []
    pool = build_pool(AutoTokenizer.from_pretrained(mp), ["file:/nonexistent/x.txt", "file:" + text], 20, 32, msgs.append)
    assert pool.shape[1] == 32 and any("skipped" in m for m in msgs)


def test_fast_teacher_head_matches_the_full_logits(tmp_path):
    from ldkit.shrink import _load_lm, teacher_out
    mp, _ = _folder(tmp_path)
    T = _load_lm(mp, torch.float32, "cpu")
    idx = torch.tensor(list(range(0, 300, 2)))
    x = torch.randint(0, 300, (2, 12))
    fast, hs = teacher_out(T, x, idx, hidden=True)
    full = T(input_ids=x, use_cache=False).logits.index_select(-1, idx)
    assert torch.allclose(fast, full, atol=1e-4) and len(hs) == T.config.num_hidden_layers + 1


def test_resume_applies_a_new_learning_rate(tmp_path):
    from ldkit.shrink import shrink
    mp, text = _folder(tmp_path)
    work = str(tmp_path / "w2")
    kw = dict(device="cpu", out=lambda m: None)
    shrink(work, mp, layers=2, pick="uniform", vocab=290, data=("file:" + text,), n_seq=40, seq_len=32, bs=2, accum=1, steps=4, eval_every=2,
            ckpt_every=2, eval_windows=4, pick_windows=4, lr=1e-3, **kw)
    shrink(work, steps=6, lr=5e-4, **kw)
    assert json.load(open(os.path.join(work, "shrink.json")))["lr"] == 5e-4


def test_ctrl_c_saves_and_still_exports_the_best_weights(tmp_path):
    from ldkit.shrink import shrink
    mp, text = _folder(tmp_path)

    def out(m):
        if m.startswith("eval step"):
            raise KeyboardInterrupt
    res = shrink(str(tmp_path / "w3"), mp, layers=2, pick="uniform", vocab=290, data=("file:" + text,), n_seq=40, seq_len=32, bs=2, accum=1, steps=20,
                 eval_every=2, ckpt_every=2, device="cpu", eval_windows=4, pick_windows=4, out=out)
    assert res["stopped"] == "interrupted" and res["export_check_top1"] > 0.95
