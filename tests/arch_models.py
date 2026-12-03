"""Tiny randomly-initialised models of many Hugging Face architectures, built offline from each architecture's own config class.
They test plumbing (layer discovery, hooks, swap, cached decoding, the whole CLI) - they say nothing about quality on trained weights."""
import json
import os

import torch
import transformers as T

V = 320                                   # vocabulary of every tiny model (and of the tiny tokenizer)
SPECIAL = dict(pad_token_id=0, bos_token_id=None, eos_token_id=None)


def _std(cls, **kw):
    base = dict(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                max_position_embeddings=256, **SPECIAL)
    base.update(kw)
    return getattr(T, cls)(**base)


# name -> (model class name, config factory). Every entry has 4 layers and hidden size 64.
ARCH = {
    "llama": ("LlamaForCausalLM", lambda: _std("LlamaConfig")),
    "qwen2": ("Qwen2ForCausalLM", lambda: _std("Qwen2Config")),
    "qwen3": ("Qwen3ForCausalLM", lambda: _std("Qwen3Config", head_dim=16)),
    "mistral": ("MistralForCausalLM", lambda: _std("MistralConfig", sliding_window=32)),
    "gemma": ("GemmaForCausalLM", lambda: _std("GemmaConfig", head_dim=16)),
    "gemma2": ("Gemma2ForCausalLM", lambda: _std("Gemma2Config", head_dim=16, sliding_window=16, query_pre_attn_scalar=16)),
    "gemma3": ("Gemma3ForCausalLM", lambda: _std("Gemma3TextConfig", head_dim=16, sliding_window=16, query_pre_attn_scalar=16)),
    "phi3": ("Phi3ForCausalLM", lambda: _std("Phi3Config")),
    "olmo": ("OlmoForCausalLM", lambda: _std("OlmoConfig")),
    "olmo2": ("Olmo2ForCausalLM", lambda: _std("Olmo2Config")),
    "granite": ("GraniteForCausalLM", lambda: _std("GraniteConfig")),
    "stablelm": ("StableLmForCausalLM", lambda: _std("StableLmConfig")),
    "cohere": ("CohereForCausalLM", lambda: _std("CohereConfig")),
    "mixtral": ("MixtralForCausalLM", lambda: _std("MixtralConfig", num_local_experts=2, num_experts_per_tok=1)),
    "qwen3moe": ("Qwen3MoeForCausalLM", lambda: _std("Qwen3MoeConfig", head_dim=16, moe_intermediate_size=32, num_experts=4,
                                                     num_experts_per_tok=2)),
    "smollm3": ("SmolLM3ForCausalLM", lambda: _std("SmolLM3Config", head_dim=16)),
    "gpt2": ("GPT2LMHeadModel", lambda: T.GPT2Config(vocab_size=V, n_embd=64, n_layer=4, n_head=4, n_positions=256, **SPECIAL)),
    "gptj": ("GPTJForCausalLM", lambda: T.GPTJConfig(vocab_size=V, n_embd=64, n_layer=4, n_head=4, rotary_dim=16, n_positions=256, **SPECIAL)),
    "gptneox": ("GPTNeoXForCausalLM", lambda: T.GPTNeoXConfig(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                                                              num_attention_heads=4, max_position_embeddings=256, **SPECIAL)),
    "opt": ("OPTForCausalLM", lambda: T.OPTConfig(vocab_size=V, hidden_size=64, ffn_dim=128, num_hidden_layers=4, num_attention_heads=4,
                                                  max_position_embeddings=256, word_embed_proj_dim=64, **SPECIAL)),
    "falcon": ("FalconForCausalLM", lambda: T.FalconConfig(vocab_size=V, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                                                           num_kv_heads=2, max_position_embeddings=256, **SPECIAL)),
    "bloom": ("BloomForCausalLM", lambda: T.BloomConfig(vocab_size=V, hidden_size=64, n_layer=4, n_head=4, **SPECIAL)),
}


def build(name, seed=0):
    cls, make = ARCH[name]
    torch.manual_seed(seed)
    return getattr(T, cls)(make()).eval()


def make_tokenizer(path):
    """A tiny byte-level BPE tokenizer (vocab V) saved in `path`, so `AutoTokenizer.from_pretrained(path)` works offline."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from ldkit.needle import FILLER
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(FILLER * 4 + ["The secret code for amber is 12345.", "Question: What is the secret code? Answer:"],
                           trainers.BpeTrainer(vocab_size=V, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=["<eos>"]))
    fast = T.PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>", pad_token="<eos>")
    fast.save_pretrained(path)
    return fast


def save_model_folder(name, path):
    os.makedirs(path, exist_ok=True)
    build(name).save_pretrained(path)
    make_tokenizer(path)
    return path


def session_config(model_path, root, layers=(1, 2), steps=12):
    return {"model": {"name": model_path, "device": "cpu", "dtype": "float32"},
            "student": {"d_state": 8, "chunk": 4, "checkpoint": False},
            "data": {"source": "random", "n_train": 32, "n_eval": 8},
            "train": {"layers": list(layers), "batch_size": 2, "seq_len": 32, "lr": 3e-3},
            "stop": {"max_steps": steps},
            "session": {"name": "s", "root": str(root), "ckpt_every": 6, "eval_every": 6, "log_level": "ERROR", "n_eval_batches": 2}}


def write_yaml(cfg, path):
    import yaml
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f)
    return path


# ---------------------------------------------------------------------------------------------------------------------------------
def probe(name):
    """Unit-level check of one architecture. Returns a dict of measurements; raises on the first thing that does not work."""
    from ldkit import compare
    from ldkit.adapters import HybridController, capture, sanity_forward
    from ldkit.mamba import MambaBlock
    model = build(name)
    ctrl = HybridController(model, None, None)
    res = {"layers_path": ctrl.layers_path, "attn_attr": ctrl.attn_attr, "n_layers": ctrl.n_layers}
    ids = torch.randint(0, V, (2, 24))
    X, Y = capture(model, ctrl, 1, ids)
    assert X.shape == Y.shape and X.shape[-1] == 64, (X.shape, Y.shape)
    st = MambaBlock(64, d_state=8, chunk=4)
    opt = torch.optim.Adam(st.parameters(), 3e-3)
    Xd, Yd = X.detach().float(), Y.detach().float()
    first = None
    for _ in range(25):
        loss = ((st(Xd) - Yd) ** 2).mean() / (Yd ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else float(loss.detach())
    res["loss_first"], res["loss_last"] = first, float(loss.detach())
    studs = {1: st.eval(), 2: MambaBlock(64, d_state=8, chunk=4).eval()}
    with ctrl.use(studs):
        ok, shape = sanity_forward(model, ids)
    assert ok and shape == (2, 24, V)
    prompt = torch.randint(0, V, (1, 15))

    def err(use_students):
        ctx = compare.hybrid(ctrl, studs) if use_students else ctrl.use({})
        with ctx:
            gen, lg = compare.greedy_cached(model, prompt, 6, set(), ctrl if use_students else None, keep_logits=True)
        with ctrl.use(studs) if use_students else ctrl.use({}):   # reference: whole sequence recomputed, no cache
            ref = [model(input_ids=torch.cat([prompt, torch.tensor([gen[:i]], dtype=torch.long)], 1), use_cache=False).logits[0, -1]
                   for i in range(len(gen))]
        return float(max((a - b).abs().max() for a, b in zip(lg, ref))), float(torch.stack(ref).abs().max())

    res["teacher_cache_err"], _ = err(False)
    res["hybrid_cache_err"], res["logit_scale"] = err(True)
    assert not ctrl.converted()
    return res


def run_cli_chain(model_name, root, layers=(1, 2), dtype="float32", steps=12, device="cpu", lengths=(64, 96), needle_len=160):
    """Train a short session through the real CLI and then run every command on it. -> list of (command, rc, output)."""
    import contextlib
    import io
    from ldkit import cli
    cfg = session_config(model_name, root, layers, steps)
    cfg["model"].update(dtype=dtype, device=device)
    y = write_yaml(cfg, os.path.join(str(root), "c.yaml"))
    s = os.path.join(str(root), "s")
    chain = [["train", y, "--no-supervise"], ["status", s], ["evaluate", s], ["verify", s],
             ["compare", s, "-p", "The secret code is", "--max-new-tokens", "4", "--each", "--cache"],
             ["compare", s, "-p", "The secret code is", "--max-new-tokens", "4"],
             ["needle", s, "--lengths", str(needle_len), "--depths", "0.5", "--samples", "1"],
             ["bench", s, "--lengths", ",".join(map(str, lengths)), "--decode-tokens", "2", "--reps", "1"],
             ["export", s, os.path.join(str(root), "st.pt")], ["report", s]]
    out = []
    for a in chain:
        buf, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            rc = cli.main(a)
        out.append((a[0], rc, (buf.getvalue() + err.getvalue()).strip()))
        if rc != 0 and a[0] in ("train",):
            break
    return out
