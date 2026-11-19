"""Token batches for distillation and evaluation."""
import torch

from .errors import DataError


def _tokenizer(model_name):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(model_name)
    except Exception as e:
        raise DataError("cannot load tokenizer for '%s': %s" % (model_name, e),
                        hint="Text data needs the model's tokenizer; use data.source: random for the tiny model.")


LEGACY_DATASETS = {"wikitext": "Salesforce/wikitext"}  # canonical (namespace-less) ids were removed from the hub


def _chunk(ids, seq_len, n):
    ids = torch.tensor(ids, dtype=torch.long)
    k = len(ids) // seq_len
    if k < n:
        raise DataError("only %d sequences of %d tokens available, need %d" % (k, seq_len, n),
                        hint="Provide more text or lower data.n_train/n_eval/seq_len.")
    return ids[:k * seq_len].view(k, seq_len)[:n]


def build(cfg, vocab_size, seq_len):
    dc, n = cfg["data"], cfg["data"]["n_train"] + cfg["data"]["n_eval"]
    g = torch.Generator().manual_seed(cfg["distill"]["seed"])
    if dc["source"] == "random":
        data = torch.randint(0, vocab_size, (n, seq_len), generator=g)
    else:
        tok = _tokenizer(cfg["model"]["name"])
        budget = int(n * seq_len * 6 * 1.3) + 1000  # ~6 chars/token with margin
        if dc["source"] == "file":
            try:
                with open(dc["path"], encoding="utf-8", errors="replace") as f:
                    text = f.read(budget)  # only as many characters as the token budget can use
            except OSError as e:
                raise DataError("cannot read %s: %s" % (dc["path"], e), hint="Check data.path.")
        else:
            try:
                from datasets import load_dataset
                name = LEGACY_DATASETS.get(dc["dataset"], dc["dataset"])
                ds = load_dataset(name, dc.get("dataset_config"), split=dc["split"], streaming=True)  # never materialises the dataset
                parts, size = [], 0
                for r in ds:
                    t = r[dc["text_field"]]
                    parts.append(t)
                    size += len(t)
                    if size >= budget:
                        break
                text = "\n\n".join(parts)
            except Exception as e:
                raise DataError("cannot load dataset %s: %s" % (dc["dataset"], e),
                                hint="Dataset ids are namespace/name (e.g. Salesforce/wikitext). Also check data.dataset_config, split, text_field, "
                                     "and `pip install datasets`. To avoid the network: data.source: file with data.path.")
        data = _chunk(tok(text)["input_ids"], seq_len, n)
    if int(data.max()) >= vocab_size:
        raise DataError("token id %d >= model vocab %d" % (int(data.max()), vocab_size))
    return data[:dc["n_train"]], data[dc["n_train"]:]
