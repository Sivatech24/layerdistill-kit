# ldkit – a small DistillKit-style tool for attention → Mamba layer distillation

Take an open-source 1–4B causal LM, replace chosen attention layers with Mamba (selective-SSM) students distilled
layer-by-layer from the frozen teacher, and get a report: perplexity, KL/top-1 agreement vs the teacher, latency, and
decode-cache size. This is the Hugging Face front-end of the LayerDistill project (the C/C++/CUDA toolkit lives in
`layerdistill-native`; this tool is pure PyTorch so it runs on a Kaggle T4, Ubuntu or CPU).

## Run
    pip install -e .[test]            # torch, transformers, pyyaml
    ldkit run configs/tiny_demo.yaml  # no download, ~10 s on CPU, writes runs/tiny_demo/{results.json,report.html}
    ldkit run configs/qwen3-1.7b.yaml # real model (needs internet; pip install datasets)
    ldkit run configs/qwen3-4b.yaml   # or configs/smollm3-3b.yaml
    ldkit run cfg.yaml --set distill.steps=50 --set model.device=cpu
    pytest -q tests                   # 11 tests

## How it works
1. Load the model; locate decoder layers and `self_attn` (override with `model.layers_path` / `model.attn_attr`).
2. Capture each target layer's attention input/output from the teacher with forward hooks (cached once, teacher frozen).
3. Train a `MambaBlock` (portable chunked selective scan; uses `mamba_ssm` automatically if installed and it passes a
   one-time numerical check) with normalised MSE + cosine loss.
4. Swap students in non-destructively (originals are kept; `restore_exact` in the report proves restoring is bit-exact),
   evaluate, repeat per sweep entry (`sweep.layers`, `sweep.combos`).
Errors carry hints (`error:` / `hint:`), e.g. gated model, no network, OOM, NaN loss, bad layer index, bad config key.

## Honest status
* Verified here: unit tests and a full run on a **random-weight tiny model** (mechanics only: scan == reference,
  causality, loss drops, swap/restore exact, CLI, report). On random weights the perplexity numbers are meaningless.
* **Not verified: real 2–4B models.** The sandbox had no Hugging Face access and no GPU. The configs are untested on
  Qwen3-1.7B/4B and SmolLM3-3B; layer indices assume 28/36-layer models. Expect to tune `lr`, `steps`, `seq_len`.
* Evaluation is teacher-forced with `use_cache=False` (a swapped layer does not populate the KV cache), so latency is
  prefill latency with a pure-PyTorch scan and is not a decode benchmark. Cache sizes are analytic.
* Student math is fp32; peak memory on a 4B model is dominated by the model itself plus cached activations.
* Only standard softmax-attention layers can be targets; hybrid models (Granite 4, Nemotron-H) already contain SSM layers.

---
# Session trainer (`ldkit new / train / status / rollback ...`)

    ldkit doctor                     # CUDA, dependencies, disk, atomic-write check
    ldkit inspect Qwen/Qwen3-1.7B    # layers, attention type, KV bytes: pick conversion targets
    ldkit new                        # wizard: model (HF id / folder / your .py) -> student params -> stop rules -> folder
    ldkit train runs/session         # trains continuously; resumes automatically; Ctrl-C = save and exit
    ldkit train cfg.yaml             # same, creating the session from a config
    ldkit status runs/session        # state, best loss, checkpoints, recent events
    ldkit set runs/session train.lr=0.0005 stop.max_steps=100000   # tune between runs
    ldkit rollback runs/session --to 200      # or --to previous; newer checkpoints are set aside, not deleted
    ldkit verify|evaluate|export runs/session # checksums / hybrid-vs-teacher metrics / student weights (.pt, .safetensors)

## Standalone model folder (`ldkit pack`)
    ldkit pack runs/session out/qwen3-hybrid --dtype bfloat16     # config + weights + tokenizer + loader code
    AutoModelForCausalLM.from_pretrained("out/qwen3-hybrid", trust_remote_code=True)   # needs only transformers + torch, not ldkit
The folder holds the whole hybrid model (the base model is a separate download and is not modified), a loader class, and
`ldkit_hybrid.json` (provenance and sha256 of every file). `pack` reloads it with plain transformers and compares logits with
ldkit's own hybrid before it finishes. Limits: text-only models whose classes ship with `transformers`, built-in Mamba student,
one prompt at a time (no padded batches), no beam search.

Custom model: `model.name: "py:my_model.py:build_model"` (returns an HF-style causal LM). Custom student:
`student.custom: "my_student.py:build"` where `build(d_model, cfg)` returns a module mapping (B,L,D)->(B,L,D).

Stops when: `stop.max_steps`, `max_minutes`, every layer's val loss <= `target_val_loss`, `patience_evals` evaluations
without improvement, or Ctrl-C/SIGTERM. The best student per layer (by validation loss) is kept in `best.ldck`.

## Session folder
`session.json` config · `state.json` status machine · `journal.jsonl` fsync'd event log · `metrics.csv` · `logs/ldkit.log`
(rotating) · `ckpt/step-*.ldck` · `best.ldck` · `lock`. Exit codes: 0 ok, 2 config, 65 diverged, 70 software, 74 disk/IO,
75 GPU fault, 130 interrupted.

## Failure handling (each row has a test in tests/test_recovery.py)
| Event | What happens |
|---|---|
| Power cut / `kill -9` / OOM-killer | Checkpoints are written temp -> fsync -> rename -> fsync(dir) with a SHA-256 header, so a file is old or complete, never half. Next `ldkit train` detects the dead run (state says running, lock free), resumes from the last good checkpoint. Resume is bit-for-bit the same as an uninterrupted run on CPU (tested). |
| Torn / bit-rotted checkpoint | Fails its checksum, is moved to `ckpt/corrupt/`, the previous one is used. |
| Ctrl-C / SIGTERM / SIGHUP | Finishes the step, validates, saves, exits 130. A second signal aborts at once (last checkpoint stays valid). |
| NaN/Inf loss or gradient | Update is skipped, state rolled back to the last checkpoint, lr x `lr_backoff`; after `max_nan_retries` it stops as *diverged* (65). |
| CUDA out of memory | Cache cleared, batch size halved, step retried (persisted in the checkpoint). |
| GPU fault (Xid, illegal access, device assert) | A wedged CUDA context cannot be repaired in-process, so the worker exits 75 and the supervisor restarts it on `recovery.fallback_device` from the last checkpoint. |
| Software exception / native crash | Traceback goes to the journal; the supervisor restarts up to `max_restarts` with back-off, then gives up with a clear message. |
| Disk full | Old checkpoints are pruned and the save retried once; otherwise the run is paused (74) with a hint, not corrupted. |
| Two processes on one session | Refused by an OS file lock (released automatically if the holder dies). |
| Whole machine down | Nothing in-process can help; use `deploy/ldkit-resume.service` so the session resumes at boot. |

`ldkit train` does not allow changing the student architecture or target layers once a session has trained (checkpoints
depend on them); other parameters can be changed with `ldkit set` while stopped.
Fault injection for your own testing: `debug.inject: ["nan@15", "oom@8", "gpu@12", "crash@25", "enospc@20", "exception@5"]`.

## CUDA, honestly
Training runs on the GPU through PyTorch's CUDA kernels (`model.device: auto`, optional `train.amp: bf16`), and uses
`mamba_ssm`'s fused scan if installed and numerically verified. **This was only executed on CPU here**: there is no GPU
in the build sandbox, so the CUDA paths and the GPU-fault fallback are untested on real hardware (the logic is covered with
injected faults). The student's hot loop is the selective scan; a custom C++/CUDA scan kernel (reusing the kernels in
`layerdistill-native`) is the planned acceleration, not part of this release. Windows is untested (no file lock there).


---
# 8 GB RAM + RTX 3050 (8 GB VRAM): what changed and how to run

**Why `ldkit inspect Qwen/Qwen3-1.7B` froze the machine:** it loaded the *whole model in float32 on the CPU* (1.7B x 4 B = 7+ GB,
plus conversion copies) just to print its layer count. On 8 GB of RAM that means swap-thrashing / the OOM killer, which takes
VS Code down with it. Fixed:

* `inspect` and every size check now build the model on PyTorch's `meta` device: structure and parameter count with **no
  weights allocated** (a few MB). It prints whether the model fits your RAM/VRAM before anything is loaded.
* Loading checks the fit first and **refuses with a hint instead of attempting an impossible load**.
* Weights go **disk -> GPU directly** (`device_map`, needs `accelerate`), in bf16 (`model.dtype: auto` = bf16 on RTX 30xx), never
  as a full copy in CPU RAM. `ldkit download` saves the model to a local folder first (resumable, safetensors only).
* Evaluation no longer stores full-vocabulary logits (150k x tokens) for teacher and hybrid in RAM; it streams batch by batch.
* Dataset loading is streamed and bounded. A RAM watchdog stops the run cleanly (checkpoint, exit 76) if free RAM drops under
  `session.min_free_ram_mb`.
* **Numerical bug found and fixed on the way:** the portable Mamba scan had a backward pass that overflowed to NaN once the
  step size grew (finite loss, NaN gradients), so training wasted time in NaN rollbacks. It now uses an exact, stable chunked scan
  (regression tests included).

    pip install -e .                         # installs torch, transformers>=4.51, accelerate, ...
    ldkit doctor                             # confirms the GPU and bf16
    ldkit download Qwen/Qwen3-1.7B --dir models
    ldkit inspect models/Qwen3-1.7B          # no weights loaded; shows the fit verdict
    ldkit train configs/rtx3050-8gb.yaml

Budget on the 3050: Qwen3-1.7B in bf16 is ~4 GB of VRAM, leaving ~3.5 GB for students/activations; the config uses batch 2,
length 128, `chunk: 4`, activation checkpointing. If you see "out of memory" the trainer halves the batch by itself. 3-4B models do
not fit an 8 GB card in bf16 (4-bit loading is not implemented).
VS Code: `.vscode/launch.json` has debug entries for inspect/train/status; `runs/` and `models/` are excluded from search/watchers.
