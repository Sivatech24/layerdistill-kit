# layerdistill-kit (`ldkit`)

Replace attention layers of an open-source causal LLM with Mamba (selective state-space) layers, **one layer at a time**: a
small Mamba student is trained to reproduce what the frozen teacher's attention layer outputs, then swapped in. `ldkit` is a
CLI trainer around that idea: interactive setup, one folder per session, continuous training until a stop rule or Ctrl-C,
crash-safe checkpoints, rollback/resume, structured logs and a built-in diagnoser.

> **Status: alpha.** Verified on a real run (below) and on CPU by 50+ automated tests. Not yet verified on AMD, Intel or Apple
> hardware (see *GPU support*). Inference with the converted model does **not** yet use a recurrent state, so the memory/latency
> advantage of Mamba is not realised at inference time; today the tool measures *how faithfully* layers can be converted.

## Measured on a real machine
RTX 3050 8 GB, 8 GB RAM, Qwen3-1.7B (bf16, ~3.5 GB VRAM), layers 8 and 20, Wikitext-2, batch 2 x 128 tokens, one seed:

| | |
|---|---|
| training | 7,150 steps in ~45 min, stopped by the patience rule; resumed and verified afterwards |
| student loss (val, mse+cos) | layer 8: 1.69 -> 0.595, layer 20: 2.22 -> 0.404 (plateaued; lr auto-reduced 10x) |
| hybrid vs teacher (16 x 128 tokens) | perplexity 40.05 vs 40.54, KL 0.043, top-1 agreement 89.8% |
| after only 30 steps | perplexity 42.30, KL 0.122, top-1 agreement 84.7% |

Read this carefully: the evaluation set is small (about 2k tokens), so a perplexity slightly *below* the teacher's is noise,
not an improvement. KL and top-1 agreement are the meaningful numbers. About 1 in 10 next-token argmaxes still differ after
converting 2 of 28 layers, so conversion is not lossless. One validation spike (layer 20, step 1600) occurred and was absorbed
by best-checkpoint tracking; `ldkit diagnose` flags it.

## Install
```
pip install torch                      # FIRST, the build for your GPU: https://pytorch.org/get-started/locally/
pip install "layerdistill-kit[data]"   # [data] adds `datasets` for Hugging Face text
ldkit doctor                           # shows your GPU(s), dependencies, disk, atomic-write check
```
Python >= 3.9. `pip install layerdistill-kit` alone pulls the default PyTorch wheel (NVIDIA CUDA on Linux), which is wrong for
AMD/Intel GPUs: install the right torch first.

## GPU support
`ldkit` contains no vendor kernels. It runs on whatever PyTorch backend you have, through `ldkit.backends`:

| GPU | `model.device` | Needs | Status |
|---|---|---|---|
| NVIDIA | `cuda` / `auto` | CUDA build of PyTorch | **verified** (RTX 3050) |
| AMD | `cuda` / `rocm` / `auto` | ROCm build of PyTorch (Linux) | **untested**, code path shared with CUDA |
| Intel (Arc, Data Center) | `xpu` / `sycl` / `auto` | PyTorch with XPU support + oneAPI runtime (SYCL) | **untested** |
| Apple silicon | `mps` | macOS PyTorch | **untested**; memory pre-check limited |
| any CPU | `cpu` | | verified (all tests) |

Everything the student uses (linear, conv1d, einsum, cumsum, exp, softplus) is a standard op on all of these. Fused
`mamba_ssm` kernels are used only on CUDA/ROCm and only after a numerical self-check. `ldkit devices` lists what was found.
Hand-written SYCL/HIP kernels are not included; they would only matter for speed, not for running.

## Quick start
```
ldkit download Qwen/Qwen3-1.7B --dir models        # resumable, safetensors only
ldkit inspect models/Qwen3-1.7B                    # structure + "does it fit my RAM/VRAM", loads no weights
ldkit example rtx3050-8gb -o my.yaml               # bundled configs: ldkit example
ldkit train my.yaml                                # Ctrl-C saves; same command resumes
ldkit status runs/<session> ; ldkit diagnose runs/<session>
ldkit evaluate runs/<session> ; ldkit export runs/<session> student.pt
ldkit pack runs/<session> out/qwen3-hybrid     # standalone folder: AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True), needs only transformers
```
Interactive setup instead of a YAML: `ldkit new`. Custom model: `model.name: "py:my_model.py:build_model"`; custom student:
`student.custom: "my_student.py:build"` (`build(d_model, cfg)` returns a module mapping (B,L,D) -> (B,L,D)).

## Shrink: a smaller, faster student (v0.7.0)

`ldkit shrink` makes the model itself smaller, which is what distillation is for: fewer layers, fewer parameters, less VRAM, faster tokens,
the teacher's knowledge kept. The result is a plain fp16 Hugging Face folder (no custom code, no Mamba).

```
ldkit shrink runs/q06-small --model Qwen/Qwen3-0.6B --layers 14 --vocab 32000 --seq 512 --minutes 360
# -> runs/q06-small/model   (AutoModelForCausalLM.from_pretrained(path), fp16, 14 layers, 32k vocabulary)
```

* **Layers**: keeps `--layers` of the teacher's layers (first and last always), chosen by `--pick loss` (drop the layer whose removal hurts
  held-out loss least, one at a time) or `--pick uniform`; the student starts from those weights (DistilBERT-style initialisation).
* **Vocabulary** (`--vocab N`): keeps the first N byte-level BPE tokens plus special tokens, with a rebuilt tokenizer; shrinks the embedding table
  (a quarter of a 0.6B model) and the logits tensor.
* **Distillation loss**: T^2 KL(teacher || student) + CE on the real next token + (1 - cosine) between the student's hidden state after each kept
  layer and the teacher layer it was copied from (DistilBERT's triple loss, TinyBERT's layer-to-layer matching).
* fp16 autocast + loss scaling (fp32 only as the optimizer's master copy); atomic `last.pt`, Ctrl-C / SIGTERM / `--minutes` stop cleanly,
  running the same command resumes.

## Commands
`new` `train` `status` `list` `set` `rollback` `verify` `evaluate` `export` `pack` `logs` `diagnose` `report` `bundle` `inspect`
`download` `devices` `doctor` `example` `run` (one-shot demo + HTML report). `ldkit <cmd> -h` for options.

## Logs and diagnosis
Every session folder holds `logs/ldkit.log` (readable), `logs/ldkit.jsonl` (structured), `logs/errors.log` (warnings and errors
with tracebacks), `journal.jsonl` (fsync'd event record), `metrics.csv`. The terminal shows coloured lines plus one live status
line (step, losses, best, lr, it/s, ETA, GPU memory). `--log-level`, `-q`, `--json-logs`, `--no-color` control it.
* `ldkit logs <s> [--level WARNING] [--errors] [--grep X] [-f]` view, filter, follow.
* `ldkit diagnose <s>` explains failures and tuning (spikes, tiny validation set, convergence, reused data) with the next command.
* `ldkit report <s>` HTML loss curves + findings. `ldkit bundle <s>` zips logs/config/environment for a bug report (no weights; your
  home path becomes `~`).

## Failure handling (each row is covered by a test, on CPU with injected faults)
| Event | Behaviour |
|---|---|
| Power cut / `kill -9` / OOM-killer | Checkpoints are temp-file -> fsync -> rename -> fsync(dir), SHA-256 checked. Next `ldkit train` detects the dead run and resumes from the last good checkpoint, bit-for-bit identical to an uninterrupted CPU run. |
| Torn / bit-rotted checkpoint | Fails its checksum, is quarantined in `ckpt/corrupt/`, the previous one is used. |
| Ctrl-C / SIGTERM / SIGHUP | Finishes the step, validates, saves, exits 130. |
| NaN/Inf | Rolls back to the last checkpoint, lowers lr; after `max_nan_retries` stops as *diverged*. |
| Out of memory (any vendor) | Halves the batch size and retries the step. |
| GPU fault | Worker exits 75; the supervisor restarts on `recovery.fallback_device` from the last checkpoint. |
| Exception / native crash | Traceback in the journal; supervisor restarts with back-off up to `max_restarts`. |
| Bad model/data/config | Exit 78, **not retried** (retrying cannot help). |
| Disk full / low RAM | Prunes and retries once, else pauses cleanly / stops with a checkpoint (exit 76). |
| Two writers | Refused by an OS file lock. Whole-machine reboot: `deploy/ldkit-resume.service` resumes at boot. |

Exit codes: 0 ok, 2 config, 65 diverged, 70 software, 74 disk, 75 GPU, 76 low RAM, 78 setup, 130 interrupted.
`rollback --to N|previous` is reversible (newer checkpoints are set aside). `set` changes parameters between runs; the student
architecture and target layers are frozen once training starts.

## Memory safety (8 GB RAM machines)
Inspection and size checks use the `meta` device (no weights). Loading checks the fit first and refuses instead of freezing the
machine; weights stream disk -> GPU in bf16 via `accelerate`. Evaluation streams batches; datasets stream; a RAM watchdog stops
cleanly below `session.min_free_ram_mb`. 3-4B models do not fit an 8 GB card in bf16 (4-bit loading is not implemented).

## Compare teacher vs student on the same prompts

```bash
ldkit compare sessions/<name> -p "The capital of France is" -p "def fib(n):" --max-new-tokens 48
ldkit compare sessions/<name> --prompts-file my_prompts.txt --each   # blank-line separated prompts; --each tests each converted layer alone
```

Both models decode greedily on identical prompts. You get the free-run outputs side by side (first differing token) plus teacher-forced top-1 agreement, KL and NLL (the hybrid is fed the teacher's own text, the fairer measure). JSON + HTML land in `<session>/compare/`. A handful of prompts is anecdotal, not a benchmark; generation is slow (no recurrent state, `use_cache=False`).

## Prove it: quality, recall, efficiency (v0.3.0)

Three commands reuse open-source tooling instead of re-inventing it. Each runs teacher and converted model on identical inputs and writes JSON into the session folder.

```bash
S=runs/qwen3-1.7b-rtx3050
pip install "lm_eval>=0.4"                          # EleutherAI lm-evaluation-harness (MIT), only needed for `tasks`
ldkit tasks  $S --tasks arc_easy,hellaswag,piqa --limit 200   # standard benchmarks, delta vs teacher with stderr
ldkit needle $S --lengths 256,512,1024,2048 --samples 10      # needle-in-a-haystack recall (RULER-style retrieval)
ldkit bench  $S --lengths 512,1024,2048,4096                  # prefill/decode speed, peak memory, analytic cache size
ldkit compare $S --each --cache                               # prompts side by side, fast decoding
```

`--cache` / `bench` / `needle` use **recurrent-state decoding**: converted layers keep a fixed-size state while the remaining attention layers
keep their KV cache. This needs layer 0 to stay attention (otherwise they fall back to full recompute). Read the numbers honestly:
converting k of L layers can remove at most k/L of the KV cache (2 of 28 layers: under 8%), and the pure-PyTorch scan can make *prefill*
slower than fused attention. Students trained on 128-token sequences are not expected to recall across thousands of tokens; if the teacher
scores under 80% at a length, `needle` flags that length as uninformative. Not run on a real GPU yet: the CPU tests prove that cached and
full-recompute decoding give identical logits, not the speed on your hardware.

Heavier suites to plug in later: [RULER](https://github.com/NVIDIA/RULER) (Apache-2.0, multi-task long context), mamba-ssm fused kernels
(source-only on PyPI, needs a CUDA toolchain; `ldkit` uses them automatically if installed and numerically verified).

## Not done / roadmap
Recurrent-state inference (the actual Mamba memory saving), multi-seed statistics, 4-bit loading, GPU-vendor testing beyond NVIDIA,
Windows (no file lock), fused custom kernels for non-CUDA backends. License: MIT (change before publishing if you prefer another).
