"""Continuous layer-distillation trainer with recovery.

Loop: draw a deterministic batch -> one teacher forward captures (X, Y) for every target layer -> each student takes
`reuse` optimiser steps -> periodic validation (per-layer best kept) -> periodic atomic checkpoint. Runs until a stop
condition (max steps / minutes / target val loss / patience) or an interrupt. Everything that advances state is a pure
function of (checkpoint, step), so resume after any failure continues exactly where the last checkpoint left off.
"""
import csv
import errno
import os
import signal
import time
import traceback

import torch

from . import backends, ckpt, data as datamod, memory
from .adapters import HybridController, capture_many, text_cfg
from .distill import layer_loss
from .errors import DistillError, LDKitError, explain
from . import ui
from .faults import Injector
from .modelio import load_model
from .session import (EXIT_DIVERGED, EXIT_GPU, EXIT_INTERRUPT, EXIT_IO, EXIT_MEMORY, EXIT_OK, EXIT_SETUP, EXIT_SOFTWARE)
from .student import build_student


class NonFinite(DistillError):
    pass


class Diverged(DistillError):
    pass


class GpuFault(LDKitError):
    pass


class DiskFull(LDKitError):
    pass


def classify(exc):
    if isinstance(exc, NonFinite):
        return "nan"
    if isinstance(exc, OSError) and getattr(exc, "errno", None) in (errno.ENOSPC, errno.EDQUOT):
        return "disk"
    m = str(exc).lower()
    oom = backends.oom_types()
    if (oom and isinstance(exc, oom)) or "out of memory" in m or "out of device memory" in m:
        return "oom"
    if any(s in m for s in ("cuda error", "cublas", "cudnn", "illegal memory access", "device-side assert",
                            "unspecified launch failure", "uncorrectable ecc", "cuda driver", "no cuda gpus",
                            "hip error", "hipblas", "miopen", "hsa_status", "rocm",                  # AMD
                            "level_zero", "level zero", "ur_result", "sycl", "dpc++", "xpu error",   # Intel / SYCL
                            "mps backend", "metal")):                                                # Apple
        return "gpu"
    return "software"


class Trainer:
    def __init__(self, sess, device_override=None):
        self.sess = sess
        self.cfg = sess.read_config()
        if device_override:
            self.cfg["model"] = dict(self.cfg["model"], device=device_override)
        self.live = ui.LiveLine()
        self.log = sess.logger(self.cfg["session"]["log_level"], live=self.live)
        self.stop_flag = None
        self.inj = Injector(self.cfg["debug"]["inject"], sess)
        self.step = self.samples = 0
        self.best_val, self.best_sd = {}, {}
        self.stale = self.plateau = self.nan_retries = self.oom_retries = 0
        self.lr = self.cfg["train"]["lr"]
        self.bs = self.cfg["train"]["batch_size"]
        self.t_start = time.time()
        self._hb = 0.0
        self._perm = {}
        self.phase = "setup"
        self.start_step = self.last_eval_step = -1
        self.last_val = {}

    # ---- setup ------------------------------------------------------------------------------------------------
    def _signals(self):
        def handler(sig, _frm):
            if self.stop_flag:  # second signal: stop now, rely on the last checkpoint
                raise KeyboardInterrupt
            self.stop_flag = signal.Signals(sig).name
            self.log.warning("received %s: finishing the current step, saving, then exiting (send again to abort now)",
                             self.stop_flag)
        for name in ("SIGINT", "SIGTERM", "SIGHUP"):
            if hasattr(signal, name):
                try:
                    signal.signal(getattr(signal, name), handler)
                except ValueError:
                    pass  # not in the main thread (tests)

    def setup(self):
        c, t = self.cfg, self.cfg["train"]
        pre = None
        if c["data"]["source"] != "random":
            v = memory.vocab_size(c["model"])
            if v:  # fail on a bad dataset/tokenizer in seconds, before loading gigabytes of weights
                self.log.info("preparing data (%s)", c["data"]["dataset"] or c["data"]["path"])
                pre = datamod.build(c, v, t["seq_len"])
        self.model, self.device = load_model(c["model"], out=self.log.info)
        info = memory.vram_free(self.device)
        self.log.info("teacher on %s (%s)%s", self.device, backends.device_name(self.device),
                      ": accelerator memory %.1f GiB free of %.1f GiB after load" % (info[0] / memory.GIB, info[1] / memory.GIB) if info else "")
        self.ctrl = HybridController(self.model, c["model"]["layers_path"], c["model"]["attn_attr"])
        self.layers = sorted(set(t["layers"]))
        for l in self.layers:
            self.ctrl.check_index(l)
        self.d_model = text_cfg(self.model).hidden_size
        self.vocab = text_cfg(self.model).vocab_size
        self.students, self.opts = {}, {}
        for l in self.layers:
            torch.manual_seed(t["seed"] + l)
            self.students[l] = build_student(self.d_model, c["student"]).to(self.device)
            self.opts[l] = torch.optim.AdamW(self.students[l].parameters(), lr=self.lr, weight_decay=t["weight_decay"])
        self.scalers = {}
        self.skipped = 0
        self.skip_run = {l: 0 for l in self.layers}      # consecutive skipped steps per layer (a layer with NaN weights must not hide behind the others)
        if t["amp"] == "fp16":     # fp16 forward/backward; the fp32 weights live only here (optimizer master copy), never in an export
            self.scalers = {l: torch.amp.GradScaler(backends.torch_type(self.device)) for l in self.layers}
        if c["data"]["source"] == "random":
            self.train_tokens = None
            g = torch.Generator().manual_seed(t["seed"] + 999)
            self.eval_tokens = torch.randint(0, self.vocab, (c["data"]["n_eval"], t["seq_len"]), generator=g)
        else:
            self.train_tokens, self.eval_tokens = pre or datamod.build(c, self.vocab, t["seq_len"])
        self.meta = {"layers": self.layers, "d_model": self.d_model, "student": {k: c["student"][k] for k in
                     ("d_state", "d_conv", "expand", "dt_rank", "chunk", "custom")}}
        self.csv = open(self.sess.f_metrics, "a", newline="")
        self.w = csv.writer(self.csv)
        if os.path.getsize(self.sess.f_metrics) == 0:
            self.w.writerow(["step", "time", "bs", "lr"] + ["loss_%d" % l for l in self.layers] + ["val_%d" % l for l in self.layers])

    def resume_or_init(self):
        self.sess.clean_temp()
        if os.path.exists(self.sess.f_best):
            try:
                b = ckpt.load(self.sess.f_best)
                self.best_val = {int(k): v for k, v in b["val"].items()}
                self.best_sd = {int(k): v for k, v in b["students"].items()}
            except ckpt.CheckpointError as e:
                self.sess.journal("best_corrupt", error=str(e))
                self.log.error("best.ldck unreadable (%s); best tracking restarts", e)
        step, obj = self.sess.latest_valid()
        if obj is None:
            self.log.info("fresh start; writing step-0 checkpoint so rollback is always possible")
            self._save()
            return
        self._restore(obj)
        st = self.sess.read_state()
        lost = max(0, st.get("step", step) - step)
        self.log.info("resumed from checkpoint step %d (%d steps since then are recomputed)", step, lost)
        self.sess.journal("resumed", from_step=step, lost_steps=lost)

    def _restore(self, obj):
        if obj["meta"] != self.meta:
            raise DistillError("checkpoint was made with a different student/layer setup",
                               hint="Student architecture and train.layers cannot change mid-session. Start a new session "
                                    "(`ldkit new`), or roll back with `ldkit rollback`.")
        self.step, self.samples = obj["step"], obj["samples_seen"]
        self.lr, self.bs = obj["lr"], obj["bs"]
        self.stale, self.plateau = obj["stale"], obj["plateau"]
        self.nan_retries = obj.get("nan_retries", 0)
        for l in self.layers:
            self.students[l].load_state_dict(obj["students"][l])
            self.opts[l].load_state_dict(obj["opt"][l])
            if self.scalers and obj.get("scaler", {}).get(l):
                self.scalers[l].load_state_dict(obj["scaler"][l])
        self.best_val = {int(k): v for k, v in obj["best_val"].items()} or self.best_val

    # ---- data -------------------------------------------------------------------------------------------------
    def batch(self):
        t = self.cfg["train"]
        if self.train_tokens is None:
            g = torch.Generator().manual_seed(t["seed"] * 7919 + self.samples)
            return torch.randint(0, self.vocab, (self.bs, t["seq_len"]), generator=g)
        n, rows = len(self.train_tokens), []
        for i in range(self.bs):
            ep, pos = divmod(self.samples + i, n)
            if ep not in self._perm:
                self._perm = {ep: torch.randperm(n, generator=torch.Generator().manual_seed(t["seed"] + ep))}
            rows.append(self.train_tokens[self._perm[ep][pos]])
        return torch.stack(rows)

    # ---- one step ---------------------------------------------------------------------------------------------
    def _lr_now(self):
        w = self.cfg["train"]["warmup"]
        return self.lr * (min(1.0, (self.step + 1) / w) if w else 1.0)

    def _forward_loss(self, l, x):
        t = self.cfg["train"]
        if t["amp"] in ("bf16", "fp16"):
            with torch.autocast(backends.torch_type(self.device), dtype=torch.bfloat16 if t["amp"] == "bf16" else torch.float16):
                return self.students[l](x)
        return self.students[l](x)

    def _note_skip(self, l, what, t):
        self.skipped += 1
        self.skip_run[l] += 1
        if self.skipped in (1, 10, 100, 1000) or self.skipped % 5000 == 0:
            self.log.warning("fp16: %s, step skipped (layer %d, step %d; %d skipped so far)", what, l, self.step, self.skipped)
        if self.skip_run[l] > 200:
            raise NonFinite("%s for %d steps in a row at step %d (layer %d)" % (what, self.skip_run[l], self.step, l))

    def _fp16_update(self, l, loss, t):
        """Loss-scaled backward and step. A step whose gradients overflow is skipped and the scale is lowered (normal for fp16);
        only a long unbroken run of skipped steps is treated as a failure."""
        sc, opt = self.scalers[l], self.opts[l]
        sc.scale(loss).backward()
        sc.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(self.students[l].parameters(), t["grad_clip"] or 1e9)
        if torch.isfinite(gn):
            self.skip_run[l] = 0
        else:
            self._note_skip(l, "gradient overflow (loss scale lowered)", t)
        sc.step(opt)       # skips the update by itself if unscale_ found inf/NaN
        sc.update()

    def train_step(self):
        t = self.cfg["train"]
        if self.inj.due("oom", self.step):
            raise RuntimeError("CUDA out of memory (injected)")
        if self.inj.due("gpu", self.step):
            raise RuntimeError("CUDA error: an illegal memory access was encountered (injected)")
        if self.inj.due("exception", self.step):
            raise ZeroDivisionError("injected software failure")
        poison = self.inj.due("nan", self.step)
        caps = capture_many(self.model, self.ctrl, self.layers, self.batch().to(self.device))
        lr = self._lr_now()
        losses = {}
        for l in self.layers:
            x, y = caps[l]
            x, y = x.float(), y.float()
            for g in self.opts[l].param_groups:
                g["lr"] = lr
            for _ in range(t["reuse"]):
                self.students[l].train()
                loss = layer_loss(self._forward_loss(l, x), y, t["loss"])
                if poison:
                    loss = loss * float("nan")
                if not torch.isfinite(loss):
                    if self.scalers:          # fp16: one overflowing batch is skipped; only a long unbroken run (or NaN weights) is a failure
                        self._note_skip(l, "loss is NaN/Inf", t)
                        break
                    raise NonFinite("loss is NaN/Inf at step %d (layer %d)" % (self.step, l))
                self.opts[l].zero_grad(set_to_none=True)
                if self.scalers:
                    self._fp16_update(l, loss, t)
                    continue
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(self.students[l].parameters(), t["grad_clip"] or 1e9)
                if not torch.isfinite(gn):
                    self.opts[l].zero_grad(set_to_none=True)
                    raise NonFinite("gradient is NaN/Inf at step %d (layer %d)" % (self.step, l))
                self.opts[l].step()
            losses[l] = float(loss.detach())
        self.samples += self.bs
        return lr, losses

    # ---- validation / best ------------------------------------------------------------------------------------
    @torch.no_grad()
    def validate(self):
        t, s = self.cfg["train"], self.cfg["session"]
        tot = {l: 0.0 for l in self.layers}
        n = 0
        bs = max(1, min(self.bs, len(self.eval_tokens)))
        for i in range(0, min(len(self.eval_tokens), bs * s["n_eval_batches"]), bs):
            caps = capture_many(self.model, self.ctrl, self.layers, self.eval_tokens[i:i + bs].to(self.device))
            for l in self.layers:
                self.students[l].eval()
                x, y = caps[l]
                tot[l] += float(layer_loss(self.students[l](x.float()), y.float(), t["loss"]))
            n += 1
        val = {l: tot[l] / n for l in self.layers}
        for l, v in val.items():  # a finite but absurd validation loss: log it loudly, the best-checkpoint logic protects the result
            b = self.best_val.get(l)
            if b and v > 10 * b:
                self.log.warning("validation spike on layer %d at step %d: %.4g vs best %.4g (lr %.2e). Best weights are safe; "
                                 "if it recurs, lower train.lr", l, self.step, v, b, self.lr)
                self.sess.journal("val_spike", layer=l, step=self.step, val=v, best=b, lr=self.lr)
        self.last_eval_step, self.last_val = self.step, val
        improved = False
        for l, v in val.items():
            if torch.isfinite(torch.tensor(v)) and v < self.best_val.get(l, float("inf")) * (1 - 1e-4):
                self.best_val[l] = v
                self.best_sd[l] = ckpt.to_cpu(self.students[l].state_dict())
                improved = True
        mean = sum(val.values()) / len(val)
        if improved:
            self.stale = self.plateau = 0
            self._write_best()
        else:
            self.stale += 1
            self.plateau += 1
            if self.plateau >= t["plateau_patience"] and self.lr > t["min_lr"]:
                self.lr = max(t["min_lr"], self.lr * t["plateau_factor"])
                self.plateau = 0
                self.log.info("plateau: lr reduced to %.2e", self.lr)
                self.sess.journal("lr_reduced", lr=self.lr, step=self.step)
        self.log.info("step %d val %s%s", self.step, " ".join("L%d=%.4f" % (l, v) for l, v in val.items()),
                      " *best*" if improved else "")
        self.sess.journal("eval", step=self.step, val=val, improved=improved)
        return val, mean

    def _write_best(self):
        ckpt.save(self.sess.f_best, {"val": self.best_val, "students": self.best_sd, "meta": self.meta, "step": self.step})

    # ---- checkpoint -------------------------------------------------------------------------------------------
    def _save(self):
        s = self.cfg["session"]
        obj = {"step": self.step, "samples_seen": self.samples, "lr": self.lr, "bs": self.bs, "stale": self.stale,
               "plateau": self.plateau, "nan_retries": self.nan_retries, "best_val": self.best_val, "meta": self.meta,
               "students": {l: m.state_dict() for l, m in self.students.items()},
               "opt": {l: o.state_dict() for l, o in self.opts.items()}}
        if self.scalers:
            obj["scaler"] = {l: sc.state_dict() for l, sc in self.scalers.items()}
        path = self.sess.ckpt_path(self.step)
        for attempt in (1, 2):
            try:
                if self.inj.due("enospc", self.step):
                    raise self.inj.disk_full()
                ckpt.save(path, obj)
                if s["verify_after_write"]:
                    ckpt.load(path)
                break
            except OSError as e:
                if classify(e) != "disk" or attempt == 2:
                    raise DiskFull("cannot write checkpoint: %s" % e,
                                   hint="Free disk space (or point session.root at a bigger disk), then `ldkit train` to resume.")
                self.log.error("disk full while saving; dropping old checkpoints and retrying once")
                self.sess.journal("disk_full", step=self.step)
                self.sess.prune(1)
            except ckpt.CheckpointError as e:
                self.sess.journal("ckpt_verify_failed", step=self.step, error=str(e))
                if attempt == 2:
                    raise
                os.replace(path, path + ".bad")
        self.sess.prune(s["keep"])
        self.sess.update_state(step=self.step, samples_seen=self.samples, lr=self.lr, bs=self.bs, last_ckpt=self.step,
                               best_val=self.best_val)
        self.sess.journal("ckpt", step=self.step, lr=self.lr, bs=self.bs)
        if self.inj.due("corrupt_latest", self.step):  # test aid: flip bytes in the checkpoint just written
            with open(path, "r+b") as f:
                f.seek(100)
                f.write(b"\xff\xfe\xfd")

    # ---- failure handling -------------------------------------------------------------------------------------
    def handle(self, exc):
        """Returns True to retry the loop iteration; raises to stop."""
        rc, kind = self.cfg["recovery"], classify(exc)
        self.sess.journal("error", kind=kind, step=self.step, error="%s: %s" % (type(exc).__name__, exc))
        if kind == "nan":
            self.nan_retries += 1
            if self.nan_retries > rc["max_nan_retries"]:
                raise Diverged("training diverged: %d consecutive NaN rollbacks" % (self.nan_retries - 1),
                               hint="Lower train.lr (e.g. 1e-4), use train.loss: mse, or check teacher activations / dtype.")
            keep = self.nan_retries
            st, obj = self.sess.latest_valid()
            if obj is None:
                raise Diverged("NaN before any checkpoint could be restored")
            bad_samples, bad_step = self.samples, self.step
            self._restore(obj)
            self.nan_retries = keep
            self.nan_progress_from = bad_step + 200       # the retry counter is cleared only after this much progress past the failure
            self.samples = max(self.samples, bad_samples) + self.bs * keep   # never replay the batch that just failed
            self.lr = max(self.cfg["train"]["min_lr"], self.lr * rc["lr_backoff"])
            self.log.warning("NaN/Inf: rolled back to step %d, lr -> %.2e (retry %d/%d)", st, self.lr, keep, rc["max_nan_retries"])
            self.sess.journal("nan_rollback", to_step=st, lr=self.lr, retry=keep)
            return True
        if kind == "oom":
            self.oom_retries += 1
            backends.empty_cache(self.device)
            if self.bs > 1 and self.oom_retries <= 20:
                self.bs = max(1, self.bs // 2)
                self.log.warning("out of memory: batch size -> %d and retrying the step", self.bs)
                self.sess.journal("oom_backoff", bs=self.bs)
                return True
            raise DistillError("out of memory even at batch size 1", hint=explain(exc))
        if kind == "gpu":
            raise GpuFault("GPU failure: %s" % exc, hint="The supervisor restarts on %s from the last checkpoint. "
                           "Check `nvidia-smi` / dmesg for Xid errors." % rc["fallback_device"])
        raise exc

    # ---- main loop --------------------------------------------------------------------------------------------
    def should_stop(self):
        s = self.cfg["stop"]
        if self.stop_flag == "low_memory":
            return "low_memory"
        if self.stop_flag:
            return "signal " + self.stop_flag
        if s["max_steps"] is not None and self.step >= s["max_steps"]:
            return "max_steps reached"
        if s["max_minutes"] is not None and (time.time() - self.t_start) / 60 >= s["max_minutes"]:
            return "max_minutes reached"
        if s["target_val_loss"] is not None and self.best_val and len(self.best_val) == len(self.layers) \
                and max(self.best_val.values()) <= s["target_val_loss"]:
            return "target_val_loss reached"
        if s["patience_evals"] is not None and self.stale >= s["patience_evals"]:
            return "no improvement for %d evaluations" % self.stale
        return None

    def status_text(self, lr, losses):
        done = self.step - self.start_step
        el = max(1e-9, time.time() - self.t_start)
        rate = done / el
        s = self.cfg["stop"]["max_steps"]
        eta = " ETA %s" % ui.fmt_duration((s - self.step) / rate) if s and rate > 0 and self.step < s else ""
        mi = backends.mem_info(self.device) if backends.is_gpu(self.device) else None
        mem = "  mem %.1fG" % ((mi[1] - mi[0]) / 2 ** 30) if mi else ""
        best = "/".join("%.3f" % self.best_val[l] for l in self.layers if l in self.best_val)
        return "step %d%s  %s  best %s  lr %.1e  %.2f it/s%s%s" % (
            self.step, "/%d" % s if s else "", " ".join("L%d %.3f" % (l, v) for l, v in losses.items()), best or "-", lr, rate, eta, mem)

    def summary(self, reason):
        done = self.step - self.start_step
        el = time.time() - self.t_start
        self.log.info("summary: %d steps this run in %s (%.2f it/s), now at step %d; best val %s", done, ui.fmt_duration(el),
                      done / el if el else 0, self.step, {l: round(v, 4) for l, v in self.best_val.items()})
        sp = self.sess.path
        if reason.startswith("no improvement"):
            if done == 0:
                self.log.warning("this session had already stopped on its patience rule, so no steps ran. To keep training: "
                                 "ldkit set %s stop.patience_evals=%d, then ldkit train %s", sp, self.cfg["stop"]["patience_evals"] * 2, sp)
            self.log.info("converged: next -> ldkit evaluate %s ; ldkit export %s student.pt ; ldkit report %s", sp, sp, sp)
        elif reason == "max_steps reached":
            self.log.info("reached the step limit: if validation was still improving, raise it: ldkit set %s stop.max_steps=%d", sp,
                          self.cfg["stop"]["max_steps"] * 2)
        elif reason.startswith("signal") or reason == "low_memory":
            self.log.info("stopped early: resume with  ldkit train %s", sp)

    def heartbeat(self, force=False):
        if force or time.time() - self._hb > 5:
            self._hb = time.time()
            self.sess.update_state(heartbeat=self._hb, step_live=self.step)
            floor = self.cfg["session"]["min_free_ram_mb"]
            ram = memory.ram_available()
            if floor and ram is not None and ram < floor * 2 ** 20 and not self.stop_flag:
                # stop cleanly (checkpoint + exit 76) before the kernel's OOM killer or swap storm takes the machine
                self.stop_flag = "low_memory"
                self.log.error("only %.0f MB of RAM left: saving and stopping before the system freezes", ram / 2 ** 20)

    def run(self):
        s = self.cfg["session"]
        self.sess.acquire()
        prev = self.sess.read_state()
        if prev.get("status") == "running":
            self.log.warning("previous run ended without a clean shutdown (crash / power loss / kill); recovering")
            self.sess.journal("unclean_shutdown_detected", last_step=prev.get("step_live"))
        code, reason = EXIT_OK, ""
        try:
            self._signals()
            self.setup()
            self.resume_or_init()
            self.phase = "train"
            self.start_step = self.step
            self.t_start = time.time()
            self.sess.update_state(status="running", reason="", pid=os.getpid(), device=self.device, started=time.time())
            self.sess.journal("start", step=self.step, device=self.device, layers=self.layers)
            self.log.info("training layers %s on %s from step %d (bs=%d lr=%.2e)", self.layers, self.device, self.step, self.bs, self.lr)
            while True:
                reason = self.should_stop()
                if reason:
                    break
                try:
                    self.inj.maybe_crash(self.step)
                    lr, losses = self.train_step()
                    if self.nan_retries and self.step >= getattr(self, "nan_progress_from", 0):
                        self.nan_retries = 0
                except (KeyboardInterrupt, SystemExit):
                    raise
                except Exception as e:
                    if self.handle(e):
                        continue
                    raise
                self.step += 1
                self.w.writerow([self.step, round(time.time() - self.t_start, 2), self.bs, "%.3e" % lr] +
                                ["%.5f" % losses[l] for l in self.layers] + [""] * len(self.layers))
                self.csv.flush()
                if self.step % s["eval_every"] == 0:
                    self.validate()
                if self.step % s["ckpt_every"] == 0:
                    self._save()
                self.heartbeat()
                if self.live.due():
                    self.live.update(self.status_text(lr, losses))
            self.live.clear()
            self.log.info("stopping: %s", reason)
            if self.step != self.last_eval_step:
                self.validate()
            self._save()
            self.summary(reason)
            code = EXIT_INTERRUPT if reason.startswith("signal") else EXIT_MEMORY if reason == "low_memory" else EXIT_OK
            self.sess.update_state(status="stopped" if code else "completed", reason=reason, step_live=self.step)
        except KeyboardInterrupt:
            code, reason = EXIT_INTERRUPT, "aborted by second interrupt (last checkpoint is intact)"
            self.sess.update_state(status="stopped", reason=reason)
        except Diverged as e:
            code, reason = EXIT_DIVERGED, str(e)
            self.sess.update_state(status="failed", reason=reason)
        except GpuFault as e:
            code, reason = EXIT_GPU, str(e)
            self.sess.update_state(status="paused", reason=reason)
        except DiskFull as e:
            code, reason = EXIT_IO, str(e)
            self.sess.update_state(status="paused", reason=reason)
        except LDKitError as e:
            code, reason = (EXIT_SETUP if self.phase == "setup" else EXIT_SOFTWARE), str(e)
            self.sess.update_state(status="failed", reason=reason)
            self.log.error("%s%s", e, ("\nhint: " + e.hint) if e.hint else "")
        except BaseException as e:
            code, reason = EXIT_SOFTWARE, "%s: %s" % (type(e).__name__, e)
            self.sess.journal("crash", traceback=traceback.format_exc())
            self.sess.update_state(status="failed", reason=reason)
            self.log.error("unexpected %s", reason, exc_info=True)
            if explain(e):
                self.log.error("hint: %s", explain(e))
        finally:
            self.live.clear()
            self.sess.journal("stop", code=code, reason=reason, step=self.step)
            try:
                self.csv.close()
            except Exception:
                pass
            self.sess.release()
        if code not in (EXIT_OK,):
            self.log.warning("exit code %d: %s", code, reason)
        return code
