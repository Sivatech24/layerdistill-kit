"""A session is one folder that holds everything about one training run:

    <root>/<name>/
        session.json      config snapshot (editable only through `ldkit set`)
        state.json        status machine, step, lr, batch size, pid, heartbeat (atomic)
        journal.jsonl     append-only, fsync'd event log (start/ckpt/eval/rollback/error/stop)
        metrics.csv       per-step losses
        logs/ldkit.log    rotating human log
        ckpt/step-*.ldck  periodic checkpoints (checksummed); rolled_back/ and corrupt/ keep what was set aside
        best.ldck         best student weights per layer (by validation loss)
        lock              flock: held by the live worker; the OS drops it if the process dies, however it dies
"""
import json
import logging
import logging.handlers
import os
import re
import time

try:
    import fcntl
except ImportError:  # Windows: no lock, single-writer is then the user's responsibility
    fcntl = None

from . import ckpt
from .errors import LDKitError

EXIT_OK, EXIT_CONFIG, EXIT_DIVERGED, EXIT_SOFTWARE, EXIT_IO, EXIT_GPU, EXIT_MEMORY, EXIT_SETUP, EXIT_INTERRUPT = 0, 2, 65, 70, 74, 75, 76, 78, 130
# EXIT_SETUP: model/data/config could not be prepared. Retrying cannot help, so the supervisor must not retry.
NO_RESTART = (EXIT_OK, EXIT_CONFIG, EXIT_DIVERGED, EXIT_MEMORY, EXIT_SETUP, EXIT_INTERRUPT)


class SessionError(LDKitError):
    pass


class SessionBusy(SessionError):
    pass


_STEP_RE = re.compile(r"^step-(\d+)\.ldck$")


class Session:
    def __init__(self, path):
        self.path = os.path.abspath(path)
        j = lambda *p: os.path.join(self.path, *p)
        self.f_cfg, self.f_state, self.f_journal = j("session.json"), j("state.json"), j("journal.jsonl")
        self.f_metrics, self.f_lock, self.f_best = j("metrics.csv"), j("lock"), j("best.ldck")
        self.f_healed, self.f_selection = j("healed.ldck"), j("selection.json")
        self.d_ckpt, self.d_logs = j("ckpt"), j("logs")
        self._lock_fd = None
        self._jfd = None

    # ---- lifecycle -------------------------------------------------------------------------------------------
    @classmethod
    def create(cls, root, name, cfg):
        s = cls(os.path.join(root, name))
        if os.path.exists(s.f_cfg):
            raise SessionError("session '%s' already exists" % s.path,
                               hint="Resume it with `ldkit train %s`, or choose another name." % s.path)
        for d in (s.path, s.d_ckpt, s.d_logs):
            os.makedirs(d, exist_ok=True)
        s.write_config(cfg)
        s.write_state({"status": "created", "step": 0, "samples_seen": 0, "restarts": 0, "faults_fired": []})
        s.journal("created", name=name)
        return s

    @classmethod
    def open(cls, path):
        s = cls(path)
        if not os.path.isfile(s.f_cfg):
            raise SessionError("'%s' is not a session folder (no session.json)" % path,
                               hint="Create one with `ldkit new`, or run `ldkit list` to find sessions.")
        os.makedirs(s.d_ckpt, exist_ok=True)
        os.makedirs(s.d_logs, exist_ok=True)
        return s

    # ---- config / state --------------------------------------------------------------------------------------
    def read_config(self):
        try:
            with open(self.f_cfg) as f:
                return json.load(f)
        except (OSError, ValueError) as e:
            raise SessionError("session.json unreadable: %s" % e, hint="Restore it from your backup or recreate the session.")

    def write_config(self, cfg):
        ckpt.atomic_write(self.f_cfg, json.dumps(cfg, indent=1, default=str).encode())

    def read_state(self):
        try:
            with open(self.f_state) as f:
                return json.load(f)
        except FileNotFoundError:
            return {}
        except ValueError:
            # a torn write is impossible (atomic replace) but a hand-edit or disk fault is not; state is
            # reconstructible from the checkpoints, so do not stop the run for it.
            self.journal("state_unreadable_reset")
            return {"status": "unknown", "step": 0, "samples_seen": 0, "restarts": 0, "faults_fired": []}

    def write_state(self, st):
        ckpt.atomic_write(self.f_state, json.dumps(st, indent=1).encode())

    def update_state(self, **kw):
        st = self.read_state()
        st.update(kw)
        self.write_state(st)
        return st

    # ---- journal ---------------------------------------------------------------------------------------------
    def journal(self, event, **kw):
        rec = {"t": round(time.time(), 3), "event": event, "pid": os.getpid()}
        rec.update(kw)
        line = (json.dumps(rec, default=str) + "\n").encode()
        try:
            if self._jfd is None:
                self._jfd = os.open(self.f_journal, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            os.write(self._jfd, line)
            os.fsync(self._jfd)
        except OSError:
            pass  # a full disk must not take the run down; the human log and state still exist

    def read_journal(self, last=None):
        out = []
        try:
            with open(self.f_journal, "rb") as f:
                for raw in f:
                    try:
                        out.append(json.loads(raw))
                    except ValueError:
                        continue  # torn final line after a power cut
        except OSError:
            pass
        return out[-last:] if last else out

    def logger(self, level="INFO", console=True, files=True, live=None):
        """Three files + console. ldkit.log (readable), ldkit.jsonl (structured, for tools), errors.log (WARNING+ with
        tracebacks, the first place to look). LDKIT_LOG_LEVEL / LDKIT_LOG_FORMAT=json override the config for one run."""
        from . import ui
        level = os.environ.get("LDKIT_LOG_LEVEL", level)
        lg = logging.getLogger("ldkit.%s" % self.path)
        lg.setLevel(getattr(logging, str(level).upper(), logging.INFO))
        lg.handlers.clear()
        lg.propagate = False
        human = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
        if files:
            for name, fmt, lvl in (("ldkit.log", human, logging.NOTSET), ("ldkit.jsonl", ui.JsonFormatter(), logging.NOTSET),
                                   ("errors.log", human, logging.WARNING)):
                try:
                    fh = logging.handlers.RotatingFileHandler(os.path.join(self.d_logs, name), maxBytes=5_000_000, backupCount=5)
                    fh.setFormatter(fmt)
                    fh.setLevel(lvl)
                    lg.addHandler(fh)
                except OSError:
                    pass  # unwritable log dir must not stop training; the journal and state still exist
        if console:
            lg.addHandler(ui.ConsoleHandler(live, os.environ.get("LDKIT_LOG_FORMAT", "pretty")))
        return lg

    # ---- lock ------------------------------------------------------------------------------------------------
    def acquire(self):
        if fcntl is None:
            return
        fd = os.open(self.f_lock, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise SessionBusy("session is already running (lock held)", hint="Check `ldkit status`; stop it with SIGINT/SIGTERM first.")
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode())
        self._lock_fd = fd

    def release(self):
        if self._lock_fd is not None:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
                os.close(self._lock_fd)
            except OSError:
                pass
            self._lock_fd = None

    def is_running(self):
        if fcntl is None or not os.path.exists(self.f_lock):
            return False
        fd = os.open(self.f_lock, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        except OSError:
            return True
        finally:
            os.close(fd)

    # ---- checkpoints -----------------------------------------------------------------------------------------
    def ckpt_path(self, step):
        return os.path.join(self.d_ckpt, "step-%08d.ldck" % step)

    def list_ckpts(self):
        out = []
        for n in os.listdir(self.d_ckpt):
            m = _STEP_RE.match(n)
            if m:
                out.append((int(m.group(1)), os.path.join(self.d_ckpt, n)))
        return sorted(out)

    def clean_temp(self):
        for d in (self.path, self.d_ckpt):
            for n in os.listdir(d):
                if ".tmp." in n:
                    try:
                        os.unlink(os.path.join(d, n))
                        self.journal("removed_partial_write", file=n)
                    except OSError:
                        pass

    def _set_aside(self, path, sub):
        d = os.path.join(self.d_ckpt, sub)
        os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, os.path.basename(path))
        os.replace(path, dst)
        return dst

    def latest_valid(self, below=None):
        """Newest checkpoint that passes its checksum; corrupt ones are quarantined (never deleted)."""
        for step, p in reversed(self.list_ckpts()):
            if below is not None and step >= below:
                continue
            try:
                return step, ckpt.load(p)
            except ckpt.CheckpointError as e:
                self._set_aside(p, "corrupt")
                self.journal("ckpt_corrupt", step=step, error=str(e))
        return None, None

    def prune(self, keep):
        cks = self.list_ckpts()
        for step, p in cks[:-keep] if keep > 0 else []:
            try:
                os.unlink(p)
            except OSError:
                pass

    def rollback(self, to):
        """Set aside every checkpoint newer than the target (kept in ckpt/rolled_back/ so this is reversible)."""
        cks = self.list_ckpts()
        if not cks:
            raise SessionError("no checkpoints to roll back to")
        if to == "previous":
            if len(cks) < 2:
                raise SessionError("only one checkpoint exists", hint="Nothing earlier to roll back to.")
            target = cks[-2][0]
        else:
            target = int(to)
            if target not in [s for s, _ in cks]:
                raise SessionError("no checkpoint at step %d" % target,
                                   hint="Available: " + ", ".join(str(s) for s, _ in cks))
        moved = []
        for step, p in cks:
            if step > target:
                self._set_aside(p, "rolled_back")
                moved.append(step)
        self.update_state(step=target, status="paused", reason="rolled back to step %d" % target)
        self.journal("rollback", target=target, set_aside=moved)
        return target, moved
