"""Restarts the worker after crashes. Handles what no in-process handler can: SIGKILL / OOM-killer, segfaults in native
code, a wedged GPU context (exit 75 -> next attempt on recovery.fallback_device). Power loss kills the supervisor too:
for that, run `ldkit train` from systemd/cron at boot (see README) -- the session folder is what makes it resumable."""
import signal
import subprocess
import sys
import time

from .session import EXIT_GPU, EXIT_INTERRUPT, NO_RESTART, Session


def supervise(session_dir, device=None):
    sess = Session.open(session_dir)
    rc_cfg = sess.read_config()["recovery"]
    log = sess.logger("INFO", files=False)  # console only: the worker owns the log files
    restarts, dev, stopping, child = 0, device, [False], [None]

    def forward(sig, _f):
        stopping[0] = True
        if child[0] and child[0].poll() is None:
            child[0].send_signal(sig)
    for n in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, n):
            signal.signal(getattr(signal, n), forward)
    while True:
        cmd = [sys.executable, "-m", "ldkit", "worker", sess.path] + (["--device", dev] if dev else [])
        child[0] = subprocess.Popen(cmd)
        rc = child[0].wait()
        if rc in NO_RESTART or stopping[0]:
            return rc if rc >= 0 else EXIT_INTERRUPT
        restarts += 1
        sess.update_state(restarts=restarts)
        sess.journal("worker_exit", code=rc, restarts=restarts)
        if restarts > rc_cfg["max_restarts"]:
            sess.journal("supervisor_giving_up", restarts=restarts)
            log.error("giving up after %d restarts (last exit code %d). Run: ldkit diagnose %s", restarts - 1, rc, sess.path)
            return rc
        if rc == EXIT_GPU and rc_cfg["fallback_device"]:
            dev = rc_cfg["fallback_device"]
            sess.journal("device_fallback", device=dev)
            log.warning("GPU fault: restarting on %s from the last checkpoint", dev)
        else:
            log.warning("worker exited with code %d: restarting (%d/%d)", rc, restarts, rc_cfg["max_restarts"])
        time.sleep(min(rc_cfg["restart_delay"] * restarts, 60))
