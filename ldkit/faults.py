"""Deterministic fault injection for testing recovery (config: debug.inject: ["nan@12", "oom@8", "crash@30", ...]).
Each fault fires once per session (recorded in state.json so a restart does not loop)."""
import errno
import os

KINDS = ("nan", "oom", "gpu", "crash", "enospc", "exception", "corrupt_latest")


class Injector:
    def __init__(self, specs, sess):
        self.sess = sess
        self.plan = []
        for s in specs or []:
            k, _, at = str(s).partition("@")
            if k not in KINDS or not at.isdigit():
                raise ValueError("bad fault spec '%s' (kinds: %s)" % (s, ", ".join(KINDS)))
            self.plan.append((k, int(at), str(s)))

    def due(self, kind, step):
        fired = self.sess.read_state().get("faults_fired", [])
        for k, at, key in self.plan:
            if k == kind and at == step and key not in fired:
                self.sess.update_state(faults_fired=fired + [key])
                self.sess.journal("fault_injected", fault=key)
                return True
        return False

    def maybe_crash(self, step):
        if self.due("crash", step):
            os._exit(137)  # abrupt: no finally blocks, no flush -- what a power cut looks like to the process

    def disk_full(self):
        return OSError(errno.ENOSPC, "No space left on device (injected)")
