"""Console output: coloured log lines, an optional JSON mode, and one live status line that never garbles the log."""
import json
import logging
import os
import shutil
import sys
import time

COLORS = {"DEBUG": "\033[2m", "INFO": "", "WARNING": "\033[33m", "ERROR": "\033[31m", "CRITICAL": "\033[1;31m"}
RESET = "\033[0m"


def use_color(stream):
    return bool(getattr(stream, "isatty", lambda: False)()) and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"


class LiveLine:
    """A single refreshing status line (TTY only). Erased before every log line, so the two never interleave."""

    def __init__(self, stream=None):
        self.stream = stream or sys.stderr
        self.active = bool(getattr(self.stream, "isatty", lambda: False)()) and os.environ.get("LDKIT_NO_LIVE") != "1"
        self._shown, self._t = False, 0.0

    def due(self, every=0.5):
        return self.active and time.time() - self._t >= every

    def update(self, text):
        if not self.active:
            return
        self._t = time.time()
        width = shutil.get_terminal_size((100, 20)).columns - 1
        self.stream.write("\r\033[K" + text[:width])
        self.stream.flush()
        self._shown = True

    def clear(self):
        if self._shown:
            self.stream.write("\r\033[K")
            self.stream.flush()
            self._shown = False


class JsonFormatter(logging.Formatter):
    def format(self, r):
        d = {"t": round(r.created, 3), "level": r.levelname, "msg": r.getMessage()}
        for k in ("step", "event"):
            if hasattr(r, k):
                d[k] = getattr(r, k)
        if r.exc_info:
            d["traceback"] = self.formatException(r.exc_info)
        return json.dumps(d, default=str)


class ConsoleHandler(logging.Handler):
    def __init__(self, live=None, fmt="pretty", stream=None):
        super().__init__()
        self.stream = stream or sys.stderr
        self.live = live
        self.fmt = fmt
        self.color = use_color(self.stream)
        self._json = JsonFormatter()

    def emit(self, record):
        try:
            if self.live:
                self.live.clear()
            if self.fmt == "json":
                line = self._json.format(record)
            else:
                msg = record.getMessage()
                if record.exc_info:
                    msg += "\n" + logging.Formatter().formatException(record.exc_info)
                line = "%s %-7s %s" % (time.strftime("%H:%M:%S", time.localtime(record.created)), record.levelname, msg)
                if self.color and COLORS.get(record.levelname):
                    line = COLORS[record.levelname] + line + RESET
            self.stream.write(line + "\n")
            self.stream.flush()
        except Exception:
            self.handleError(record)


def fmt_duration(sec):
    sec = int(max(0, sec))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return "%d:%02d:%02d" % (h, m, s) if h else "%d:%02d" % (m, s)
