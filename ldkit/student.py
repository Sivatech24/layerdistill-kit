"""Build the student block. Built-in: MambaBlock. Custom: `student.custom: path/to/file.py:function` where
function(d_model, student_cfg) returns an nn.Module mapping (batch, length, d_model) -> (batch, length, d_model)."""
import importlib.util
import os

from .errors import ConfigError
from .mamba import MambaBlock


def import_callable(spec):
    path, _, fn = spec.rpartition(":")
    if not path or not fn:
        raise ConfigError("bad custom spec '%s'" % spec, hint="Use path/to/file.py:function_name")
    if not os.path.isfile(path):
        raise ConfigError("custom file not found: %s" % path)
    ms = importlib.util.spec_from_file_location("ldkit_custom_%d" % abs(hash(path)), path)
    mod = importlib.util.module_from_spec(ms)
    try:
        ms.loader.exec_module(mod)
    except Exception as e:
        raise ConfigError("custom file %s failed to import: %s: %s" % (path, type(e).__name__, e))
    if not hasattr(mod, fn):
        raise ConfigError("%s has no function '%s'" % (path, fn))
    return getattr(mod, fn)


def build_student(d_model, scfg):
    if scfg.get("custom"):
        m = import_callable(scfg["custom"])(d_model, scfg)
    else:
        m = MambaBlock(d_model, scfg["d_state"], scfg["d_conv"], scfg["expand"], dt_rank=scfg.get("dt_rank"),
                       chunk=scfg.get("chunk", 8), checkpoint=scfg["checkpoint"])
    if not hasattr(m, "state_bytes"):
        m.state_bytes = lambda: 0
    return m
