import ctypes as C
import importlib.util as _ilu
from pathlib import Path as _Path
_spec = _ilu.spec_from_file_location("keell0renz_standalone_caps_base", _Path(__file__).resolve().with_name("submission.keell0renz_standalone.py"))
_base = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def prepare(weights):
    state = _base.prepare(weights)
    lt = state["ag"]["lt"]
    plans = state["ag"]["plans"]
    for key in (("qkv_gate", 256), ("pooler", 256), ("o", 256), ("unpooler", 256)):
        if key not in plans:
            print("AG_CAPS missing_plan", key, flush=True)
            continue
        algo = plans[key][2]
        for label, attr in (("tiles", 6), ("stages", 13)):
            values = (C.c_uint32 * 128)()
            written = C.c_size_t()
            status = lt.lib.cublasLtMatmulAlgoCapGetAttribute(
                C.byref(algo), attr, values, C.sizeof(values), C.byref(written))
            count = written.value // C.sizeof(C.c_uint32)
            print("AG_CAPS", key, label, "status", status,
                  "values", list(values[:count]), flush=True)
    return state


def kernel_fn(data, state):
    return _base.kernel_fn(data, state)
