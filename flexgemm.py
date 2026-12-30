"""NumPy interface to the local FlexGEMM shared library."""
import ctypes as ct
from pathlib import Path
import sys
import numpy as np

_name = {"win32": "flexgemm.dll", "darwin": "libflexgemm.dylib"}.get(sys.platform, "libflexgemm.so")
_path = Path(__file__).resolve().parent / "build" / _name
if not _path.exists():
    raise ImportError("Build FlexGEMM first with python build.py")
lib = ct.CDLL(str(_path))
lib.fg_backend.restype = ct.c_char_p
lib.fg_backend.argtypes = []
lib.fg_dgemm.argtypes = ([ct.c_size_t]*3 + [ct.c_void_p]*3 +
                         [ct.c_size_t]*3 + [ct.c_int])
lib.fg_dgemm.restype = ct.c_int
backend = lib.fg_backend().decode()

def _input(x):
    x = np.asarray(x)
    if x.ndim != 2 or np.iscomplexobj(x):
        raise ValueError("expected a real 2D matrix")
    return np.require(x, dtype=np.float64, requirements=["C", "A"])

def matmul(a, b, out=None, *, accumulate=False):
    """Return A @ B, or add it to an existing out when accumulate=True."""
    a, b = _input(a), _input(b)
    m, k = a.shape
    if k != b.shape[0]:
        raise ValueError("incompatible inner dimensions")
    n = b.shape[1]
    if out is None:
        if accumulate:
            raise ValueError("accumulation requires out")
        out = np.empty((m, n), dtype=np.float64)
    elif (not isinstance(out, np.ndarray) or out.shape != (m,n)
          or out.dtype != np.float64 or not out.flags.writeable
          or not out.flags.c_contiguous or not out.flags.aligned):
        raise ValueError("out must be writable, aligned, C-contiguous float64 with shape (m,n)")
    if np.shares_memory(out, a) or np.shares_memory(out, b):
        raise ValueError("out may not overlap the inputs")
    rc = lib.fg_dgemm(m, k, n, a.ctypes.data, b.ctypes.data, out.ctypes.data,
                      k, n, n, int(bool(accumulate)))
    if rc:
        raise ValueError("invalid DGEMM arguments")
    return out
