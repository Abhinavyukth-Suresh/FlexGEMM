# FlexGEMM

Single-threaded double-precision matrix multiplication in C11, with a NumPy wrapper using ctypes.CDLL. Computes C = AB or C += AB for rectangular row-major matrices. The library has no BLAS dependency.

## Quick start

Use Python 3.9+ with a matching 64-bit GCC or Clang toolchain. Run from the repository root. The release ZIP includes a Windows x64 auto-dispatch DLL in `build/`. Skip compilation to use that DLL with 64-bit Windows Python. A source clone requires compilation.

```sh
python -m pip install -r requirements.txt
python build.py --target native --example
python -m unittest discover -s tests
python benchmark.py
```

On Windows use MinGW-w64 GCC. If an older compiler appears first on PATH, run this in PowerShell before building.

```powershell
$env:Path = "C:\msys64\mingw64\bin;$env:Path"
python build.py --cc gcc --target native --example
.\build\example.exe
```

On Linux and macOS the example is `./build/example`. Close any Python session holding the DLL before rebuilding on Windows. Restart Python after rebuilding to load the new code.

## Python

```python
import numpy as np
from flexgemm import matmul, backend, lib

rng = np.random.default_rng(10)
a = rng.normal(size=(257, 513))
b = rng.normal(size=(513, 509))
c = matmul(a, b)
np.testing.assert_allclose(c, a @ b, rtol=1e-11, atol=1e-11)
matmul(a, b, out=c, accumulate=True)  # c now contains twice the product
print(backend, c.shape)
```

Use aligned C-contiguous float64 inputs to avoid normalization copies. Other real 2D inputs are converted. Optional out must be an aligned, writable C-contiguous float64 array of the exact result shape, disjoint from the inputs. The raw CDLL handle is `flexgemm.lib`. The wrapper sets the ctypes argument and return types. Direct calls require valid memory, dimensions and strides.

## C

See `example.c` and `include/flexgemm.h`. The argument order follows the original routine, M, K, N. Strides count doubles. Set the final argument to 1 for the original accumulation behavior. For K=0, overwrite gives zeros and accumulation preserves C. Empty outputs are allowed. Returns 0 for success and -1 for invalid arguments. Raw callers must supply enough memory and non-overlapping output.

```c
#include "flexgemm.h"
int multiply(size_t m, size_t k, size_t n, double *a, double *b, double *c) {
    return fg_dgemm(m,k,n,a,b,c,k,n,n,0);
}
```

Link with `-Iinclude -Lbuild -lflexgemm` after the source or object file. Keep the DLL beside the executable on Windows. On Unix configure the loader path or use the example link command printed by build.py.

## Compilation and tuning

| --target | Behavior |
|---|---|
| native (default) | Adds -march=native on x86 or -mcpu=native on ARM64. Use on the build host. |
| auto | Compiles separate objects for the current platform with a baseline dispatcher. Use for distribution within the same architecture, OS and ABI. |
| avx2 | x86 build capped at AVX2/FMA with runtime fallback. |
| avx512 | x86 build including AVX-512F, AVX2/FMA and baseline paths. |
| neon | AArch64 NEON build. |
| portable | C kernel using the compiler's default ISA. |

Select a compiler with --cc or CC. Rebuild on each platform. The script targets GCC/Clang drivers, including MinGW-w64 on Windows. For other architectures use --target portable if native tuning flags are unavailable. On x86 the dispatcher uses compiler CPU feature checks. On ARM64 the NEON build assumes Advanced SIMD. Windows x64 was tested locally. ARM64, Linux and macOS builds are unverified.

| Kernel | Register tile | Vector accumulators | MC | KC | NC |
|---|---:|---:|---:|---:|---:|
| AVX-512 | 12 x 16 | 24 | 2052 | 256 | 256 |
| AVX2/FMA | 6 x 8 | 12 | 768 | 192 | 128 |
| ARM64 NEON | 8 x 6 | 24 | 768 | 192 | 126 |
| Portable | 4 x 4 | scalar source | 256 | 128 | 128 |

The source in src/product.c is compiled separately for each variant. The presets are heuristics, with the AVX-512 kernel tuned on an i5-1135G7. No runtime search for optimal cache parameters is performed. Small and thin inputs have direct paths. Large inputs use packed panels aligned to 64 bytes. A short final K panel can be merged into earlier panels. The last row and column tiles use zero padding and copy back only valid elements. Allocation failure falls back to direct multiplication.

## Benchmarks

The Python benchmark uses NumPy backed by OpenBLAS and checks its thread count. It measures the public Python call including input checks, ctypes and output writes. Both methods reuse output storage. The C benchmark needs OpenBLAS headers, an import or link library, and its matching runtime. The prefix should contain include/cblas.h and lib/. On Windows put the matching DLL first on PATH.

```powershell
$ob = "C:\OpenBLAS-0.3.33-x64-64"
$env:Path = "$ob\bin;C:\msys64\mingw64\bin;$env:Path"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:OMP_THREAD_LIMIT = "1"
python build.py --target native --openblas $ob
.\build\bench.exe
python benchmark.py
```

For Unix use the corresponding environment variables and run `python build.py --openblas /path/to/prefix`, followed by `./build/bench`.

The two CSV files record separate native runs on an Intel Core i5-1135G7, Windows x64, GCC 14.2.0. C uses OpenBLAS 0.3.33, Python uses NumPy 2.5.4 with OpenBLAS 0.3.34.106.0. Each comparison uses one thread, one warm-up pair, alternating order, then median time over 31 pairs for the first three sizes and 11 for the rest. GFLOP/s counts 2 M K N operations. Speedup is OpenBLAS time divided by FlexGEMM time. Different linked BLAS versions, input data, clock changes and system load prevent interpreting differences between CSVs as pure wrapper overhead. The C run verifies exact results for dyadic test data. Python checks random real data with relative and absolute tolerances of 1e-11. Performance varies by size and processor.

## Git

The ZIP contains a snapshot plus flexgemm.bundle. To recover the full Git history from the extracted folder, run `git clone flexgemm.bundle my-flexgemm`. Rebuild inside that clone. Binaries are excluded from version control.
