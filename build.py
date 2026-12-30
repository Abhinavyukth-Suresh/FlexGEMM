"""Build from source using a C11 GCC or Clang driver. No NumPy needed."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
os.chdir(root)
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--cc", default=os.getenv("CC", "gcc" if os.name == "nt" else "cc"))
p.add_argument("--target", choices=["native", "auto", "portable", "avx2", "avx512", "neon"],
               default="native")
p.add_argument("--example", action="store_true")
p.add_argument("--openblas", type=Path, help="OpenBLAS prefix for the optional C benchmark")
args = p.parse_args()
win = os.name == "nt"
mac = sys.platform == "darwin"
out = Path("build")
out.mkdir(exist_ok=True)
lib = out / ("flexgemm.dll" if win else "libflexgemm.dylib" if mac else "libflexgemm.so")
cc = args.cc
arch = subprocess.check_output([cc, "-dumpmachine"], text=True).strip().split("-")[0]
x86 = arch in ("x86_64", "amd64", "i686", "i386")
arm = arch in ("aarch64", "arm64")
target = args.target
if target in ("avx2", "avx512") and not x86 or target == "neon" and not arm:
    p.error(f"{target} is incompatible with compiler architecture {arch}")
base = ["-O3", "-std=c11", "-Wall", "-Wextra", "-Iinclude"]
if not win:
    base += ["-fPIC", "-fvisibility=hidden"]

def run(*cmd):
    print(subprocess.list2cmdline(cmd), flush=True)
    subprocess.run(cmd, check=True)

variants = {"portable": []}
dispatch = []
if x86 and target != "portable":
    dispatch = ["-DFG_X86"]
    variants["avx2"] = ["-mavx2", "-mfma"]
    if target != "avx2":
        variants["avx512"] = ["-mavx512f", "-mavx2", "-mfma"]
    else:
        dispatch.append("-DFG_NO512")
elif arm and target != "portable":
    dispatch = ["-DFG_ARM"]
    variants["neon"] = []
if target == "native":
    tune = "-mcpu=native" if arm else "-march=native"
    # Keep each fallback's ISA ceiling in the redistributable auto build.
    for flags in variants.values():
        flags.insert(0, tune)

objects = []
for name, flags in [("dispatch", dispatch), *variants.items()]:
    src = "dispatch" if name == "dispatch" else "product"
    obj = str(out / (name + ".o"))
    run(cc, *base, "-DFG_BUILD", "-DFG_" + name.upper(), *flags,
        "-c", "src/" + src + ".c", "-o", obj)
    objects.append(obj)
extra = ["-Wl,--out-implib,build/libflexgemm.dll.a"] if win else []
run(cc, "-dynamiclib" if mac else "-shared", *objects, *extra, "-o", str(lib))
print("Built", lib.resolve())
links = ["-Lbuild", "-lflexgemm"]
if not win:
    links.append("-Wl,-rpath," + ("@loader_path" if mac else "$ORIGIN"))
if args.example:
    run(cc, *base, "example.c", *links, "-o", "build/example" + (".exe" if win else ""))
if args.openblas:
    prefix = args.openblas.resolve()
    run(cc, *base, "-I" + str(prefix / "include"), "bench.c", *links,
        "-L" + str(prefix / "lib"), "-lopenblas", "-lm", "-o",
        "build/bench" + (".exe" if win else ""))
