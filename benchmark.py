"""End-to-end Python timings, including validation and CDLL overhead."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[key] = "1"

import sys
from time import perf_counter_ns
from statistics import median
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits
from flexgemm import matmul, backend

def bench(m,k,n,reps):
    rng = np.random.default_rng(701)
    a = rng.standard_normal((m,k))
    b = rng.standard_normal((k,n))
    c = np.empty((m,n))
    d = np.empty_like(c)
    funcs = (lambda: matmul(a,b,out=c), lambda: np.matmul(a,b,out=d))
    times = [[],[]]
    for r in range(reps+1):
        for i in (r%2, 1-r%2):
            start = perf_counter_ns()
            funcs[i]()
            dt = perf_counter_ns()-start
            if r:
                times[i].append(dt)
    np.testing.assert_allclose(c,d,rtol=1e-11,atol=1e-11)
    x,y = map(median,times)
    g = 2*m*n*k
    print(f"{m},{k},{n},{x/1e6:.6f},{y/1e6:.6f},{g/x:.2f},{g/y:.2f},{y/x:.3f}")

if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        info = [i for i in threadpool_info() if i["user_api"]=="blas"]
        print(backend, "vs NumPy",np.__version__,info,file=sys.stderr)
        if len(info)!=1 or info[0]["internal_api"]!="openblas" or info[0]["num_threads"]!=1:
            sys.exit("This comparison requires NumPy using single-thread OpenBLAS.")
        print("m,k,n,flex_ms,openblas_ms,flex_gflops,openblas_gflops,speedup")
        for row in [(48,48,48,31),(73,115,91,31),(127,255,63,31),
                    (257,513,509,11),(2049,257,129,11),(129,257,2049,11),
                    (1000,777,513,11),(2048,2048,2048,11)]:
            bench(*row)
