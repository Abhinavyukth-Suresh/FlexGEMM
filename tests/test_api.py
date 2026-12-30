import unittest
import numpy as np
from flexgemm import matmul, lib, backend

class TestGemm(unittest.TestCase):
    def test_shapes(self):
        rng = np.random.default_rng(42)
        cases = [(0,3,5),(7,0,8),(7,9,0),(1,17,1),(100,5,79),(5,300,101),
                 (103,257,1),(48,47,48),(96,128,96),(97,129,97),(32,512,4),
                 (2053,257,259),(257,513,509),(769,193,129),(12,8,16)]
        cases.extend(rng.integers(1,120,(90,3)).tolist())
        for m,k,n in cases:
            with self.subTest(shape=(m,k,n)):
                a,b = rng.normal(size=(m,k)), rng.normal(size=(k,n))
                ref = a @ b
                np.testing.assert_allclose(matmul(a,b),ref,rtol=1e-11,atol=1e-11)
                c = np.ones((m,n))
                self.assertIs(matmul(a,b,c,accumulate=True),c)
                np.testing.assert_allclose(c,ref+1,rtol=1e-11,atol=1e-11)

    def test_strides(self):
        rng = np.random.default_rng(123)
        a,b,c = [rng.normal(size=s) for s in ((117,268),(261,133),(117,136))]
        ref = c.copy()
        ref[:,:129] += a[:,:261] @ b[:,:129]
        self.assertEqual(lib.fg_dgemm(117,261,129,a.ctypes.data,b.ctypes.data,
                                      c.ctypes.data,268,133,136,1),0)
        np.testing.assert_allclose(c,ref,rtol=1e-11,atol=1e-11)
        np.testing.assert_array_equal(c[:,129:],ref[:,129:])
        x = np.arange(30).reshape(5,6)[:,::-1]
        np.testing.assert_array_equal(matmul(x.T,x),x.T @ x)

    def test_errors(self):
        x = np.ones((4,4))
        for a,b,c in [(x,x[:3],None),(x,x,x),(x,x,x.T),(x,x,x.astype("f")),
                      (x,x,np.zeros((3,4))),(x[0],x,None)]:
            with self.assertRaises(ValueError):
                matmul(a,b,c)
        self.assertEqual(lib.fg_dgemm(1,2,3,None,None,None,2,3,3,0),-1)
        self.assertEqual(lib.fg_dgemm(4,4,4,x.ctypes.data,x.ctypes.data,
                                      x.ctypes.data,3,4,4,0),-1)

if __name__ == "__main__":
    print(backend)
    unittest.main()
