import unittest
import numpy as np
from detector import Detector, calibration_limit, dfn_gamma

class Tests(unittest.TestCase):
    def test_limit(self):
        self.assertEqual(calibration_limit(np.arange(99),.05),94)
        with self.assertRaises(ValueError):calibration_limit(np.arange(4),.01)
    def test_detector(self):
        rng=np.random.default_rng(42);X=rng.normal(size=(300,2));C=rng.normal(size=(300,2))
        d=Detector(alpha=.02).fit(X,C);T=np.array([[0.,0.],[8.,8.]])
        s=d.score(T)
        self.assertTrue(np.all(np.isfinite(s)))
        self.assertGreater(s[1],s[0])
        np.testing.assert_array_equal(d.predict(T),s>d.threshold)
        self.assertAlmostEqual(d.score(T[:1])[0],s[0],places=9)
    def test_dfn_width(self):
        g=dfn_gamma(np.array([[0.,0.],[1.,0.],[0.,2.],[1.,2.]]))
        self.assertTrue(np.isfinite(g) and g>0)
if __name__=="__main__":unittest.main()
