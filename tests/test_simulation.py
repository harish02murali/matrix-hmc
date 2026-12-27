import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from matrix_hmc.models.yangmills import YangMillsModel
from matrix_hmc.simulation import run


class SeedTests(unittest.TestCase):
    def _run(self, seed: int) -> np.ndarray:
        with tempfile.TemporaryDirectory() as tmp:
            model = YangMillsModel(dim=2, ncol=3, couplings=[1.0])
            # Coarse integrator so that a good fraction of proposals is rejected.
            with contextlib.redirect_stdout(io.StringIO()):
                run(model, niters=40, step_size=1.5, nsteps=5, output=tmp, seed=seed)
            with np.load(model.build_paths("run", tmp)["eigs"]) as data:
                return data["values"]

    def test_same_seed_reproduces_the_run(self) -> None:
        first = self._run(7)
        # The chain must contain rejections, otherwise the accept/reject draw is not exercised.
        self.assertTrue(np.any(np.all(first[1:] == first[:-1], axis=(1, 2))))
        for _ in range(3):
            np.testing.assert_allclose(self._run(7), first, rtol=0.0, atol=1e-6)

    def test_different_seeds_differ(self) -> None:
        self.assertFalse(np.allclose(self._run(7), self._run(8)))


if __name__ == "__main__":
    unittest.main()
