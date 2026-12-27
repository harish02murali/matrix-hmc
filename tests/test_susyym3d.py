import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from matrix_hmc import config
from matrix_hmc.algebra import random_hermitian
from matrix_hmc.models.susyym_3d import SUSYYM3DModel


class SUSYYM3DPfaffianTests(unittest.TestCase):
    """The Pfaffian must come from a skew-symmetric form of the fermion matrix."""

    def setUp(self) -> None:
        saved = (config.device, config.dtype, config.real_dtype)
        self.addCleanup(lambda: (
            setattr(config, "device", saved[0]),
            setattr(config, "dtype", saved[1]),
            setattr(config, "real_dtype", saved[2]),
        ))
        config.device = torch.device("cpu")
        config.configure_dtype("complex128")
        torch.manual_seed(0)

    def _check(self, fermion_mass: float) -> None:
        for ncol in (2, 3, 4):
            model = SUSYYM3DModel(ncol=ncol, couplings=[1.0], fermion_mass=fermion_mass)
            X = random_hermitian(ncol, batchsize=3)
            sign, log_abs = model.fermion_pfaffian(X)
            det_phase, logdet = torch.linalg.slogdet(model.fermion_matrix(X))

            # The potential's determinant also contains the U(1) mode, which
            # contributes fermion_mass**2 (or 1 when the projector lifts it).
            if fermion_mass != 0.0:
                logdet = logdet - 2.0 * torch.log(torch.tensor(fermion_mass, dtype=torch.float64))

            torch.testing.assert_close(sign**2, det_phase, rtol=0.0, atol=1e-9)
            torch.testing.assert_close(2.0 * log_abs, logdet, rtol=0.0, atol=1e-9)

            # Pf is invariant under the adjoint action of SU(N).
            U = torch.linalg.qr(torch.randn(ncol, ncol, dtype=config.dtype))[0]
            rotated, _ = model.fermion_pfaffian(U @ X @ U.conj().T)
            torch.testing.assert_close(rotated, sign, rtol=0.0, atol=1e-9)

    def test_pfaffian_matches_determinant_massive(self) -> None:
        self._check(1.0)
        self._check(0.6)

    def test_pfaffian_matches_determinant_massless(self) -> None:
        self._check(0.0)

    def test_pfaffian_is_positive_for_mass_term(self) -> None:
        for ncol in (2, 3, 4, 5):
            model = SUSYYM3DModel(ncol=ncol, couplings=[1.0], fermion_mass=1.0)
            sign, log_abs = model.fermion_pfaffian(torch.zeros(3, ncol, ncol, dtype=config.dtype))
            self.assertAlmostEqual(abs(sign.item() - 1.0), 0.0, places=9)
            self.assertAlmostEqual(log_abs.item(), 0.0, places=9)

    def test_measured_phase_squares_to_determinant_phase(self) -> None:
        model = SUSYYM3DModel(ncol=3, couplings=[1.0], pfaffian_every=1)
        X = random_hermitian(3, batchsize=3)
        _, corrs = model.measure_observables(X)
        det_phase = torch.linalg.slogdet(model.fermion_matrix(X))[0].item()
        self.assertAlmostEqual(abs(corrs[-1] ** 2 - det_phase), 0.0, places=9)


if __name__ == "__main__":
    unittest.main()
