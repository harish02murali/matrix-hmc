"""Massive Yang-Mills in 3D with adjoint fermions, with SUSY-breaking mass deformation."""

from __future__ import annotations

import os

import numpy as np
import torch

from matrix_hmc import config
from matrix_hmc.algebra import (
	add_trace_projector_inplace,
	ad_matrix,
	ad_matrix_real_antisymmetric,
	get_eye_cached,
	random_hermitian,
)
from matrix_hmc.models.base import MatrixModel
from matrix_hmc.models.utils import (
	_anticommutator_action_sum,
	_commutator_action_sum,
	parse_source,
)
from matrix_hmc.pfaffian import slogpfaff

model_name = "susyym_3d"

# The 3 matrix model action is S = N/g (-0.5 * _commutator_action_sum(X) + tr X^2 - 0.5 * log|det(M)|
# where adXk = i*[Xk,.] and (massive case)
# M = [[-0.5*(adX[0] + i*adX[2]),  fm*I + 0.5*adX[1]],
#      [-fm*I + 0.5*adX[1],         0.5*(adX[0] - i*adX[2])]].


def build_model(args):
	return SUSYYM3DModel(
		ncol=args.ncol,
		couplings=args.coupling,
		source=args.source,
		fermion_mass=getattr(args, "fermion_mass", 1.0),
		boson_mass=getattr(args, "boson_mass", 1.0),
		pfaffian_every=getattr(args, "pfaffian_every", None),
		det_coeff=getattr(args, "det_coeff", 1.0),
	)


class SUSYYM3DModel(MatrixModel):
	"""3D supersymmetric Yang-Mills-inspired matrix model with massive adjoint fermions.

	The action is:

	.. math::

		S = \\frac{N}{g} \\left[ m_B \\mathrm{Tr}(\\sum_i X_i^2)
			- \\frac{1}{2} \\sum_{i<j} \\mathrm{Tr}([X_i, X_j]^2) \\right]
			- \\frac{1}{2} \\log |\\det M_F(X)|

	where ``M_F`` is the adjoint-representation Dirac operator for 3 matrices,
	``m_B`` is the boson mass, and ``m_F`` is the fermion mass that deforms the
	off-diagonal blocks of ``M_F``.

	Args:
		ncol: Matrix size ``N``.
		couplings: List of couplings; ``couplings[0]`` is the 't Hooft
			coupling ``g``.
		source: Optional external source (see
			:func:`~matrix_hmc.models.utils.parse_source`).
		fermion_mass: Mass parameter for the fermion matrix. Default ``1.0``.
		boson_mass: Coefficient of the quadratic bosonic term. Default ``1.0``.
		pfaffian_every: Compute the Pfaffian sign every this many measurement
			calls.  ``None`` (default) disables Pfaffian measurement entirely.
	"""

	model_name = model_name

	def __init__(
		self,
		ncol: int,
		couplings: list,
		source: np.ndarray | None = None,
		fermion_mass: float = 1.0,
		boson_mass: float = 1.0,
		pfaffian_every: int | None = None,
		det_coeff: float = 1.0,
	) -> None:
		super().__init__(nmat=3, ncol=ncol)
		self.couplings = couplings
		self.g = self.couplings[0]
		self.fermion_mass = float(fermion_mass)
		self.boson_mass = float(boson_mass)
		self.det_coeff = float(det_coeff)
		self.pfaffian_every = int(pfaffian_every) if pfaffian_every is not None else None
		self._measure_calls = 0
		self.source = parse_source(source, self.nmat, config.device, config.dtype)
		self.is_hermitian = True
		self.is_traceless = True

	def load_fresh(self):
		X = 0.01 * random_hermitian(self.ncol, traceless=self.is_traceless, batchsize=self.nmat)
		if self.source is not None:
			X = self.source / 2
		self.set_state(X)

	def _fermion_blocks(self, adX: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
		"""Return the four spinor blocks of ``M_F`` for the given ``adX[k] = i*[X_k, .]``."""
		adX0, adX1, adX2 = adX

		if self.fermion_mass == 0.0:  # Krauth-Nicolai-Staudacher basis
			upper_left = adX1 - 1j * adX2
			upper_right = adX0
			lower_left = adX0
			lower_right = -(adX1 + 1j * adX2)
		else:
			eye = get_eye_cached(adX0.shape[-1], device=adX0.device, dtype=adX0.dtype)
			upper_left = -0.5 * (adX0 + 1j * adX2)
			upper_right = self.fermion_mass * eye + 0.5 * adX1
			lower_left = -self.fermion_mass * eye + 0.5 * adX1
			lower_right = 0.5 * (adX0 - 1j * adX2)

		return upper_left, upper_right, lower_left, lower_right

	def fermion_matrix(self, X: torch.Tensor) -> torch.Tensor:
		"""Build ``M_F`` on ``vec(psi)``; its determinant enters the potential.

		This basis is not skew-symmetric, so it must not be passed to the
		Pfaffian routines (see :meth:`fermion_matrix_skew`).
		"""
		upper_left, upper_right, lower_left, lower_right = self._fermion_blocks(ad_matrix(X[:3]))

		if self.fermion_mass == 0.0:
			# Zero mode from trace sector: ±fm*I off-diagonal absent, projector needed.
			add_trace_projector_inplace(upper_left, self.ncol)
			add_trace_projector_inplace(lower_right, self.ncol)

		return torch.cat((torch.cat((upper_left, upper_right), dim=1),
						torch.cat((lower_left, lower_right), dim=1)), dim=0)

	def fermion_matrix_skew(self, X: torch.Tensor) -> torch.Tensor:
		"""Build ``M_F`` in the orthonormal Hermitian basis of ``su(N)``.

		``ad_X`` is real antisymmetric there, so the result is a skew-symmetric
		matrix of shape ``(2(N²-1), 2(N²-1))`` with a well-defined Pfaffian.
		"""
		adX = ad_matrix_real_antisymmetric(X[:3], traceless=True).to(dtype=X.dtype)
		upper_left, upper_right, lower_left, lower_right = self._fermion_blocks(adX)
		return torch.cat((torch.cat((upper_left, upper_right), dim=1),
						torch.cat((lower_left, lower_right), dim=1)), dim=0)

	def fermion_pfaffian(self, X: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
		"""Return ``(sign, log|pf(M_F)|)`` for the fermionic Pfaffian over ``su(N)``.

		The overall sign is fixed such that the Pfaffian of a positive mass
		term alone is positive.
		"""
		X = self._resolve_X(X)
		sign, log_abs = slogpfaff(self.fermion_matrix_skew(X))
		# Pf([[0, 1], [-1, 0]]) with n x n blocks is (-1)^(n(n-1)/2)
		n = self.ncol**2 - 1
		if (n * (n - 1) // 2) % 2:
			sign = -sign
		return sign, log_abs

	def potential(self, X: torch.Tensor | None = None) -> torch.Tensor:
		X = self._resolve_X(X)
		bos = -0.5 * _commutator_action_sum(X)
		if self.boson_mass != 0.0:
			bos += self.boson_mass * torch.einsum("bij,bji->", X, X)
		fermion = self.det_coeff * (-0.5 * torch.slogdet(self.fermion_matrix(X))[1].real)

		src = torch.tensor(0.0, dtype=X.dtype, device=X.device)
		if self.source is not None:
			src = -(self.ncol / self.g ** 0.5) * torch.einsum("iab,iba->", self.source, X)

		return (self.ncol / self.g) * bos.real + fermion + src.real

	def measure_observables(self, X: torch.Tensor | None = None):
		with torch.no_grad():
			X = self._resolve_X(X)
			self._measure_calls += 1
			eigs = [torch.linalg.eigvalsh(mat).cpu().numpy() for mat in X]
			eigs.append(torch.linalg.eigvals(X[0] + 1j * X[1]).cpu().numpy())

			comm_raw = _commutator_action_sum(X).real.item() / self.nmat / (self.nmat - 1) / self.ncol
			anticomm_raw = _anticommutator_action_sum(X).real.item() / self.nmat / (self.nmat - 1) / self.ncol
			moments = torch.einsum("aij,bji->ab", X, X).real

			parts = [
				np.array([anticomm_raw, comm_raw], dtype=np.float64),
				moments.detach().cpu().numpy().astype(np.float64).reshape(-1),
			]

			if self.pfaffian_every is not None:
				if (self._measure_calls % self.pfaffian_every) == 0:
					pf_sign = self.fermion_pfaffian(X)[0]
				else:
					pf_sign = torch.full((), complex(float("nan"), float("nan")), dtype=X.dtype, device=X.device)
				parts.append(np.array([pf_sign.cpu().numpy()]))

			corrs = np.concatenate(parts)

		return eigs, corrs

	def build_paths(self, name_prefix: str, data_path: str) -> dict[str, str]:
		mf_suffix = f"_mf{round(self.fermion_mass, 4)}" if self.fermion_mass != 1.0 else ""
		run_dir = os.path.join(
			data_path,
			f"{name_prefix}_{self.model_name}_g{round(self.g, 4)}{mf_suffix}_N{self.ncol}",
		)
		return {
			"dir": run_dir,
			"eigs": os.path.join(run_dir, "evals.npz"),
			"corrs": os.path.join(run_dir, "corrs.npz"),
			"meta": os.path.join(run_dir, "metadata.json"),
			"ckpt": os.path.join(run_dir, "checkpoint.pt"),
		}

	def status_string(self, X: torch.Tensor | None = None) -> str:
		X = self._resolve_X(X)
		return "tr X_i^2 = " + ",".join(
			[f"{torch.trace(X[i] @ X[i]).real.item() / self.ncol / np.sqrt(self.g):.2f}" for i in range(self.nmat)]
		)

	def extra_config_lines(self) -> list[str]:
		lines = [
			f"  Coupling g     = {self.g}",
			f"  Fermion mass   = {self.fermion_mass}",
			f"  Boson mass     = {self.boson_mass}",
		]
		if self.det_coeff != 1.0:
			lines.append(f"  Det coeff      = {self.det_coeff}")
		if self.pfaffian_every is not None:
			lines.append(f"  Pfaffian every = {self.pfaffian_every}")
		return lines

	def run_metadata(self) -> dict[str, object]:
		meta = super().run_metadata()
		meta.update(
			{
				"has_source": self.source is not None,
				"model_variant": "susyym_3d",
				"fermion_mass": self.fermion_mass,
				"boson_mass": self.boson_mass,
				"det_coeff": self.det_coeff,
				"pfaffian_every": self.pfaffian_every,
			}
		)
		return meta
