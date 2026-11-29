"""Physics checks for the hydrogen wavefunctions.

Integrals are evaluated on a product quadrature in spherical coordinates:
Gauss-Legendre in cos(theta), uniform trapezoid in phi (exact for
trigonometric polynomials) and composite Gauss-Legendre in r.
Lengths are in angstroms, so |psi|^2 has units of 1/Å^3.
"""
import itertools

import numpy as np
import pytest

from wavefunction import PSI_nlm, PSI_real, a0, hybrid_psi
from wavefunction.wavefunction import make_psi, psis

N_MAX = 4
STATES = [(n, l, m) for n in range(1, N_MAX + 1)
          for l in range(n) for m in range(-l, l + 1)]


def _grid(n_per_panel=24, n_theta=20, n_phi=24):
    # composite Gauss-Legendre in r on geometrically growing panels (dense near the nucleus)
    edges = np.concatenate([[0.0], a0 * 0.25 * 2.0 ** np.arange(10)])   # up to ~68 Å
    t, wt = np.polynomial.legendre.leggauss(n_per_panel)
    r = np.concatenate([(b - a) / 2 * t + (a + b) / 2 for a, b in zip(edges[:-1], edges[1:])])
    wr = np.concatenate([(b - a) / 2 * wt for a, b in zip(edges[:-1], edges[1:])])
    u, wu = np.polynomial.legendre.leggauss(n_theta)   # u = cos(theta)
    phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    wphi = np.full(n_phi, 2 * np.pi / n_phi)

    R, U, P = np.meshgrid(r, u, phi, indexing="ij")
    S = np.sqrt(1 - U**2)
    x, y, z = R * S * np.cos(P), R * S * np.sin(P), R * U
    w = (wr * r**2)[:, None, None] * wu[None, :, None] * wphi[None, None, :]
    return x, y, z, w


GRID = _grid()


def _inner(f, g):
    x, y, z, w = GRID
    return np.sum(np.conj(f(x, y, z)) * g(x, y, z) * w)


@pytest.mark.parametrize("n,l,m", STATES)
def test_complex_orbital_normalized(n, l, m):
    norm = _inner(lambda *q: PSI_nlm(*q, n, l, m), lambda *q: PSI_nlm(*q, n, l, m))
    assert norm.real == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("n,l,m", STATES)
def test_real_orbital_is_real(n, l, m):
    x, y, z, _ = GRID
    psi = PSI_real(x, y, z, n, l, m)
    assert np.max(np.abs(psi.imag)) < 1e-12 * max(1.0, np.max(np.abs(psi.real)))


def test_real_orbitals_orthonormal():
    """<psi_i|psi_j> = delta_ij for every pair of real orbitals up to n = N_MAX."""
    fs = [make_psi(*s) for s in STATES]
    x, y, z, w = GRID
    vals = np.array([f(x, y, z).real.ravel() for f in fs])
    gram = (vals * w.ravel()) @ vals.T
    assert np.allclose(gram, np.eye(len(STATES)), atol=1e-6)


def test_finite_at_nucleus():
    """r = 0 must not produce NaN (theta used to be read from uninitialised memory)."""
    origin = np.zeros(3)
    for n, l, m in STATES:
        assert np.all(np.isfinite(PSI_nlm(origin, origin, origin, n, l, m)))
    # 1s at the nucleus: 1/sqrt(pi a0^3)
    assert PSI_nlm(np.array(0.0), np.array(0.0), np.array(0.0), 1, 0, 0).real == \
        pytest.approx(1 / np.sqrt(np.pi * a0**3))


def test_real_orbital_orientation():
    """Real combinations point along the textbook axes: m=+1 -> p_x, m=-1 -> p_y, m=0 -> p_z."""
    d = 2 * a0
    e = np.eye(3) * d
    for m, axis in [(1, 0), (-1, 1), (0, 2)]:
        v = PSI_real(e[:, 0], e[:, 1], e[:, 2], 2, 1, m).real
        assert abs(v[axis]) > 1e-3
        others = [v[i] for i in range(3) if i != axis]
        assert np.allclose(others, 0, atol=1e-12)


@pytest.mark.parametrize("coeffs", [
    [np.sqrt(1/2), np.sqrt(1/2), 0, 0, 0, 0],                      # sp
    [np.sqrt(1/3), np.sqrt(1/6), np.sqrt(1/2), 0, 0, 0],           # sp2
    [np.sqrt(1/4), np.sqrt(1/4), np.sqrt(1/4), np.sqrt(1/4), 0, 0],  # sp3
    [np.sqrt(1/6), np.sqrt(2/3), 0, 0, 0, np.sqrt(1/6)],           # sp3d2
])
def test_hybrid_norm_equals_sum_of_squares(coeffs):
    """Basis is orthonormal, so ||sum c_i psi_i||^2 = sum c_i^2."""
    h = lambda x, y, z: hybrid_psi(x, y, z, coeffs)
    assert _inner(h, h).real == pytest.approx(np.sum(np.square(coeffs)), abs=1e-6)
    assert len(coeffs) == len(psis)
