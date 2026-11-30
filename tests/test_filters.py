import numpy as np
import pytest

from statefusion import model as m
from statefusion.filters import EKF, UKF, SigmaPoints, _robust_cholesky, _state_mean

X0 = np.array([0.0, 0.0, 0.5, 12.0, 0.2, 0.0, 0.0, 0.0, 1.0])
P0 = np.diag([1.0, 1.0, 1e-3, 0.01, 0.01, 1e-6, 1e-4, 1e-4, 1e-4])


def test_sigma_points_reproduce_mean_and_covariance() -> None:
    sp = SigmaPoints(m.N_STATE)
    wm, wc = sp.weights()
    assert wm.sum() == pytest.approx(1.0)
    pts = sp.points(X0, P0)
    mean = wm @ pts
    d = pts - mean
    np.testing.assert_allclose(mean, X0, atol=1e-12)
    np.testing.assert_allclose((d.T * wc) @ d, P0, atol=1e-12)


def test_circular_mean_across_the_branch_cut() -> None:
    pts = np.zeros((2, m.N_STATE))
    pts[:, m.PSI] = [np.pi - 0.1, -np.pi + 0.1]
    mean = _state_mean(pts, np.array([0.5, 0.5]))
    assert abs(abs(mean[m.PSI]) - np.pi) < 1e-9  # naive average would give 0


def test_ukf_matches_ekf_when_uncertainty_is_small() -> None:
    ekf, ukf = EKF(X0, P0 * 1e-4, m.FilterNoise()), UKF(X0, P0 * 1e-4, m.FilterNoise())
    u = np.array([0.2, 0.5, -0.3])
    for _ in range(50):
        ekf.predict(u, 0.01)
        ukf.predict(u, 0.01)
    # the UKF keeps the second-order mean correction (E[cos psi] < cos E[psi]); it is tiny here
    np.testing.assert_allclose(ukf.x, ekf.x, atol=1e-4)
    np.testing.assert_allclose(ukf.p, ekf.p, rtol=2e-3, atol=1e-10)
    z = m.h_gps(ekf.x) + np.array([0.5, -0.5, 0.05, 0.0])
    ie, iu = ekf.update(z, "gps"), ukf.update(z, "gps")
    assert iu.nis == pytest.approx(ie.nis, rel=1e-3)
    np.testing.assert_allclose(ukf.x, ekf.x, atol=1e-5)


@pytest.mark.parametrize("cls", [EKF, UKF])
def test_update_shrinks_covariance_and_keeps_it_psd(cls) -> None:  # type: ignore[no-untyped-def]
    f = cls(X0, P0, m.FilterNoise())
    before = np.trace(f.p)
    info = f.update(np.array([0.3, -0.2, 10.5, 6.0]), "gps")
    assert np.trace(f.p) < before
    assert np.linalg.eigvalsh(f.p).min() > 0
    np.testing.assert_allclose(f.p, f.p.T)
    assert info.innovation.shape == (4,) and info.nis >= 0


@pytest.mark.parametrize("cls", [EKF, UKF])
def test_chi_square_gate_rejects_outliers(cls) -> None:  # type: ignore[no-untyped-def]
    f = cls(X0, P0, m.FilterNoise(), gate=13.28)  # chi2(4) 99 %
    x_before = f.x.copy()
    info = f.update(np.array([80.0, -60.0, 10.5, 6.0]), "gps")  # 100 m jump
    assert not info.accepted
    np.testing.assert_array_equal(f.x, x_before)


def test_wheel_update_learns_scale_factor() -> None:
    p = P0.copy()
    p[m.SW, m.SW] = 0.05**2
    f = EKF(X0, p, m.FilterNoise())
    true_scale = 1.04
    for _ in range(200):
        f.update(np.array([true_scale * 12.0]), "wheel")
        f.update(np.array([0, 0, 12.0 * np.cos(0.5), 12.0 * np.sin(0.5)]), "gps")
    assert f.x[m.SW] == pytest.approx(true_scale, abs=0.01)


def test_robust_cholesky_handles_semidefinite() -> None:
    a = np.array([[1.0, 1.0], [1.0, 1.0]])  # rank 1
    low = _robust_cholesky(a)
    np.testing.assert_allclose(low @ low.T, a, atol=1e-8)
    with pytest.raises(np.linalg.LinAlgError):
        _robust_cholesky(-np.eye(2))
