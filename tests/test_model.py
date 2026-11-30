import numpy as np
import pytest

from statefusion import model as m

RNG = np.random.default_rng(7)


def random_state() -> np.ndarray:
    x = np.array([10.0, -4.0, 2.9, 15.0, 0.6, 0.01, 0.1, -0.05, 1.02])
    return x + RNG.normal(0, 0.1, m.N_STATE)


def numeric_jacobian(fun, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    cols = []
    for i in range(len(x)):
        d = np.zeros_like(x)
        d[i] = eps
        diff = fun(x + d) - fun(x - d)
        if diff.shape[-1] == m.N_STATE:
            diff[m.PSI] = m.wrap_angle(diff[m.PSI])
        cols.append(diff / (2 * eps))
    return np.stack(cols, axis=-1)


@pytest.mark.parametrize("dt", [0.01, 0.05])
def test_transition_jacobian_matches_finite_differences(dt: float) -> None:
    x, u = random_state(), np.array([0.3, 1.2, -2.0])
    analytic = m.jacobian_discrete(x, u, dt)
    numeric = numeric_jacobian(lambda s: m.f_discrete(s, u, dt), x)
    np.testing.assert_allclose(analytic, numeric, atol=1e-7)


def test_continuous_input_jacobian() -> None:
    x, u = random_state(), np.array([0.3, 1.2, -2.0])
    _, b = m.jacobian_continuous(x, u)
    numeric = numeric_jacobian(lambda v: m.f_continuous(x, v), u)
    np.testing.assert_allclose(b, numeric, atol=1e-7)


@pytest.mark.parametrize(("h", "jac"), [(m.h_gps, m.H_gps), (m.h_wheel, m.H_wheel)])
def test_measurement_jacobians(h, jac) -> None:  # type: ignore[no-untyped-def]
    x = random_state()
    np.testing.assert_allclose(jac(x), numeric_jacobian(h, x), atol=1e-7)


def test_models_are_vectorised_over_sigma_points() -> None:
    xs = np.stack([random_state() for _ in range(5)])
    u = np.array([0.1, 0.5, 0.2])
    batched = m.f_discrete(xs, u, 0.01)
    for i, x in enumerate(xs):
        np.testing.assert_allclose(batched[i], m.f_discrete(x, u, 0.01))
        np.testing.assert_allclose(m.h_gps(xs)[i], m.h_gps(x))


def test_wrap_angle_range() -> None:
    a = np.linspace(-10, 10, 1001)
    w = m.wrap_angle(a)
    assert np.all((w >= -np.pi) & (w < np.pi))
    np.testing.assert_allclose(np.sin(w), np.sin(a), atol=1e-12)
    np.testing.assert_allclose(np.cos(w), np.cos(a), atol=1e-12)


def test_straight_line_kinematics() -> None:
    # driving north-east at 10 m/s with no rotation for 1 s
    x = np.array([0, 0, np.pi / 4, 10.0, 0, 0, 0, 0, 1.0])
    for _ in range(100):
        x = m.f_discrete(x, np.zeros(3), 0.01)
    np.testing.assert_allclose(x[[m.PE, m.PN]], [10 / np.sqrt(2)] * 2, atol=1e-9)


def test_process_noise_is_symmetric_psd_and_scales_with_dt() -> None:
    x, u = random_state(), np.array([0.3, 1.0, 0.0])
    q1 = m.process_noise(x, u, 0.01, m.FilterNoise())
    q2 = m.process_noise(x, u, 0.02, m.FilterNoise())
    np.testing.assert_allclose(q1, q1.T)
    assert np.linalg.eigvalsh(q1).min() >= -1e-15
    np.testing.assert_allclose(q2, 2 * q1)
