import numba as nb
import numpy as np
import pytest
import scipy.stats as sc

from numba_stats import binom

# NC and KC are all combinations of n and k from 0 to 10
N = np.arange(10)
NC = []
KC = []
for n in N:
    for k in range(n + 1):
        NC.append(n)
        KC.append(k)
NC = np.array(NC, np.float64)
KC = np.array(KC, np.float64)


@pytest.mark.parametrize("p", np.linspace(0, 1, 5))
def test_pmf(p):
    got = binom.pmf(KC, NC, p)
    expected = sc.binom.pmf(KC, NC, p)
    np.testing.assert_allclose(got, expected)


@pytest.mark.parametrize("p", np.linspace(0, 1, 5))
def test_cdf(p):
    got = binom.cdf(KC, NC, p)
    expected = sc.binom.cdf(KC, NC, p)
    np.testing.assert_allclose(got, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("p", [0, 0.25, 1])
@pytest.mark.parametrize("name", ["pmf", "logpmf", "cdf"])
def test_support(name, p, dtype):
    k = np.array([-2, -1, 0, 1, 3, 4, -1, 0, 1], dtype=dtype)
    n = np.array([3, 3, 3, 3, 3, 3, 0, 0, 0], dtype=dtype)
    got = getattr(binom, name)(k, n, dtype(p))
    expected = getattr(sc.binom, name)(k.astype(float), n.astype(float), p)
    assert got.dtype == dtype
    np.testing.assert_allclose(got, expected, rtol=5 * np.finfo(dtype).eps)


@pytest.mark.parametrize("n", np.arange(0, 10, 2))
@pytest.mark.parametrize("p", np.linspace(0, 1, 5))
def test_rvs(n, p):
    got = binom.rvs(n, p, size=1000, random_state=1)

    @nb.njit
    def expected():
        np.random.seed(1)
        return np.random.binomial(n, p, 1000)

    np.testing.assert_equal(got, expected())
