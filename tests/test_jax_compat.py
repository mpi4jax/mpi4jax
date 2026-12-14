import importlib
import warnings

import pytest


TEST_VERSIONS = {
    "0.0.0": (0, 0, 0),
    "0.1.61": (0, 1, 61),
    "0.1.61+cuda110": (0, 1, 61),
    "0.1.61a1": (0, 1, 61),
    "0.0.0.0": (0, 0, 0),
    "0.1.60.dev": (0, 1, 60),
}


@pytest.mark.parametrize(
    "fake_version",
    list(TEST_VERSIONS.keys()),
)
def test_versiontuple(fake_version):
    from mpi4jax._src.jax_compat import versiontuple

    assert versiontuple(fake_version) == TEST_VERSIONS[fake_version]


def test_newer_jax_version_does_not_warn(monkeypatch):
    import jax
    import mpi4jax

    monkeypatch.setattr(jax, "__version__", "99.99.99.dev0")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        importlib.reload(mpi4jax._src)
