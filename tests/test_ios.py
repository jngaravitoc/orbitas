import pytest
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import astropy.units as u
from orbitas.ios import write_orbit_family, read_orbit_hdf5, create_gala_orbit, create_galpy_orbit

@pytest.fixture
def dummy_orbit():
    N = 2  # Number of satellites
    L = 5  # Number of time steps
    pos = np.random.rand(3, L, N) * 10
    vel = np.random.rand(3, L, N) * 100
    time = np.linspace(0, 1, L)
    tracernames = [f"orbit_{i}" for i in range(N)]

    orbit = SimpleNamespace()
    orbit.pos = SimpleNamespace(xyz=u.Quantity(pos, unit=u.kpc))
    orbit.vel = SimpleNamespace(d_xyz=u.Quantity(vel, unit=u.km/u.s))
    orbit.t = u.Quantity(time, unit=u.Gyr)
    orbit.tracernames = tracernames

    return orbit

def test_write_and_read_orbit_family(dummy_orbit):
    """Test writing and reading an orbit family to and from an HDF5 file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        filename = os.path.join(tmpdir, "test_orbit.hdf5")

        write_orbit_family(dummy_orbit, filename)

        assert os.path.exists(filename)

        tracernames, pos, vel, time, units = read_orbit_hdf5(filename)

        assert tracernames == dummy_orbit.tracernames
        assert pos.shape == dummy_orbit.pos.xyz.shape
        assert vel.shape == dummy_orbit.vel.d_xyz.shape
        np.testing.assert_allclose(time, dummy_orbit.t.value)
        assert all(isinstance(u.Unit(unit), u.UnitBase) for unit in units)

def test_create_gala_orbit(dummy_orbit):
    orbit = create_gala_orbit(
        dummy_orbit.tracernames,
        dummy_orbit.pos.xyz.value,
        dummy_orbit.vel.d_xyz.value,
        dummy_orbit.t.value,
        [str(dummy_orbit.pos.xyz.unit), str(dummy_orbit.vel.d_xyz.unit), str(dummy_orbit.t.unit)]
    )

    assert hasattr(orbit, 'tracernames')
    assert orbit.pos.xyz.shape == dummy_orbit.pos.xyz.shape
    assert orbit.__class__.__module__ == "gala.dynamics.orbit"

def test_create_galpy_orbit(dummy_orbit):
    orbit = create_galpy_orbit(
        dummy_orbit.tracernames,
        dummy_orbit.pos.xyz.value,
        dummy_orbit.vel.d_xyz.value,
        dummy_orbit.t.value,
        [str(dummy_orbit.pos.xyz.unit), str(dummy_orbit.vel.d_xyz.unit), str(dummy_orbit.t.unit)]
    )

    assert hasattr(orbit, 'names')
    assert orbit.x().shape == dummy_orbit.pos.xyz[0].shape
    assert orbit.__class__.__module__ == "galpy.orbit.Orbits"



