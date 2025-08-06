import os
from datetime import datetime
import numpy as np
import h5py
import astropy.units as u
from astropy.coordinates import SkyCoord
from orbitas.decorators import requires_library

def write_orbit_family(orbit_object, filename, header=None, rewrite=False):
    """
    Write satellite orbit data to an HDF5 file.

    Parameters
    ----------
    orbit_object : object
        Object containing .pos.xyz, .vel.xyz, .time, and .satnames attributes.
    filename : str
        Path to HDF5 file to write.
    header : dict, optional
        Dictionary of metadata to store in the root group as attributes.
    rewrite : bool, optional
        If True, overwrite existing file. If False, do nothing if file exists.
    """

    if os.path.exists(filename):
        if not rewrite:
            print(f"[INFO] File '{filename}' already exists. Use rewrite=True to overwrite.")
            return
        else:
            os.remove(filename)
            print(f"[INFO] Overwriting existing file '{filename}'.")

    # Get orbit array data
    pos = orbit_object.pos.xyz.value
    vel = orbit_object.vel.d_xyz.value
    time = orbit_object.t.value
    tracernames = orbit_object.tracernames
    # Get orbit units
    pos_units = orbit_object.pos.xyz.unit
    vel_units = orbit_object.vel.d_xyz.unit
    time_units = orbit_object.t.unit
    print(pos.shape, vel.shape, time.shape, pos_units, vel_units, time_units)

    assert pos_units.physical_type == 'length'
    assert vel_units.physical_type == 'velocity' 
    assert time_units.physical_type == 'time'


    _, L, N = pos.shape  # Shape assumed to be (3, L, N)

    with h5py.File(filename, 'w') as f:
        # === Add metadata to root group ===
        f.attrs['created_on'] = datetime.now().isoformat()
        # Add custom header attributes
        if header is not None:
            for key, value in header.items():
                try:
                    f.attrs[key] = value
                except TypeError:
                    print(f"[WARNING] Cannot store attribute '{key}' of type {type(value)}")
        
        f.attrs['pos_units'] = str(pos_units)
        f.attrs['vel_units'] = str(vel_units)
        f.attrs['time_units'] = str(time_units)

        # === Write each satellite ===
        for i, sat in enumerate(tracernames):
            grp = f.create_group(sat)
            grp.create_dataset('pos', data=pos[:, :, i])
            grp.create_dataset('vel', data=vel[:, :, i])
            grp.create_dataset('time', data=time)  # Assuming time is shared

def read_orbit_hdf5(filename, select_tracers=None):
    """
    Read multiple satellites' orbit data from an HDF5 file.

    Parameters
    ----------
    filename : str
        Path to the HDF5 file.
    selected_satnames : list of str, optional
        List of satellite names to load. If None, load all.

    Returns
    -------
    satnames : list of str
        Names of satellites loaded.
    pos : ndarray
        Position array of shape (3, L, N).
    vel : ndarray
        Velocity array of shape (3, L, N).
    time : ndarray
        Time array of shape (L,)
    """
    with h5py.File(filename, 'r') as f:
        all_names = list(f.keys())
        tracernames = select_tracers or all_names
        N = len(tracernames)

        # Load orbit units

        pos_units = f.attrs['pos_units']
        vel_units = f.attrs['vel_units']
        time_units = f.attrs['time_units']

        assert u.Unit(pos_units).physical_type == 'length' 
        assert u.Unit(vel_units).physical_type == 'velocity' 
        assert u.Unit(time_units).physical_type == 'time'


        # Load shape from first satellite
        first = f[tracernames[0]]
        pos0 = np.array(first['pos'])  # (3, L)
        vel0 = np.array(first['vel'])  # (3, L)
        time = np.array(first['time']) # (L,)

        L = pos0.shape[1]

        pos = np.empty((3, L, N))
        vel = np.empty((3, L, N))

        pos[:, :, 0] = pos0
        vel[:, :, 0] = vel0

        for i, name in enumerate(tracernames[1:], start=1):
            pos[:, :, i] = f[name]['pos']
            vel[:, :, i] = f[name]['vel']
            # Assumes shared time for all satellites

    return tracernames, pos, vel, time, [pos_units, vel_units, time_units]


@requires_library("gala")
def create_gala_orbit(tracernames, pos, vel, time, units):
    """
    Create a gala Orbit object for multiple satellites.

    Parameters
    ----------
    tracerames : list of str
        Names of the satellites, length N.
    pos : ndarray
        Position array of shape (3, L, N).
    vel : ndarray
        Velocity array of shape (3, L, N).
    time : ndarray
        Time array of shape (L,)

    Returns
    -------
    orbit : gala.dynamics.Orbit
        Gala orbit object with multiple satellites.
    """
    import gala.dynamics as gd
    orbit = gd.Orbit(pos*u.Unit(units[0]), vel*u.Unit(units[1]), t=time*u.Unit(units[2]))
    orbit.tracernames = tracernames
    return orbit

@requires_library("galpy")
def create_galpy_orbit(tracernames, pos, vel, time, units):
    """
    In galpy the Orbit oject is created with astorpy skycoord
    """
    import galpy.orbit as go
    orbit_coords = SkyCoord(
        x=pos[0, :, :]*u.Unit(units[0]), y=pos[1, :, :]*u.Unit(units[0]), z=pos[2, :, :]*u.Unit(units[0]),
        v_x=vel[0, :, :]*u.Unit(units[1]), v_y=vel[1, :, :]*u.Unit(units[1]), v_z=vel[2, :, :]*u.Unit(units[1]),
        frame='galactocentric', representation_type='cartesian'
    )
    time = u.Quantity(time, unit=units[2])
    
    orbit = go.Orbit(orbit_coords)
    orbit.names = tracernames
    orbit.time = time 
    return orbit

def read_orbit(filename, package, select_tracers=None):
    """
    Read a satellite's orbit from HDF5 and return a gala Orbit object.

    Parameters
    ----------
    filename : str
        Path to the HDF5 file.
    selected_satnames : list of str, optional
        List of satellite names to load. If None, load all.

    Returns
    -------
    orbit : gala.dynamics.Orbit
    """
    tracernames, pos, vel, time, units = read_orbit_hdf5(filename, 
                                                         select_tracers=select_tracers)
        
    if package == 'gala':
        orbit = create_gala_orbit(tracernames, pos, vel, time, units)
    elif package == 'galpy':
        orbit = create_galpy_orbit(tracernames, pos, vel, time, units)
    return orbit
