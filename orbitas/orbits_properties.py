import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord, Longitude, Latitude

class OrbitsProperties:
    def __init__(self, orbit, with_tracers=None, without_tracers=None):
        self.orbit = self._apply_satellite_mask(orbit, with_tracers, without_tracers)
        self.pos = orbit.pos
        self.vel = orbit.vel
        self.ntimes, self.nsats = orbit.shape
        self.tracernames = orbit.tracernames

    def _apply_tracers_mask(self, orbit, without_tracers, with_tracers):
        """
        Return a new orbit object with masked satellites removed.

        Parameters
        ----------
        orbit : object
            Orbit-like object with pos, vel, tracernames, and other attrs.
        mask_satellites : list of str
            Names of satellites to exclude.

        Returns
        -------
        masked_orbit : object
            New orbit object with satellites removed.
        """
        if without_tracers is None:
            return orbit

        # Create boolean mask of satellites to keep
        tracernames = np.array(orbit.tracernames)
        keep_mask = ~np.isin(tracernames, without_tracers)
        kept_names = tracernames[keep_mask]

        # Create a shallow copy
        masked_orbit = type(orbit)()
        masked_orbit.tracernames = kept_names

        # Apply mask to attributes
        for attr in dir(orbit):
            if attr.startswith('_'):
                continue
            value = getattr(orbit, attr)
            if isinstance(value, u.Quantity) and hasattr(value, 'shape'):
                if value.shape[-1] == len(tracernames):
                    # Apply mask to last axis
                    masked_value = value[..., keep_mask]
                    setattr(masked_orbit, attr, masked_value)
            elif isinstance(value, np.ndarray) and value.shape and value.shape[-1] == len(tracernames):
                setattr(masked_orbit, attr, value[..., keep_mask])
            else:
                setattr(masked_orbit, attr, value)

        return masked_orbit

    def distance(self):
        """
        Computes the distance of the orbit from the origin.
        
        Returns:
        --------
        dist : np.array
            Distance of the orbit from the origin.
        """
        self.orbit.distance = np.linalg.norm(self.pos.xyz, axis=0)
        assert self.orbit.distance.shape == self.orbit.pos.shape, \
            "Distance array shape does not match position array shape."

    def galactic_coordinates(self):
        """
        Convert orbit positions from cartesian coordinates to Galactic (l, b).
        Sets attributes `self.orbit.lon` and `self.orbit.lat`.

        Longitude is wrapped at ±180 degrees.
        """
        c_gal = SkyCoord(
            self.orbit.pos, 
            representation_type='cartesian',
            frame='galactic'
            )
        
        self.orbit.lon = c_gal.spherical.lon.wrap_at(180 * u.deg)
        self.orbit.lat = c_gal.spherical.lat
        
    def vel_cartesian_to_spherical(self):
        """
        Transform velocity vectors from cartesian to spherical coordinates.

        Assumes:
            - Positions are in cartesian (x, y, z)
            - Velocities are in cartesian (d_x, d_y, d_z)
            - Distance has been computed

        Returns
        -------
        None. Sets:
            - self.orbit.vrad
            - self.orbit.vtheta
            - self.orbit.vphi
        TODO
        ----
            - Check if this function would be best written with astropy! 
        """
        # Ensure distance is computed
        if not hasattr(self.orbit, "distance"):
            self.distance()

        r = self.orbit.distance
        theta = np.arccos(self.pos.z/r)
        phi = np.arctan2(self.pos.y, self.pos.x)

        sin_theta = np.sin(theta)
        cos_theta = np.cos(theta)
        sin_phi = np.sin(phi)
        cos_phi = np.cos(phi)

        v_r = (
            sin_theta * cos_phi * self.vel.d_x +
            sin_theta * sin_phi * self.vel.d_y +
            cos_theta * self.vel.d_z
        )

        v_theta = (
            cos_theta * cos_phi * self.vel.d_x +
            cos_theta * sin_phi * self.vel.d_y -
            sin_theta * self.vel.d_z
        )

        v_phi = -sin_phi * self.vel.d_x + cos_phi * self.vel.d_y

        self.orbit.vrad = v_r.to(u.km/u.s)
        self.orbit.vtheta = v_theta.to(u.km/u.s)
        self.orbit.vphi = v_phi.to(u.km/u.s)

    def orbital_poles(self):

        """
        Compute the orbital poles from position and velocity arrays of shape (3, L, N).

        Returns
        -------
        op_l : `~astropy.coordinates.Longitude`
            Galactic longitude of the orbital pole, in degrees [0, 360).
        op_b : `~astropy.coordinates.Latitude`
            Galactic latitude of the orbital pole, in degrees [-90, 90].

        Notes
        -----
        This function computes the orbital pole (direction of angular momentum vector)
        for each orbit at each time step, using the cross product of position and velocity.

        Assumes:
            - self.pos: Quantity with shape (3, L, N), in kpc
            - self.vel: Quantity with shape (3, L, N), in km/s
        """
        r = self.pos.xyz.to(u.kpc)        # shape (3, L, N)
        v = self.vel.d_xyz.to(u.kpc/u.Gyr)     # shape (3, L, N)

        # Reshape to (..., 3) format for cross product: (L*N, 3)
        r_flat = np.moveaxis(r, 0, -1).reshape(-1, 3)  # shape (L*N, 3)
        v_flat = np.moveaxis(v, 0, -1).reshape(-1, 3)

        # Compute angular momentum vectors (still in physical units)
        L_flat = np.cross(r_flat, v_flat) * r.unit * v.unit  # (L*N, 3)

        # Normalize
        L_norm = np.linalg.norm(L_flat, axis=1) * L_flat.unit
        L_unit = (L_flat.T / L_norm).T  # shape (L*N, 3), unitless

        x, y, z = L_unit.T

        # Convert to dimensionless before trig functions
        #x, y, z = L_unit.T
        x = x.value
        y = y.value
        z = z.value

        # Compute spherical coordinates
        op_b = np.arcsin(z) * u.rad
        op_l = np.arctan2(y, x) * u.rad

        # Wrap and reshape back to (L, N)
        op_l = Longitude(op_l, wrap_angle=360 * u.deg).reshape(r.shape[1:])
        op_b = Latitude(op_b).reshape(r.shape[1:])

        # Save to orbit object
        self.orbit.op_l = op_l.degree  # shape (L, N)
        self.orbit.op_b = op_b.degree  # shape (L, N)
    
