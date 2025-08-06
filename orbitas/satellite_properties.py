"""
TODO: 
    - Add cross-correlation computation 
    - Add a method to compute the shape tensor for a given time step
"""
import numpy as np

class SatelliteProperties:
    def __init__(self, orbits):
        """
        Initialize the SatelliteProps class.

        Parameters
        ----------
        orbits : object
            Orbit object that must have:
            - `pos.xyz`: ndarray or Quantity with shape (3,L, N), satellite positions
            - `.shape`: returns (L, N) where L is the number of time steps, N is the number of satellites

        Notes
        -----
        This class assumes that the third axis of `pos.xyz` corresponds to different satellites,
        and the second axis corresponds to different time steps.
        NaN values in the position data are ignored in tensor calculations.
        """
         
        self.orbits = orbits
        self.ntimes, self.nsats = self.orbits.shape
    
        if not hasattr(orbits, 'pos') or not hasattr(orbits.pos, 'xyz'):
            raise AttributeError("Orbit object must have 'pos.xyz' attribute.")
    
    def build_shape_tensor(self, xyz):
        """
        Compute the shape tensor for the satellite distribution.

        Parameters
        ----------
        xyz : array, shape (3, N)
            Cartesian coordinates of satellites.

        Returns
        -------
        shape_T : array, shape (3, 3)
            The shape tensor.
        nsats : int
            Number of valid satellites used.
        """
        mask = ~np.isnan(xyz[0])  # Assume NaNs are in same places across dimensions
        xyz_masked = xyz[:, mask]
        nsats = xyz_masked.shape[1]

        if nsats == 0:
            raise ValueError("No satellites available for shape tensor computation.")

        shape_T = np.dot(xyz_masked, xyz_masked.T) / nsats
        return shape_T, nsats

    def axis_ratios(self, shape_T):
        """
        Compute axis ratios s = c/a and q = b/a from the shape tensor.

        Returns
        -------
        s : float
            Minor-to-major axis ratio (c/a)
        q : float
            Intermediate-to-major axis ratio (b/a)
        """
        eival, _ = np.linalg.eigh(shape_T)  # Eigenvalues in ascending order
        a, b, c = eival[::-1]  # descending: a >= b >= c

        s = np.sqrt(c / a)
        q = np.sqrt(b / a)
        return s, q

    def shape(self, return_nsats=False, randomize=False):
        """
        Compute the temporal evolution of axis ratios for all time steps.

        Returns
        -------
        ca_all : ndarray
            Array of minor-to-major axis ratios (c/a) over time.
        ba_all : ndarray
            Array of intermediate-to-major axis ratios (b/a) over time.
        nsats : ndarray, optional
            Number of satellites used per time step (if return_nsats=True).
        """
        if randomize:
            rand_index = np.random.randint(0, self.nsats, self.nsats)
            xyz = self.orbits.pos.xyz.value[:,:, rand_index]  # shape (3, T, N)
            assert xyz.shape == self.orbits.pos.xyz.shape
        else:
            xyz = self.orbits.pos.xyz.value  # shape (3, T, N)

        ca_all = np.zeros(self.ntimes)
        ba_all = np.zeros(self.ntimes)
        nsats_arr = np.zeros(self.ntimes)

        for t in range(self.ntimes):
            shape_T, nsats = self.build_shape_tensor(xyz[:, t, :])
            ca_all[t], ba_all[t] = self.axis_ratios(shape_T)
            nsats_arr[t] = nsats

        if return_nsats:
            return ca_all, ba_all, nsats_arr
        return ca_all, ba_all

    
