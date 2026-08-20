"""
This module contains the commensurate geometry and k-space grid
construction for square lattices used by the self-consistent BdG.
"""

import random
import numpy as np
__all__ = [
    "commensurate_geometry",
    "pointindex",
    "generate_k_grid",
    "boundary_indices",
    "rotated_site_coordinates",
]

def commensurate_geometry(m, n):
    """
    Calculate the geometric quantities for a commensurate twist.

    Parameters
    ----------
    m, n : int
        Integers defining the commensurate twist angle.

    Returns
    -------
    theta : float
        Twist angle in radians.

    lat : float
        Linear size of the moire unit cell in units of the
        original lattice constant.

    num : int
        Total BdG matrix dimension used in the original calculation.

        The number of normal-state orbitals/sites is num / 2.
    """

    theta = np.arctan(m / n)
    lat = np.sqrt(m**2 + n**2)
    num = int(4 * (m**2 + n**2))

    return theta, lat, num


def pointindex(m, n):
    """
    Generate the lattice sites in the commensurate bilayer unit cell.

    Each returned site has the form

        (x, y, site_index, layer)

    where layer = +1 or -1.

    """

    theta, lat, num = commensurate_geometry(m, n)

    points = []
    a = 0

    # ---------------------------------------------------------
    # Layer +1
    # ---------------------------------------------------------

    for i in range(m - 100, m + 100):

        for j in range(n - 100, n + 100):

            radius = np.sqrt(i**2 + j**2)
            angle = np.angle(complex(i, j))

            rotated_x = radius * np.cos(
                angle - theta
            )

            rotated_y = radius * np.sin(
                angle - theta
            )

            if (
                a + 1 <= int(num / 4)
                and 0 <= rotated_x < lat
                and 0 <= rotated_y < lat
            ):

                a += 1

                points.append(
                    (
                        i,
                        j,
                        a,
                        1
                    )
                )

    # ---------------------------------------------------------
    # Layer -1
    # ---------------------------------------------------------

    for i in range(m - 100, m + 100):


        for j in range(n - 100, n + 100):

            radius = np.sqrt(i**2 + j**2)
            angle = np.angle(complex(i, j))

            rotated_x = radius * np.cos(
                theta + angle
            )

            rotated_y = radius * np.sin(
                theta + angle
            )

            if (
                a + 1 <= int(num / 2)
                and 0 <= rotated_x < lat
                and 0 <= rotated_y < lat
            ):

                a += 1

                points.append(
                    (
                        i,
                        j,
                        a,
                        -1
                    )
                )

    return points


def generate_k_grid(knum):
    """
    Generate the momentum grid used in the original calculation.

    The grid consists of knum x knum points centered inside each
    momentum-space cell:

        k = -pi + pi/knum + 2*pi*i/knum

    The third and fourth entries reproduce the random values stored
    in kmat in the original notebook which are later used to define the random inital guess for the gap

    Parameters
    ----------
    knum : int
        Number of k points along each momentum direction.

    Returns
    -------
    kmat : list of tuples
        Each entry is

            (kx, ky, random_1, random_2)
    """

    kmat = []

    for i in range(knum):

        for j in range(knum):

            kx = (
                -np.pi
                + np.pi / knum
                + 2 * np.pi * (i / knum)
            )

            ky = (
                -np.pi
                + np.pi / knum
                + 2 * np.pi * (j / knum)
            )

            random_1 = random.randint(
                -100,
                100
            ) / 100

            random_2 = random.randint(
                -100,
                100
            ) / 100

            kmat.append(
                (
                    kx,
                    ky,
                    random_1,
                    random_2
                )
            )

    return kmat


def boundary_indices(kmat):
    """
    Find the momentum-grid indices lying at kx = -pi or ky = -pi.
    Can lead to possible double counting issues and overestimate the gap sizes at the 
    brillouin zone edges, Choosing an odd nymber of k points eensure none of the boundaries are included.
    """

    indices0 = []

    for i in range(len(kmat)):

        if (
            kmat[i][0] == -np.pi
            or kmat[i][1] == -np.pi
        ):

            indices0.append(i)

    return indices0


def rotated_site_coordinates(m, n):
    """
    Return the real-space coordinates of the sites after rotation.
    Is useful to make figures of the Moire unitcell structure.

    Returns
    -------
    layer1 : list of tuples
        (site_index, x, y) for layer +1.

    layer2 : list of tuples
        (site_index, x, y) for layer -1.
    """

    theta, lat, _ = commensurate_geometry(m, n)

    points = pointindex(m, n)

    layer1 = []
    layer2 = []

    for x0, y0, site_index, layer in points:

        x = (
            x0 * np.cos(layer * theta)
            + y0 * np.sin(layer * theta)
        ) / lat

        y = (
            y0 * np.cos(layer * theta)
            - x0 * np.sin(layer * theta)
        ) / lat

        if layer == 1:

            layer1.append(
                (
                    site_index,
                    x,
                    y
                )
            )

        elif layer == -1:

            layer2.append(
                (
                    site_index,
                    x,
                    y
                )
            )

    return layer1, layer2