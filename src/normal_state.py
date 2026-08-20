"""
Normal-state Hamiltonian utilities for twisted bilayer cuprates.

This module constructs

1. intralayer nearest- and next-nearest-neighbor hopping,
2. phenomenological interlayer tunneling,
3. the complete hopping list,
4. the momentum-space normal-state Hamiltonian H(k).

"""

import math
import numpy as np
from numba import njit
__all__ = [
    "build_hopping_parameters",
    "build_intralayer_hopping",
    "build_interlayer_tunneling",
    "build_hopping_model",
    "build_normal_hamiltonian",
    "precompute_normal_hamiltonians",
]

from src.lattice import (
    commensurate_geometry,
    pointindex,
)


def build_hopping_parameters(t, tprime):
    """
    Construct the nearest- and next-nearest-neighbor hopping list.

    Parameters
    ----------
    t : float
        Nearest-neighbor hopping.

    tprime : float
        Next-nearest-neighbor hopping.

    Returns
    -------
    hop : list of tuples

        Each tuple has the form

            (dx, dy, hopping_amplitude)
    """

    hop = [
        (0, 1, -t),
        (0, -1, -t),
        (1, 0, -t),
        (-1, 0, -t),

        (1, 1, -tprime),
        (1, -1, -tprime),
        (-1, 1, -tprime),
        (-1, -1, -tprime),
    ]

    return hop


def build_intralayer_hopping(m, n, t, tprime):
    """
    Construct the intralayer hopping terms in the moire unit cell.

    This reproduces hopping() from the trusted notebook.

    Returns
    -------
    twistpoints : list of tuples

        Each hopping term has the form

            (Rx, Ry, site_i, site_j, amplitude)

        where Rx and Ry specify the moire unit cell coordinates of site_j .
    """

    theta, lat, _ = commensurate_geometry(m, n)

    points = pointindex(m, n)

    hop = build_hopping_parameters(
        t,
        tprime,
    )

    twistpoints = []

    r_x = 0
    r_y = 0

    for k in range(len(hop)):

        for i in range(len(points)):

            vec = []

            vec.append(
                [
                    lat
                    * np.cos(
                        points[i][3] * theta
                    ),
                    lat
                    * np.sin(
                        points[i][3] * theta
                    ),
                ]
            )

            vec.append(
                [
                    -lat
                    * np.sin(
                        points[i][3] * theta
                    ),
                    lat
                    * np.cos(
                        points[i][3] * theta
                    ),
                ]
            )

            r_x = (
                (
                    points[i][0]
                    + hop[k][0]
                )
                * np.cos(
                    points[i][3] * theta
                )
                +
                (
                    points[i][1]
                    + hop[k][1]
                )
                * np.sin(
                    points[i][3] * theta
                )
            ) / lat

            r_y = (
                (
                    points[i][1]
                    + hop[k][1]
                )
                * np.cos(
                    points[i][3] * theta
                )
                -
                (
                    points[i][0]
                    + hop[k][0]
                )
                * np.sin(
                    points[i][3] * theta
                )
            ) / lat

            r_x1 = math.floor(
                np.round(
                    r_x,
                    decimals=4,
                )
            )

            r_y1 = math.floor(
                np.round(
                    r_y,
                    decimals=4,
                )
            )

            r_x2 = (
                points[i][0]
                + hop[k][0]
            ) - (
                r_x1 * vec[0][0]
                + r_y1 * vec[1][0]
            )

            r_y2 = (
                points[i][1]
                + hop[k][1]
            ) - (
                r_x1 * vec[0][1]
                + r_y1 * vec[1][1]
            )

            for j in range(len(points)):

                if (
                    int(
                        np.round(
                            r_x2,
                            decimals=4,
                        )
                    )
                    == points[j][0]
                    and
                    int(
                        np.round(
                            r_y2,
                            decimals=4,
                        )
                    )
                    == points[j][1]
                    and
                    points[i][3]
                    == points[j][3]
                ):

                    twistpoints.append(
                        (
                            r_x1,
                            r_y1,
                            points[i][2],
                            points[j][2],
                            hop[k][2],
                        )
                    )

    return twistpoints


def build_interlayer_tunneling(
    m,
    n,
    dist,
    c,
    g0,
    rho,
):
    """
    Construct phenomenological interlayer tunneling terms.

    The tunneling amplitude is

        g0 * exp[-(r - c)/rho]

    where c is the interlayer distance and rho is the dampling factor.

  
    """

    theta, lat, _ = commensurate_geometry(m, n)

    points = pointindex(m, n)

    r_x = 0
    r_y = 0

    pdist = dist**2 - c**2

    tunnelpoints = []

    for i in range(len(points)):

        r_x = (
            points[i][0]
            * np.cos(
                points[i][3] * theta
            )
            +
            points[i][1]
            * np.sin(
                points[i][3] * theta
            )
        )

        r_y = (
            points[i][1]
            * np.cos(
                points[i][3] * theta
            )
            -
            points[i][0]
            * np.sin(
                points[i][3] * theta
            )
        )

        for j in range(len(points)):

            if points[i][3] != points[j][3]:

                r_x1 = (
                    points[j][0]
                    * np.cos(
                        points[j][3]
                        * theta
                    )
                    +
                    points[j][1]
                    * np.sin(
                        points[j][3]
                        * theta
                    )
                )

                r_y1 = (
                    points[j][1]
                    * np.cos(
                        points[j][3]
                        * theta
                    )
                    -
                    points[j][0]
                    * np.sin(
                        points[j][3]
                        * theta
                    )
                )

                for i1 in range(21):

                    for j1 in range(21):

                        dx = (
                            r_x
                            - r_x1
                            - (i1 - 10) * lat
                        )

                        dy = (
                            r_y
                            - r_y1
                            - (j1 - 10) * lat
                        )

                        if (
                            dx**2 + dy**2
                            <= pdist
                        ):

                            distance_3d = np.sqrt(
                                dx**2
                                + dy**2
                                + c**2
                            )

                            amplitude = (
                                g0
                                * np.exp(
                                    -(
                                        distance_3d
                                        - c
                                    )
                                    / rho
                                )
                            )

                            tunnelpoints.append(
                                (
                                    i1 - 10,
                                    j1 - 10,
                                    points[i][2],
                                    points[j][2],
                                    amplitude,
                                )
                            )

    return tunnelpoints


def build_hopping_model(
    m,
    n,
    t,
    tprime,
    dist,
    c,
    g0,
    rho,
):
    """
    Combine intralayer hopping and interlayer tunneling.
    """

    twistpoints1 = build_intralayer_hopping(
        m,
        n,
        t,
        tprime,
    )

    twistpoints2 = build_interlayer_tunneling(
        m,
        n,
        dist,
        c,
        g0,
        rho,
    )

    twistpointsfinal = []

    for i in range(len(twistpoints1)):
        twistpointsfinal.append(
            twistpoints1[i]
        )

    for i in range(len(twistpoints2)):
        twistpointsfinal.append(
            twistpoints2[i]
        )

    return twistpointsfinal

@njit(cache=False)
def build_normal_hamiltonian(
    kx,
    ky,
    twistpoints,
    num,
):
    """
    Numba compatible version of the normal-state Hamiltonian without mu.

    The chemical potential is added later when constructing the
    BdG Hamiltonian.
    """

    matrix_size = int(
        num / 2
    )

    H3 = np.zeros(
        (
            matrix_size,
            matrix_size,
        ),
        dtype=np.complex128,
    )

    for i in range(
        len(twistpoints)
    ):

        row = (
            int(
                twistpoints[i, 2]
            )
            - 1
        )

        col = (
            int(
                twistpoints[i, 3]
            )
            - 1
        )

        H3[row, col] += (
            twistpoints[i, 4]
            * np.exp(
                -1j
                * (
                    kx
                    * twistpoints[i, 0]
                    +
                    ky
                    * twistpoints[i, 1]
                )
            )
        )

    return H3


@njit(cache=False)
def precompute_normal_hamiltonians(
    kmat,
    twistpoints,
    num,
):
    """
    Precompute H(k) and H(-k) for every momentum point.

    This avoids rebuilding the normal-state Hamiltonian during
    every self-consistency iteration.
    """

    nk = len(kmat)

    matrix_size = int(
        num / 2
    )

    Hk = np.zeros(
        (
            nk,
            matrix_size,
            matrix_size,
        ),
        dtype=np.complex128,
    )

    Hmk = np.zeros(
        (
            nk,
            matrix_size,
            matrix_size,
        ),
        dtype=np.complex128,
    )

    for i in range(nk):

        kx = kmat[i, 0]
        ky = kmat[i, 1]

        Hk[i] = build_normal_hamiltonian(
            kx,
            ky,
            twistpoints,
            num,
        )

        Hmk[i] = build_normal_hamiltonian(
            -kx,
            -ky,
            twistpoints,
            num,
        )

    return Hk, Hmk