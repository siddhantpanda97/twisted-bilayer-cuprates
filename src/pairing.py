"""
Pairing and BdG utilities for twisted bilayer cuprates.

This module contains the nearest-neighbor attractive interaction,
superconducting gap-matrix construction, BdG Hamiltonian construction,
and pairing-kernel utilities used in the self-consistent calculation.

The implementation is intentionally kept close to the trusted
SCSelfconsistent notebook for validation.
"""

import math
import numpy as np
from numba import njit

from src.lattice import (
    commensurate_geometry,
    pointindex,
)
__all__ = [
    "build_interaction_parameters",
    "build_pairing_interactions",
    "build_pairing_interaction_matrix",
    "build_bdg_hamiltonian",
    "expand_interaction_matrix",
    "stack_anomalous_density_matrix",
    "build_pairing_kernel",
]

def build_interaction_parameters(V):
    """
    Construct the nearest-neighbor attractive interaction list for the square lattice.

    Parameters
    ----------
    V : float
        Nearest-neighbor pairing interaction strength.

    Returns
    -------
    inter : list of tuples
        Entries have the form

            (dx, dy, V)
    """

    inter = [
        (0, 1, V),
        (0, -1, V),
        (1, 0, V),
        (-1, 0, V),
    ]

    return inter


def build_pairing_interactions(m, n, V):
    """
    Map the nearest-neighbor attractive interaction onto the
    commensurate moire unit cell.

   
    Returns
    -------
    interpoints : list of tuples

        Each interaction term has the form

            (Rx, Ry, site_i, site_j, V)
    """

    theta, lat, _ = commensurate_geometry(m, n)

    points = pointindex(m, n)

    inter = build_interaction_parameters(V)

    interpoints = []

    for k in range(len(inter)):

        for i in range(len(points)):

            vec = []

            vec.append(
                [
                    lat * np.cos(points[i][3] * theta),
                    lat * np.sin(points[i][3] * theta),
                ]
            )

            vec.append(
                [
                    -lat * np.sin(points[i][3] * theta),
                    lat * np.cos(points[i][3] * theta),
                ]
            )

            r_x = (
                (
                    points[i][0]
                    + inter[k][0]
                )
                * np.cos(
                    points[i][3] * theta
                )
                +
                (
                    points[i][1]
                    + inter[k][1]
                )
                * np.sin(
                    points[i][3] * theta
                )
            ) / lat

            r_y = (
                (
                    points[i][1]
                    + inter[k][1]
                )
                * np.cos(
                    points[i][3] * theta
                )
                -
                (
                    points[i][0]
                    + inter[k][0]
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
                + inter[k][0]
            ) - (
                r_x1 * vec[0][0]
                + r_y1 * vec[1][0]
            )

            r_y2 = (
                points[i][1]
                + inter[k][1]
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

                    interpoints.append(
                        (
                            r_x1,
                            r_y1,
                            points[i][2],
                            points[j][2],
                            inter[k][2],
                        )
                    )

    return interpoints


@njit(cache=False)
def build_pairing_interaction_matrix(
    kx1,
    ky1,
    kx,
    ky,
    interpoints,
    num,
):
    """
    Construct the superconducting interaction matrix between
    two momentum points.
    """

    matrix_size = int(num / 2)

    S = np.zeros(
        (
            matrix_size,
            matrix_size,
        ),
        dtype=np.complex128,
    )

    for i in range(
        len(interpoints)
    ):

        row = (
            int(
                interpoints[i, 2]
            )
            - 1
        )

        col = (
            int(
                interpoints[i, 3]
            )
            - 1
        )

        phase1 = np.exp(
            -1j
            * (
                kx
                * interpoints[i, 0]
                +
                ky
                * interpoints[i, 1]
            )
        )

        phase2 = np.exp(
            1j
            * (
                kx1
                * interpoints[i, 0]
                +
                ky1
                * interpoints[i, 1]
            )
        )

        S[row, col] += (
            interpoints[i, 4]
            * phase1
            * phase2
        )

    return S


@njit(cache=False)
def build_bdg_hamiltonian(
    Hk,
    Hmk,
    gap,
    mu,
    num,
):
    """
    Construct the Bogoliubov-de Gennes Hamiltonian.

    Parameters
    ----------
    Hk : ndarray
        Precomputed normal-state Hamiltonian H(k) without
        the chemical potential.

    Hmk : ndarray
        Precomputed normal-state Hamiltonian H(-k) without
        the chemical potential.

    gap : ndarray
        Superconducting gap matrix at momentum k.

    mu : float
        Chemical potential.

    num : int
        Full BdG Hamiltonian dimension.

    Returns
    -------
    HBDG : ndarray
        Bogoliubov-de Gennes Hamiltonian.
"""

    matrix_size = int(num / 2)

    H_particle = (
        Hk
        - mu
        * np.identity(
            matrix_size,
            dtype=np.complex128,
        )
    )

    H_hole = (
        Hmk
        - mu
        * np.identity(
            matrix_size,
            dtype=np.complex128,
        )
    )

    HBDG = np.zeros(
        (
            num,
            num,
        ),
        dtype=np.complex128,
    )

    for i in range(matrix_size):

        for j in range(matrix_size):

            HBDG[i, j] = (
                H_particle[i, j]
            )

            HBDG[
                i + matrix_size,
                j + matrix_size,
            ] = (
                -np.conjugate(
                    H_hole[i, j]
                )
            )

            HBDG[
                i + matrix_size,
                j,
            ] = np.conjugate(
                gap[j, i]
            )

            HBDG[
                i,
                j + matrix_size,
            ] = gap[i, j]

    return HBDG
"""
we rewrite the interactions V_{ij}(k-k') into a block matrix structure
calculated only once hence reducing the computation time during the self consistency loop.
"""

@njit(cache=False)
def expand_interaction_matrix(matrix):
    """
    Expand a square matrix into the block structure used by the full
    pairing kernel.

    """

    m = matrix.shape[0]

    diagonal_matrix = np.zeros(
        (
            m,
            m**2,
        ),
        dtype=np.complex128,
    )

    for i in range(m):

        diagonal_matrix[
            i,
            i * m:(i + 1) * m,
        ] = matrix[i]

    return diagonal_matrix


@njit(cache=False)
def stack_anomalous_density_matrix(matrix):
    """
    Construct the stacked diagonal representation used in the
    self-consistency calculation.

    """

    m, n = matrix.shape

    stacked_diagonal_matrix = np.zeros(
        (
            m * n,
            n,
        ),
        dtype=np.complex128,
    )

    for i in range(m):

        row_start = i * n

        for j in range(n):

            stacked_diagonal_matrix[
                row_start + j,
                j,
            ] = matrix[i, j]

    return stacked_diagonal_matrix


@njit(cache=False)
def build_pairing_kernel(
    kmat,
    interaction,
    num,
):
    """
    Precompute the momentum-dependent pairing interaction kernel.


    Warning
    -------
    This matrix can become very large as the number of k-points
    and orbitals increases.
    """

    nk = len(kmat)

    first_matrix = build_pairing_interaction_matrix(
        kmat[0, 0],
        kmat[0, 1],
        kmat[0, 0],
        kmat[0, 1],
        interaction,
        num,
    )

    matrix_size = (
        first_matrix.shape[0]
    )

    resulting_size1 = (
        nk
        * matrix_size**2
    )

    resulting_size = (
        nk
        * matrix_size
    )

    pairing_kernel = (
        np.zeros(
            (
                resulting_size,
                resulting_size1,
            ),
            dtype=np.complex128,
        )
    )

    for i in range(nk):

        row_start = (
            i * matrix_size
        )

        row_end = (
            row_start
            + matrix_size
        )

        for j in range(nk):

            column_start = (
                j
                * matrix_size**2
            )

            column_end = (
                column_start
                + matrix_size**2
            )

            interaction_matrix = (
                build_pairing_interaction_matrix(
                    kmat[j, 0],
                    kmat[j, 1],
                    kmat[i, 0],
                    kmat[i, 1],
                    interaction,
                    num,
                )
            )

            pairing_kernel[
                row_start:row_end,
                column_start:column_end,
            ] = expand_interaction_matrix(
                interaction_matrix
            )

    return pairing_kernel
