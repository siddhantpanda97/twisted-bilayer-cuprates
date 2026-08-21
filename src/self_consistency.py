"""
Self-consistency routines for twisted bilayer cuprates.

This module contains the initialization and single-iteration
self-consistency machinery used in the trusted BdG notebook.

The implementation is intentionally kept close to the original
calculation for numerical validation.
"""

import numpy as np
from numba import njit
__all__ = [
    "split_and_flip_array",
    "initialize_gap",
    "self_consistency_iteration",
]
from src.pairing import (
    build_bdg_hamiltonian,
    stack_anomalous_density_matrix,
)


@njit(cache=False)
def split_and_flip_array(arr, indices):
    """
    Reorder the momentum-dependent gap array to reproduce the
    k -> -k mapping used to ensure pauli principle.

    Entries listed in `indices` are preserved while all remaining
    entries are reversed.
    """

    n = arr.shape[0]

    mask = np.zeros(
        n,
        dtype=np.bool_,
    )

    for i in range(len(indices)):
        mask[indices[i]] = True

    n_keep = len(indices)
    n_flip = n - n_keep

    part1 = np.empty(
        (
            n_keep,
            arr.shape[1],
            arr.shape[2],
        ),
        dtype=arr.dtype,
    )

    part2 = np.empty(
        (
            n_flip,
            arr.shape[1],
            arr.shape[2],
        ),
        dtype=arr.dtype,
    )

    keep_counter = 0
    flip_counter = 0

    for i in range(n):

        if mask[i]:

            part1[keep_counter] = arr[i]

            keep_counter += 1

        else:

            part2[flip_counter] = arr[i]

            flip_counter += 1

    part2 = part2[::-1]

    final_array = np.empty_like(arr)

    keep_counter = 0
    flip_counter = 0

    for i in range(n):

        if mask[i]:

            final_array[i] = part1[
                keep_counter
            ]

            keep_counter += 1

        else:

            final_array[i] = part2[
                flip_counter
            ]

            flip_counter += 1

    return final_array


@njit(cache=False)
def initialize_gap(
    kmat,
    num,
):
    """
    Initialize the superconducting order parameter.


    The initial order parameter is diagonal in orbital/site space:

        Delta(k) = 0.3 * (r1 + i*r2) * I.

    where r1 and r2 are stored in columns 2 and 3 of kmat.
    """

    nk = len(kmat)

    norb = int(
        num / 2
    )

    alldk1 = np.zeros(
        (
            nk,
            norb,
            norb,
        ),
        dtype=np.complex128,
    )

    identity_matrix = np.identity(
        norb,
        dtype=np.complex128,
    )

    for i in range(nk):

        alldk1[i] = (
            0.3
            * complex(
                kmat[i, 2],
                kmat[i, 3],
            )
            * identity_matrix
        )

    return alldk1


@njit(cache=False)
def self_consistency_iteration(
    gap,
    mu,
    target_filling,
    Hk,
    Hmk,
    kmat,
    pairing_kernel,
    negative_k_indices,
    T,
    num,
    mixing=0.9,
):
    """
    Perform one full BdG self-consistency iteration.

    Parameters
    ----------
    gap : ndarray
        Current superconducting order parameter with shape
        (nk, norb, norb).

    mu : float
        Current chemical potential.

    target_filling : float
        Desired total filling.

    Hk, Hmk : ndarray
        Precomputed normal-state Hamiltonians H(k) and H(-k).

    kmat : ndarray
        Momentum grid.

    pairing_kernel : ndarray
        Precomputed pairing interaction kernel.

    negative_k_indices : ndarray
        Momentum indices used for the k -> -k symmetrization.

    T : float
        Temperature.

    num : int
        Full BdG Hamiltonian dimension.
    mixing: number between 0 and 1.
            Determines the mixing of the current Order parameter
            and the order paamater in previous iteration.
            mixing*(old_gap)+(1-mixing)*new_gap.
            uses 0.9 unless specified.

    Returns
    -------
    gap_new : ndarray
        Updated superconducting order parameter.

    mu_new : float
        Updated chemical potential.

    current_filling : float
        Filling obtained from the current BdG spectrum.

    convergence : float
        Relative change in the order parameter.

    gap_update_flat : ndarray
        Flattened newly calculated Sc gap before reshaping.

    anomalous_density : ndarray
        Intermediate anomalous expectation-value matrix.
        
    The above two variables and essential to maintain the matrix structure of the self-consistency calculations.
    """

    nk = len(kmat)
    norb = int(num / 2)

    mu_previous = mu

    # ========================================================
    # Allocate BdG eigenvalue/eigenvector arrays
    # ========================================================

    eigenvectors = np.zeros(
        (nk, num, num),
        dtype=np.complex128,
    )

    fermi_diagonal = np.zeros(
        (nk, num, num),
        dtype=np.complex128,
    )

    scaled_eigenvalues = np.zeros(
        (nk, num, num),
        dtype=np.float64,
    )

    max_eigenvalues = np.zeros(
        nk,
        dtype=np.float64,
    )

    min_eigenvalues = np.zeros(
        nk,
        dtype=np.float64,
    )

    # ========================================================
    # BdG diagonalization
    # ========================================================

    for i in range(nk):

        H_bdg = build_bdg_hamiltonian(
            Hk[i],
            Hmk[i],
            gap[i],
            mu,
            num,
        )

        hermitian_norm = np.linalg.norm(
            H_bdg
            - H_bdg.conjugate().T
        )

        if hermitian_norm > 1.0e-4:
            print(
                hermitian_norm,
                "not hermitian",
            )

        w, v = np.linalg.eigh(H_bdg)

        max_eigenvalues[i] = np.max(w)
        min_eigenvalues[i] = np.min(w)

        eigenvectors[i] = np.conjugate(v)

        for row in range(num):

            fermi_diagonal[
                i,
                row,
                row,
            ] = (
                1.0
                /
                (
                    1.0
                    + np.exp(
                        -w[row] / T
                    )
                )
            )

            for col in range(num):

                scaled_eigenvalues[
                    i,
                    row,
                    col,
                ] = (
                    w[col] / T
                )

    # ========================================================
    # Filling
    # ========================================================

    filling_sum = 0.0

    for i in range(nk):

        for row in range(norb):

            for col in range(num):

                eigenvector_weight = (
                    eigenvectors[
                        i,
                        row,
                        col,
                    ]
                    * np.conjugate(
                        eigenvectors[
                            i,
                            row,
                            col,
                        ]
                    )
                )

                fermi_factor = (
                    1.0
                    /
                    (
                        1.0
                        + np.exp(
                            scaled_eigenvalues[
                                i,
                                row,
                                col,
                            ]
                        )
                    )
                )

                filling_sum += np.real(
                    eigenvector_weight
                    * fermi_factor
                )

    current_filling = (
        filling_sum / nk
    )

    # ========================================================
    # Chemical-potential update
    # ========================================================

    div = (
        np.max(max_eigenvalues)
        - np.min(min_eigenvalues)
    ) / (
        3.0 * norb
    )

    mu_new = (
        mu
        + div
        * (
            target_filling
            - current_filling
        )
    )

    mu_new = (
        2.0 * mu_new
        + 8.0 * mu_previous
    ) / 10.0

    # ========================================================
    # Construct anomalous density
    # ========================================================

    anomalous_density = np.zeros(
        (
            nk * norb,
            norb,
        ),
        dtype=np.complex128,
    )

    for i in range(nk):

        row_start = i * norb
        row_end = row_start + norb

        particle_eigenvectors = (
            eigenvectors[
                i,
                :norb,
                :
            ]
        )

        hole_eigenvectors = (
            eigenvectors[
                i,
                norb:num,
                :
            ]
        )

        fermi_values = np.empty(
            num,
            dtype=np.float64,
        )

        for j in range(num):

            fermi_values[j] = np.real(
                fermi_diagonal[
                    i,
                    j,
                    j,
                ]
            )

        weighted_eigenvectors = (
            np.conjugate(
                particle_eigenvectors
            )
            * fermi_values
        )

        anomalous_density[
            row_start:row_end,
            :
        ] = (
            weighted_eigenvectors
            @ hole_eigenvectors.T
        )

    anomalous_density_stacked = (
        stack_anomalous_density_matrix(
            anomalous_density
        )
    )

    gap_update_flat = (
        pairing_kernel
        @ anomalous_density_stacked
    )

    gap_updated = (
        gap_update_flat.reshape(
            nk,
            norb,
            norb,
        )
    )

    # ========================================================
    # Preserve previous gap
    # ========================================================

    gap_previous = gap.copy()

    # ========================================================
    #  mixing
    # ========================================================

    gap_new = mixing * gap+(1-mixing)*gap_updated / nk
    

    # ========================================================
    # k -> -k / transpose symmetrization
    # ========================================================

    reflected_gap = split_and_flip_array(
        gap_new,
        negative_k_indices,
    )

    gap_new = (
        gap_new
        + np.transpose(
            reflected_gap,
            axes=(0, 2, 1),
        )
    ) / 2.0

    # ========================================================
    # Relative convergence
    # ========================================================

    difference_norm = np.sqrt(
        np.sum(
            np.abs(
                gap_new
                - gap_previous
            ) ** 2
        )
    )

    gap_norm = np.sqrt(
        np.sum(
            np.abs(
                gap_new
            ) ** 2
        )
    )

    convergence = (
        difference_norm
        / gap_norm
    )

    return (
        gap_new,
        mu_new,
        current_filling,
        convergence,
    )