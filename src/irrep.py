"""
Irreducible-representation analysis for twisted bilayer cuprates.

This module converts the momentum-space superconducting order
parameter into a real-space relative-bond representation and
projects those bonds onto symmetry basis functions.
"""
from pathlib import Path
import numpy as np
import scipy.fft
__all__ = [
    "build_site_coordinate_map",
    "build_relative_bonds",
    "project_irreps",
    "find_projection_gauge_angle",
    "gauge_fix_projections",
    "print_irrep_projections",
]
from src.lattice import (
    commensurate_geometry,
    pointindex,
)
def build_site_coordinate_map(
    m,
    n,
    layer_height=0.5,
):
    """
    Construct the site coordinates used for the irrep projection.

    The in-plane coordinates reproduce the rotated, normalized
    coordinates.

    The z coordinate is assigned from the layer:
        layer +1 -> z = +layer_height
        layer -1 -> z = -layer_height

    Parameters
    ----------
    m, n : int
        Commensurate twist integers.

    layer_height : float
        Fixed layer coordinate used for symmetry projection.
        The default 0.5 reproduces the trusted notebook.

    Returns
    -------
    site_coordinates : dict
        Dictionary mapping

            site_index -> (x, y, z)
    """

    theta, lat, _ = commensurate_geometry(
        m,
        n,
    )

    points = pointindex(
        m,
        n,
    )

    site_coordinates = {}

    for (
        x0,
        y0,
        site_index,
        layer,
    ) in points:

        x = (
            x0 * np.cos(layer * theta)
            + y0 * np.sin(layer * theta)
        ) / lat

        y = (
            y0 * np.cos(layer * theta)
            - x0 * np.sin(layer * theta)
        ) / lat

        z = (
            layer
            * layer_height
        )

        site_coordinates[
            site_index
        ] = (
            x,
            y,
            z,
        )

    return site_coordinates
def build_relative_bonds(
    gap,
    m,
    n,
    knum,
    amplitude_threshold=1.0e-10,
    layer_height=0.5,
    shift_range=5,
):
    """
    Convert Delta_ij(k) into the real-space relative-bond
    representation used for irrep projection.

    Parameters
    ----------
    gap : ndarray
        Momentum-space superconducting gap with shape

            (knum * knum, norb, norb).

    m, n : int
        Commensurate twist integers.

    knum : int
        Number of momentum points along each direction.

        The current convention assumes odd knum so that the
        real-space FFT has a unique central cell.

    amplitude_threshold : float
        Real-space gap components with magnitude below this
        threshold are discarded.

    layer_height : float
        Layer coordinate used in the symmetry projection.
        Default = 0.5.

    shift_range : int
        Maximum integer translation considered when choosing
        the equivalent relative bond closest to the origin.

    Returns
    -------
    relative_bonds : list of tuples

        Each entry has the form

        (
            site_i,
            site_j,
            fft_i,
            fft_j,
            gap_value,
            x,
            y,
            z,
        )

        where (x, y, z) is the folded relative-bond coordinate.
    """

    gap = np.asarray(gap)

    if knum % 2 == 0:

        raise ValueError(
            "The current relative-bond convention "
            "requires an odd knum."
        )

    nk = knum * knum

    if gap.shape[0] != nk:

        raise ValueError(
            "gap.shape[0] must equal knum * knum."
        )

    norb = gap.shape[1]

    if gap.shape[2] != norb:

        raise ValueError(
            "gap must have shape "
            "(nk, norb, norb)."
        )

    site_coordinates = (
        build_site_coordinate_map(
            m,
            n,
            layer_height=layer_height,
        )
    )

    kmid = (
        knum - 1
    ) / 2

    # ========================================================
    # Equivalent to list01 in the trusted notebook
    # ========================================================

    real_space_components = []

    for i in range(norb):

        for j in range(norb):

            gap_k = gap[
                :,
                i,
                j,
            ].reshape(
                knum,
                knum,
            )

            shifted_gap = scipy.fft.ifftshift(
                gap_k
            )

            gap_real_space = scipy.fft.fftn(
                shifted_gap,
                norm="forward",
            )

            gap_real_space = scipy.fft.fftshift(
                gap_real_space
            )

            for fft_i in range(knum):

                for fft_j in range(knum):

                    gap_value = (
                        gap_real_space[
                            fft_i,
                            fft_j,
                        ]
                    )

                    if (
                        np.abs(gap_value)
                        > amplitude_threshold
                    ):

                        real_space_components.append(
                            (
                                i + 1,
                                j + 1,
                                fft_i,
                                fft_j,
                                gap_value,
                            )
                        )

    # ========================================================
    # Equivalent to list02
    # ========================================================

    relative_bonds = []

    shifts = (
        list(
            range(
                0,
                shift_range + 1,
            )
        )
        + list(
            range(
                -1,
                -shift_range - 1,
                -1,
            )
        )
    )

    for (
        site_i,
        site_j,
        fft_i,
        fft_j,
        gap_value,
    ) in real_space_components:

        x_i, y_i, z_i = (
            site_coordinates[
                site_i
            ]
        )

        x_j, y_j, _ = (
            site_coordinates[
                site_j
            ]
        )

        # ----------------------------------------------------
        # Relative bond coordinates 
        # ----------------------------------------------------

        x_relative = (
            x_j
            + (
                kmid - fft_i
            )
            - x_i
        ) / 2.0

        y_relative = (
            y_j
            + (
                kmid - fft_j
            )
            - y_i
        ) / 2.0

        # ----------------------------------------------------
        # Find the equivalent translated bond closest to
        # the origin.
        # ----------------------------------------------------

        best_x = None
        best_y = None
        minimum_distance = np.inf

        for dx in shifts:

            for dy in shifts:

                candidate_x = (
                    x_relative + dx
                )

                candidate_y = (
                    y_relative + dy
                )

                distance_squared = (
                    candidate_x**2
                    + candidate_y**2
                )

                if (
                    distance_squared
                    < minimum_distance
                ):

                    minimum_distance = (
                        distance_squared
                    )

                    best_x = candidate_x
                    best_y = candidate_y

        relative_bonds.append(
            (
                site_i,
                site_j,
                fft_i,
                fft_j,
                gap_value,
                best_x,
                best_y,
                z_i,
            )
        )

    return relative_bonds
def project_irreps(relative_bonds):
    """
    Project the real-space relative-bond order parameter onto
    the symmetry basis functions of D_4 group.

    Parameters
    ----------
    relative_bonds : list of tuples
        Output of build_relative_bonds().

        Each entry has the form

        (
            site_i,
            site_j,
            fft_i,
            fft_j,
            gap_value,
            x,
            y,
            z,
        )

    Returns
    -------
    projections : dict
        Complex projections organized by irrep and basis function.

        The absolute magnitudes are not intended as normalized
        physical weights. The projections are used primarily to
        identify symmetry content.
    """

    # ========================================================
    # Initialize scalar irreps
    # ========================================================

    A1_x2_plus_y2 = 0.0j
    A1_z2 = 0.0j

    A2_z = 0.0j
    A2_z3 = 0.0j
    A2_z_x2_plus_y2 = 0.0j

    B1_x2_minus_y2 = 0.0j
    B1_xyz = 0.0j

    B2_xy = 0.0j
    B2_z_x2_minus_y2 = 0.0j

    # ========================================================
    # Initialize two-component E irreps
    # ========================================================

    E_x_y = np.zeros(
        2,
        dtype=np.complex128,
    )

    E_xz_yz = np.zeros(
        2,
        dtype=np.complex128,
    )

    E_xz2_yz2 = np.zeros(
        2,
        dtype=np.complex128,
    )

    E_xy2_yx2 = np.zeros(
        2,
        dtype=np.complex128,
    )

    E_x3_y3 = np.zeros(
        2,
        dtype=np.complex128,
    )

    # ========================================================
    # Sum over all real-space bonds
    # ========================================================

    for bond in relative_bonds:

        gap_value = bond[4]

        x = bond[5]
        y = bond[6]
        z = bond[7]

        # ----------------------------------------------------
        # A1
        # ----------------------------------------------------

        A1_x2_plus_y2 += (
            (x**2 + y**2)
            * gap_value
        )

        A1_z2 += (
            z**2
            * gap_value
        )

        # ----------------------------------------------------
        # A2
        # ----------------------------------------------------

        A2_z += (
            z
            * gap_value
        )

        A2_z3 += (
            z**3
            * gap_value
        )

        A2_z_x2_plus_y2 += (
            z
            * (x**2 + y**2)
            * gap_value
        )

        # ----------------------------------------------------
        # B1
        # ----------------------------------------------------

        B1_x2_minus_y2 += (
            (x**2 - y**2)
            * gap_value
        )

        B1_xyz += (
            x
            * y
            * z
            * gap_value
        )

        # ----------------------------------------------------
        # B2
        # ----------------------------------------------------

        B2_xy += (
            x
            * y
            * gap_value
        )

        B2_z_x2_minus_y2 += (
            z
            * (x**2 - y**2)
            * gap_value
        )

        # ----------------------------------------------------
        # E : (x, y)
        # ----------------------------------------------------

        E_x_y[0] += (
            x
            * gap_value
        )

        E_x_y[1] += (
            y
            * gap_value
        )

        # ----------------------------------------------------
        # E : (xz, yz)
        # ----------------------------------------------------

        E_xz_yz[0] += (
            x
            * z
            * gap_value
        )

        E_xz_yz[1] += (
            y
            * z
            * gap_value
        )

        # ----------------------------------------------------
        # E : (xz^2, yz^2)
        # ----------------------------------------------------

        E_xz2_yz2[0] += (
            x
            * z**2
            * gap_value
        )

        E_xz2_yz2[1] += (
            y
            * z**2
            * gap_value
        )

        # ----------------------------------------------------
        # E : (xy^2, yx^2)
        # ----------------------------------------------------

        E_xy2_yx2[0] += (
            x
            * y**2
            * gap_value
        )

        E_xy2_yx2[1] += (
            y
            * x**2
            * gap_value
        )

        # ----------------------------------------------------
        # E : (x^3, y^3)
        # ----------------------------------------------------

        E_x3_y3[0] += (
            x**3
            * gap_value
        )

        E_x3_y3[1] += (
            y**3
            * gap_value
        )

    # ========================================================
    # Organize results
    # ========================================================

    projections = {
        "A1": {
            "x2_plus_y2": A1_x2_plus_y2,
            "z2": A1_z2,
        },

        "A2": {
            "z": A2_z,
            "z3": A2_z3,
            "z_x2_plus_y2": A2_z_x2_plus_y2,
        },

        "B1": {
            "x2_minus_y2": B1_x2_minus_y2,
            "xyz": B1_xyz,
        },

        "B2": {
            "xy": B2_xy,
            "z_x2_minus_y2": B2_z_x2_minus_y2,
        },

        "E": {
            "x_y": E_x_y,
            "xz_yz": E_xz_yz,
            "xz2_yz2": E_xz2_yz2,
            "xy2_yx2": E_xy2_yx2,
            "x3_y3": E_x3_y3,
        },
    }

    return projections
def find_projection_gauge_angle(
    projections,
):
    """
    Determine the global gauge angle from the dominant
    irrep projection.

    Every scalar projection and every individual component
    of the two-component E projections is considered.
    The projection with the largest absolute magnitude
    defines the gauge angle.

    Parameters
    ----------
    projections : dict
        Output of project_irreps().

    Returns
    -------
    angle : float
        Gauge angle in radians.

    dominant_irrep : str
        Irrep containing the dominant projection.

    dominant_basis : str
        Basis-function label of the dominant projection.

    dominant_component : int or None
        For E irreps, 0 or 1 identifies which component
        defines the gauge.

        For scalar irreps, this is None.

    dominant_value : complex
        Complex projection used to define the gauge.
    """

    largest_magnitude = -1.0

    dominant_irrep = None
    dominant_basis = None
    dominant_component = None
    dominant_value = None

    for irrep_name, irrep_projections in (
        projections.items()
    ):

        for basis_name, value in (
            irrep_projections.items()
        ):

            # =================================================
            # Two-component E projections
            # =================================================

            if isinstance(
                value,
                np.ndarray,
            ):

                for component_index in range(
                    len(value)
                ):

                    component_value = (
                        value[
                            component_index
                        ]
                    )

                    magnitude = np.abs(
                        component_value
                    )

                    if (
                        magnitude
                        > largest_magnitude
                    ):

                        largest_magnitude = (
                            magnitude
                        )

                        dominant_irrep = (
                            irrep_name
                        )

                        dominant_basis = (
                            basis_name
                        )

                        dominant_component = (
                            component_index
                        )

                        dominant_value = (
                            component_value
                        )

            # =================================================
            # Scalar projections
            # =================================================

            else:

                magnitude = np.abs(
                    value
                )

                if (
                    magnitude
                    > largest_magnitude
                ):

                    largest_magnitude = (
                        magnitude
                    )

                    dominant_irrep = (
                        irrep_name
                    )

                    dominant_basis = (
                        basis_name
                    )

                    dominant_component = None

                    dominant_value = value

    if dominant_value is None:

        raise ValueError(
            "No irrep projections were found."
        )

    angle = np.angle(
        dominant_value
    )

    return (
        angle,
        dominant_irrep,
        dominant_basis,
        dominant_component,
        dominant_value,
    )
def gauge_fix_projections(
    projections,
    angle,
):
    """
    Apply one global gauge transformation to all irrep
    projections:

        projection -> projection * exp(-i * angle)

    Parameters
    ----------
    projections : dict
        Output of project_irreps().

    angle : float
        Global gauge angle.

    Returns
    -------
    projections_gauge_fixed : dict
        Gauge-transformed projections with the same structure
        as the input dictionary.
    """

    phase_factor = np.exp(
        -1j * angle
    )

    projections_gauge_fixed = {}

    for irrep_name, irrep_projections in (
        projections.items()
    ):

        projections_gauge_fixed[
            irrep_name
        ] = {}

        for basis_name, value in (
            irrep_projections.items()
        ):

            projections_gauge_fixed[
                irrep_name
            ][
                basis_name
            ] = (
                phase_factor
                * value
            )

    return projections_gauge_fixed
def print_irrep_projections(
    projections_gauge_fixed,
    threshold=1.0e-8,
    save_path=None,
):
    """
    Print gauge-fixed irrep projections and optionally
    save them to a text file.

    Projections whose magnitude is below threshold are
    reported as zero.

    Parameters
    ----------
    projections_gauge_fixed : dict
        Output of gauge_fix_projections().

    threshold : float
        Values with magnitude below this threshold are
        treated as numerically zero.

    save_path : str or Path or None
        If provided, save the printed irrep projections
        to this text file.
    """

    output_lines = []

    def output(line=""):

        print(line)

        output_lines.append(
            str(line)
        )

    output(
        "Gauge-fixed irrep projections"
    )

    output(
        "--------------------------------"
    )

    for irrep_name, irrep_values in (
        projections_gauge_fixed.items()
    ):

        output()

        output(
            irrep_name
        )

        for basis_name, value in (
            irrep_values.items()
        ):

            # Two-component E representation
            if isinstance(
                value,
                np.ndarray,
            ):

                cleaned = value.copy()

                cleaned[
                    np.abs(cleaned)
                    < threshold
                ] = 0.0

                output(
                    f"  {basis_name}: "
                    f"{cleaned}"
                )

            # Scalar irreps
            else:

                if (
                    np.abs(value)
                    < threshold
                ):

                    value_to_print = 0.0j

                else:

                    value_to_print = value

                output(
                    f"  {basis_name}: "
                    f"{value_to_print}"
                )

    # --------------------------------------------------------
    # Optional text-file output
    # --------------------------------------------------------

    if save_path is not None:

        save_path = Path(
            save_path
        )

        save_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        save_path.write_text(
            "\n".join(output_lines)
            + "\n"
        )