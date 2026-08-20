import numpy as np
import matplotlib.pyplot as plt
import scipy.fft
from pathlib import Path
__all__ = [
    "plot_convergence",
    "transform_gap_to_real_space",
    "find_gap_gauge_angle",
    "apply_gap_gauge",
    "plot_gap_matrix",
    "plot_gap_component",
]
def plot_convergence(
    convergence,
    log_scale=True,
    tolerance=None,
    figsize=(7, 5),
    save_path=None
):
    """
    Plot the relative gap convergence versus iteration.

    Parameters
    ----------
    convergence : array-like
        Relative convergence values from the self-consistency loop.

    log_scale : bool, optional
        Plot the y-axis on a logarithmic scale.

    tolerance : float or None, optional
        If provided, draw a horizontal line indicating the desired
        convergence tolerance.

    figsize : tuple, optional
        Figure size.
    save_path : str or Path or None, optional
    If provided, save the figure to this path.

    Returns
    -------
    fig, ax
        Matplotlib figure and axes objects.
    """

    convergence = np.asarray(convergence)

    iterations = np.arange(len(convergence))

    fig, ax = plt.subplots(
        figsize=figsize
    )

    ax.plot(
        iterations,
        convergence,
        linewidth=1.5,
    )

    if log_scale:
        ax.set_yscale("log")

    if tolerance is not None:

        ax.axhline(
            tolerance,
            linestyle="--",
            label=f"Tolerance = {tolerance:.0e}",
        )

        ax.legend()

    ax.set_xlabel("Iteration")
    ax.set_ylabel(
        r"$\|\Delta_{n+1}-\Delta_n\|/\|\Delta_{n+1}\|$"
    )

    ax.set_title(
        "Self-consistency convergence"
    )

    fig.tight_layout()
    if save_path is not None:

        save_path = Path(
            save_path
        )

        save_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight",
        )

    return fig, ax



def transform_gap_to_real_space(
    gap,
    knum,
):
    """
    Fourier transform all gap components Delta_ij(k) to Delta_ij(R).

    Parameters
    ----------
    gap : ndarray
        Momentum-space gap with shape
        (nk, norb, norb).

    knum : int
        Number of k points along each momentum direction.

    Returns
    -------
    gap_real_space : ndarray
        Real-space gap with shape
        (knum, knum, norb, norb).
    """

    gap = np.asarray(gap)

    norb = gap.shape[1]

    gap_real_space = np.zeros(
        (
            knum,
            knum,
            norb,
            norb,
        ),
        dtype=np.complex128,
    )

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

            gap_shifted = scipy.fft.ifftshift(
                gap_k
            )

            gap_R = scipy.fft.fftn(
                gap_shifted,
                norm="forward",
            )

            gap_R = scipy.fft.fftshift(
                gap_R
            )

            gap_real_space[
                :,
                :,
                i,
                j,
            ] = gap_R

    return gap_real_space
def find_gap_gauge_angle(
    gap,
    knum,
    threshold=1.0e-6,
):
    """
    Determine the global superconducting gauge angle.

    The gap is transformed to real space. Among all i, j, and R,
    the element with the largest absolute real part is selected.
    The phase of that complex element defines the gauge angle.

    Parameters
    ----------
    gap : ndarray
        Momentum-space gap with shape
        (nk, norb, norb).

    knum : int
        Number of k points along each direction.

    threshold : float, optional
        Minimum amplitude required to define the gauge.

    Returns
    -------
    angle : float
        Global gauge angle in radians.

    dominant_component : tuple
        Matrix indices (i, j) used to define the gauge.

    dominant_position : tuple
        Grid indices of the dominant real-space component.

    dominant_value : complex
        Complex value used to define the gauge.
    """

    gap_real_space = (
        transform_gap_to_real_space(
            gap,
            knum,
        )
    )

    norb = gap.shape[1]

    largest_real_amplitude = 0.0

    dominant_component = None
    dominant_position = None
    dominant_value = None

    for i in range(norb):

        for j in range(norb):

            component = gap_real_space[
                :,
                :,
                i,
                j,
            ]

            real_absolute = np.abs(
                np.real(component)
            )

            position = np.unravel_index(
                np.argmax(real_absolute),
                real_absolute.shape,
            )

            local_maximum = real_absolute[
                position
            ]

            if (
                local_maximum
                > largest_real_amplitude
            ):

                largest_real_amplitude = (
                    local_maximum
                )

                dominant_component = (
                    i,
                    j,
                )

                dominant_position = position

                dominant_value = (
                    component[position]
                )

    if (
        dominant_value is None
        or largest_real_amplitude
        < threshold
    ):

        raise ValueError(
            "No real-space order-parameter "
            "component exceeds the gauge threshold."
        )

    angle = np.angle(
        dominant_value
    )

    return (
        angle,
        dominant_component,
        dominant_position,
        dominant_value,
    )
def apply_gap_gauge(
    gap,
    angle,
):
    """
    Apply one global superconducting gauge transformation:

        Delta -> Delta exp(-i angle)
    """

    return (
        np.asarray(gap)
        * np.exp(-1j * angle)
    )
def plot_gap_matrix(
    gap,
    component,
    space,
    knum,
    kmat=None,
    white_threshold=1.0e-6,
    figsize=(20, 20),
    save_path=None,
):
    """
    Plot all Delta_ij components in momentum or real space.

    Each figure uses its own symmetric color range

        [-max(abs(component)), +max(abs(component))].

    If the maximum amplitude is below white_threshold,
    all panels are shown as white while the title still
    reports the actual maximum value.

    Parameters
    ----------
    gap : ndarray
        Gauge-fixed momentum-space gap with shape
        (nk, norb, norb).

    component : {"real", "imag"}
        Complex component to display.

    space : {"momentum", "real"}
        Representation to plot.

    knum : int
        Number of grid points along each direction.

    kmat : ndarray or None
        Momentum grid. Required for momentum-space plots.

    white_threshold : float
        If max(abs(component)) is smaller than this,
        display a white figure.

    figsize : tuple
        Figure size.

    save_path : str or None
        Optional output filename.

    Returns
    -------
    fig, axes
        Matplotlib figure and axes.
    """

    gap = np.asarray(gap)

    # ========================================================
    # Choose representation
    # ========================================================

    if space == "momentum":

        gap_to_plot = gap

        norb = gap.shape[1]

        if kmat is None:

            raise ValueError(
                "kmat is required for "
                "momentum-space plotting."
            )

        kmat = np.asarray(kmat)

        kx_grid = kmat[
            :,
            0,
        ].reshape(
            knum,
            knum,
        )

        ky_grid = kmat[
            :,
            1,
        ].reshape(
            knum,
            knum,
        )

    elif space == "real":

        gap_to_plot = transform_gap_to_real_space(
            gap,
            knum,
        )

        norb = gap_to_plot.shape[2]

    else:

        raise ValueError(
            "space must be 'momentum' or 'real'"
        )

    # ========================================================
    # Choose real or imaginary component
    # ========================================================

    if component == "real":

        data = np.real(
            gap_to_plot
        )

        component_label = "Re"

    elif component == "imag":

        data = np.imag(
            gap_to_plot
        )

        component_label = "Im"

    else:

        raise ValueError(
            "component must be 'real' or 'imag'"
        )

    # ========================================================
    # Figure-wide scale
    # ========================================================

    max_value = np.max(
        np.abs(data)
    )

    if max_value < white_threshold:

        make_white = True
        plot_scale = white_threshold

    else:

        make_white = False
        plot_scale = max_value

    # ========================================================
    # Create figure
    # ========================================================

    fig, axes = plt.subplots(
        norb,
        norb,
        figsize=figsize,
        squeeze=False,
    )

    for i in range(norb):

        for j in range(norb):

            ax = axes[i, j]

            if space == "momentum":

                panel = data[
                    :,
                    i,
                    j,
                ].reshape(
                    knum,
                    knum,
                )

            else:

                panel = data[
                    :,
                    :,
                    i,
                    j,
                ]

            if make_white:

                panel = np.zeros_like(
                    panel
                )

            if space == "momentum":

                image = ax.pcolormesh(
                    kx_grid,
                    ky_grid,
                    panel,
                    cmap="RdBu",
                    shading="auto",
                    vmin=-plot_scale,
                    vmax=plot_scale,
                )

            else:

                image = ax.imshow(
                    panel,
                    cmap="RdBu",
                    origin="lower",
                    vmin=-plot_scale,
                    vmax=plot_scale,
                )

            ax.set_axis_off()
            ax.set_aspect("equal")

    # ========================================================
    # Title
    # ========================================================

    if space == "momentum":

        title_space = r"\mathbf{k}"

    else:

        title_space = r"\mathbf{R}"

    fig.suptitle(
        rf"{component_label} "
        rf"$\tilde{{\Delta}}_{{ij}}({title_space})$"
        "\n"
        rf"$\max |{component_label}\,"
        rf"\tilde{{\Delta}}| = "
        rf"{max_value:.6e}$",
        fontsize=18,
    )

    # ========================================================
    # Shared colorbar
    # ========================================================

    fig.subplots_adjust(
        right=0.85,
        top=0.90,
    )

    colorbar_axis = fig.add_axes(
        [
            0.87,
            0.15,
            0.03,
            0.70,
        ]
    )

    fig.colorbar(
        image,
        cax=colorbar_axis,
    )

    if save_path is not None:

        save_path = Path(
            save_path
        )

        save_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight",
        )

    return fig, axes
def plot_gap_component(
    gap,
    i,
    j,
    component,
    space,
    knum,
    kmat=None,
    white_threshold=1.0e-6,
    figsize=(7, 6),
    save_path=None,
):
    """
    Plot one matrix element Delta_ij in momentum or real space.

    Parameters
    ----------
    gap : ndarray
        Gauge-fixed momentum-space gap with shape
        (nk, norb, norb).

    i, j : int
        Matrix indices of the desired order-parameter component.

    component : {"real", "imag"}
        Complex component to display.

    space : {"momentum", "real"}
        Representation to display.

    knum : int
        Number of grid points along each direction.

    kmat : ndarray or None
        Momentum grid. Required for momentum-space plots.

    white_threshold : float
        If max(abs(component)) is below this value,
        the plot is displayed as white.

    figsize : tuple
        Figure size.

    save_path : str or None
        Optional output filename.

    Returns
    -------
    fig, ax
        Matplotlib figure and axis.
    """

    gap = np.asarray(gap)

    norb = gap.shape[1]

    # ========================================================
    # Check requested matrix element
    # ========================================================

    if not (
        0 <= i < norb
        and 0 <= j < norb
    ):
        raise IndexError(
            f"Requested component ({i}, {j}) "
            f"is outside a {norb} x {norb} gap matrix."
        )

    # ========================================================
    # Choose representation
    # ========================================================

    if space == "momentum":

        gap_to_plot = gap

        if kmat is None:
            raise ValueError(
                "kmat is required for "
                "momentum-space plotting."
            )

        kmat = np.asarray(kmat)

        kx_grid = kmat[:, 0].reshape(
            knum,
            knum,
        )

        ky_grid = kmat[:, 1].reshape(
            knum,
            knum,
        )

        gap_component = gap_to_plot[
            :,
            i,
            j,
        ].reshape(
            knum,
            knum,
        )

    elif space == "real":

        gap_to_plot = transform_gap_to_real_space(
            gap,
            knum,
        )

        gap_component = gap_to_plot[
            :,
            :,
            i,
            j,
        ]

    else:
        raise ValueError(
            "space must be 'momentum' or 'real'"
        )

    # ========================================================
    # Select real or imaginary part
    # ========================================================

    if component == "real":

        data = np.real(
            gap_component
        )

        component_label = "Re"

    elif component == "imag":

        data = np.imag(
            gap_component
        )

        component_label = "Im"

    else:
        raise ValueError(
            "component must be 'real' or 'imag'"
        )

    # ========================================================
    # Symmetric color scale
    # ========================================================

    max_value = np.max(
        np.abs(data)
    )

    if max_value < white_threshold:

        data_to_plot = np.zeros_like(
            data
        )

        plot_scale = white_threshold

    else:

        data_to_plot = data

        plot_scale = max_value

    # ========================================================
    # Plot
    # ========================================================

    fig, ax = plt.subplots(
        figsize=figsize
    )

    if space == "momentum":

        image = ax.pcolormesh(
            kx_grid,
            ky_grid,
            data_to_plot,
            cmap="RdBu",
            shading="auto",
            vmin=-plot_scale,
            vmax=plot_scale,
        )

        title_space = r"\mathbf{k}"

    else:

        image = ax.imshow(
            data_to_plot,
            cmap="RdBu",
            origin="lower",
            vmin=-plot_scale,
            vmax=plot_scale,
        )

        title_space = r"\mathbf{R}"

    ax.set_aspect("equal")

    ax.set_title(
        rf"{component_label} "
        rf"$\tilde{{\Delta}}_{{{i}{j}}}({title_space})$"
        "\n"
        rf"$\max |{component_label}\,"
        rf"\tilde{{\Delta}}_{{{i}{j}}}|"
        rf" = {max_value:.6e}$"
    )

    fig.colorbar(
        image,
        ax=ax,
    )

    if save_path is not None:

        save_path = Path(
            save_path
        )

        save_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight",
        )

    return fig, ax