"""Inspect trivariate coefficient masks."""

import argparse
from fractions import Fraction
from itertools import product
import numpy as np

# Direct execution needs the project root for package imports.
if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from splines.spline_function import _quadratic_axis
    from splines.vertex_grid import positive_integer
else:
    from .spline_function import _quadratic_axis
    from .vertex_grid import positive_integer


# Viewer entry point
def main():
    args = _parse_arguments()
    import matplotlib

    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 9))
    fig.canvas.manager.set_window_title("Coefficient Mask Viewer")
    # Draw labels and the marker above the grid.
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    draw_mask(ax, args.k, args.index, fractional=not args.decimal, subgrid=args.subgrid)
    if args.save:
        fig.savefig(args.save, dpi=160)
        plt.close(fig)
        return
    _run_interactive(fig, ax, args)


# Production mask weights
def mask_weights(k, index):
    """Return the (k + 1,)*3 vertex weights for doubled index 2*tau."""
    k, index = _validate_mask(k, index)
    return _mask_weights(k, index)


def _mask_weights(k, index):
    # Each identity column is a unit input. Tensor products of the three
    # selected rows give the full mask without constructing 3D splines.
    rows = _quadratic_axis(np.eye(k + 1))
    return np.einsum("i,j,k->ijk", *(rows[i] for i in index))


def _validate_mask(k, index):
    """Normalize grid size and doubled coefficient indices for rendering."""
    k = positive_integer(k, "k")
    index = tuple(index)
    if len(index) != 3 or any(
        isinstance(i, (bool, np.bool_))
        or not isinstance(i, (int, np.integer))
        or not 0 <= i <= 2 * k
        for i in index
    ):
        raise ValueError("index must contain three integers from 0 to 2*k")
    return k, tuple(map(int, index))


# Grid and weight rendering
def draw_mask(ax, k, index, fractional=True, *, subgrid=True):
    """Draw the grid, coefficient location, and weights."""
    k, index = _validate_mask(k, index)
    ax.clear()
    _draw_grid(ax, k)
    nodes = np.indices((k + 1,) * 3).reshape(3, -1).T
    ax.scatter(*(nodes / k).T, color="0.65", s=28, depthshade=False, zorder=2)
    ax.set(xlim=(0, 1), ylim=(0, 1), zlim=(0, 1))
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    shade_grid(ax)
    _draw_selection(ax, k, index, fractional, subgrid)


def _draw_selection(ax, k, index, fractional, subgrid):
    """Replace the changing artists while retaining the lattice and camera."""
    for artist in ax._mask_selection:
        artist.remove()
    ax._mask_selection = []
    if subgrid and any(i % 2 for i in index):
        _draw_subgrid(ax, k, index)
    _draw_weights(ax, k, _mask_weights(k, index), fractional)
    marker = ax.scatter(
        *(np.array(index) / (2 * k)), color="#cf5049", s=42, depthshade=False, zorder=4
    )
    ax._mask_selection.append(marker)
    tau = tuple(i / 2 for i in index)
    ax.set_title(f"tau = {tau}", fontsize=11)


def _draw_weights(ax, k, weights, fractional):
    """Label the vertices contributing to the selected coefficient."""
    active = np.argwhere(weights != 0)
    points = ax.scatter(*(active / k).T, color="#287c8e", s=28, depthshade=False, zorder=3)
    ax._mask_selection.append(points)
    for node in active:
        weight = weights[tuple(node)]
        # Dyadic weights have exact fractional representations.
        label = str(Fraction(float(weight))) if fractional else f"{weight:g}"
        text = ax.text(*(node / k), f" {label}", fontsize=10, zorder=5)
        ax._mask_selection.append(text)


def _draw_grid(ax, k):
    """Draw lattice segments for depth shading."""
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    # Each segment starts at a knot and extends one interval along its axis.
    segments = []
    for axis in range(3):
        shape = [k + 1] * 3
        shape[axis] = k
        starts = np.indices(shape).reshape(3, -1).T
        ends = starts.copy()
        ends[:, axis] += 1
        segments.append(np.stack((starts, ends), axis=1))
    segments = np.concatenate(segments) / k
    grid = Line3DCollection(segments, linewidths=0.8, zorder=1, capstyle="projecting")
    ax.add_collection3d(grid, autolim=False)
    ax._mask_grid = grid
    ax._mask_centers = segments.mean(axis=1)
    ax._mask_selection = []


def _touching_intervals(k, doubled_index):
    """A midpoint belongs to one interval. A knot can belong to two."""
    knot, midpoint = divmod(doubled_index, 2)
    if midpoint:
        return (knot,)
    return tuple(i for i in (knot - 1, knot) if 0 <= i < k)


def _section_edges(cell, normal):
    """Yield the four edges of a cell's midplane in doubled grid units."""
    origin = 2 * np.asarray(cell)
    origin[normal] += 1
    first, second = [axis for axis in range(3) if axis != normal]
    for along, fixed in ((first, second), (second, first)):
        for offset in (0, 2):
            start = origin.copy()
            start[fixed] += offset
            end = start.copy()
            end[along] += 2
            yield tuple(start), tuple(end)


def _draw_subgrid(ax, k, index):
    """Outline the selected midplanes in each touching cell."""
    intervals = [_touching_intervals(k, i) for i in index]
    midplanes = [axis for axis, i in enumerate(index) if i % 2]
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    edges = set()
    for cell in product(*intervals):
        for normal in midplanes:
            edges.update(_section_edges(cell, normal))
    subgrid = Line3DCollection(
        np.asarray(sorted(edges)) / (2 * k), colors="0.80", linewidths=0.6,
        linestyles=(0, (3, 4)), zorder=0,
    )
    ax.add_collection3d(subgrid, autolim=False)
    ax._mask_selection.append(subgrid)


def shade_grid(ax):
    """Shade grid segments by camera depth."""
    from mpl_toolkits.mplot3d import proj3d

    if not hasattr(ax, "_mask_grid"):
        return
    centers = ax._mask_centers
    depth = proj3d.proj_transform(*centers.T, ax.get_proj())[2]
    # More negative projected depth means nearer the camera.
    span = np.ptp(depth)
    distance = (depth - depth.min()) / span if span else np.zeros_like(depth)
    gray = 0.08 + 0.72 * distance
    ax._mask_grid.set_color(np.column_stack((gray, gray, gray)))


# Interactive controls and presets
def _preset_name(presets, index):
    for name, candidate in presets.items():
        if candidate == index:
            return name
    return "Custom"


def _create_controls(fig, args, presets):
    """Lay out the viewer widgets before connecting their callbacks."""
    from matplotlib.widgets import Button, RadioButtons, Slider

    fig.subplots_adjust(left=0.26, right=0.98, bottom=0.27, top=0.95)
    names = list(presets)
    initial = _preset_name(presets, tuple(args.index))
    preset_ax = fig.add_axes((0.02, 0.43, 0.25, 0.31))
    preset_ax.set_frame_on(False)
    preset_ax.set_title("Position", loc="left", fontsize=10)
    positions = RadioButtons(preset_ax, names, active=names.index(initial))
    for label in positions.labels:
        label.set_fontsize(9)
    reset = Button(fig.add_axes((0.04, 0.34, 0.19, 0.055)), "Reset view")
    subgrid = Button(fig.add_axes((0.04, 0.26, 0.19, 0.055)),
                     f"Subgrid: {'On' if args.subgrid else 'Off'}")

    format_ax = fig.add_axes((0.3, 0.18, 0.3, 0.07))
    format_ax.set_frame_on(False)
    selector = RadioButtons(
        format_ax, ("Fraction", "Decimal"), active=int(args.decimal)
    )
    sliders = []
    for axis, name in enumerate(("2*tau_x", "2*tau_y", "2*tau_z")):
        slider_ax = fig.add_axes((0.3, 0.14 - axis * 0.045, 0.55, 0.025))
        sliders.append(
            Slider(slider_ax, name, 0, 2 * args.k, valinit=args.index[axis], valstep=1)
        )

    return positions, reset, subgrid, selector, sliders


def _camera(ax):
    angles = ax.elev, ax.azim, ax.roll
    limits = dict(xlim=ax.get_xlim3d(), ylim=ax.get_ylim3d(), zlim=ax.get_zlim3d())
    return angles, limits


def _restore_camera(ax, camera):
    angles, limits = camera
    ax.view_init(*angles)
    ax.set(**limits)


def _run_interactive(fig, ax, args):
    """Synchronize presets and sliders, then open the viewer."""
    import matplotlib.pyplot as plt

    presets = position_presets(args.k)
    positions, reset, subgrid, selector, sliders = _create_controls(fig, args, presets)
    # Draw once after the controls and the selection are synchronized.
    for widget in (positions, selector, *sliders):
        widget.drawon = False
    default_camera = _camera(ax)
    subgrid_on = args.subgrid

    def redraw(_=None):
        shade_grid(ax)
        fig.canvas.draw_idle()

    def update(_=None):
        index = tuple(int(slider.val) for slider in sliders)
        name = _preset_name(presets, index)
        if positions.value_selected != name:
            # Synchronize the radio buttons without triggering select_position.
            positions.eventson = False
            positions.set_active(list(presets).index(name))
            positions.eventson = True

        _draw_selection(
            ax, args.k, index,
            fractional=selector.value_selected == "Fraction",
            subgrid=subgrid_on,
        )
        fig.canvas.draw_idle()

    def select_position(name):
        index = presets[name]
        # Custom retains the current sliders.
        if index is None:
            fig.canvas.draw_idle()
            return
        for slider, value in zip(sliders, index):
            # Defer callbacks until all sliders are set.
            slider.eventson = False
            slider.set_val(value)
            slider.eventson = True
        update()

    def reset_view(_):
        _restore_camera(ax, default_camera)
        redraw()

    def toggle_subgrid(_):
        nonlocal subgrid_on
        subgrid_on = not subgrid_on
        subgrid.label.set_text(f"Subgrid: {'On' if subgrid_on else 'Off'}")
        update()

    positions.on_clicked(select_position)
    reset.on_clicked(reset_view)
    for slider in sliders:
        slider.on_changed(update)
    selector.on_clicked(update)
    subgrid.on_clicked(toggle_subgrid)

    # Axes3D already schedules a draw on motion. Update shading before it runs.
    def rotate(event):
        if event.inaxes is ax and event.button is not None:
            shade_grid(ax)

    fig.canvas.mpl_connect("motion_notify_event", rotate)
    plt.show()


def position_presets(k):
    """Return presets in doubled coefficient indices."""
    k = positive_integer(k, "k")
    # Even indices select knots; odd indices select interval midpoints.
    presets = {"Custom": None}
    # Interior presets require at least two cells.
    if k >= 2:
        presets["Interior vertex"] = (2, 2, 2)
        presets["Outer-edge vertex"] = (2, 2 * k, 0)
    else:
        presets["Corner"] = (2, 2, 2)
    presets["Edge midpoint"] = (1, 2, 0)
    presets["Boundary face center"] = (1, 1, 0)
    if k >= 2:
        presets["Interior face center"] = (1, 1, 2)
    presets["Cell center"] = (1, 1, 1)
    return presets


# Command-line options
def _parse_arguments():
    """Read viewer options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--k", type=int, default=2, help="grid intervals per axis (default 2)"
    )
    parser.add_argument(
        "--index",
        type=int,
        nargs=3,
        default=[2, 2, 2],
        help="doubled coefficient indices, 0 through 2*k",
    )
    parser.add_argument(
        "--save", help="save a static image instead of opening the viewer"
    )
    parser.add_argument(
        "--decimal",
        action="store_true",
        help="display decimal weights instead of fractions",
    )
    parser.add_argument(
        "--subgrid", action=argparse.BooleanOptionalAction, default=True,
        help="show a light dashed half-step grid (default: on)",
    )
    args = parser.parse_args()
    try:
        args.k, args.index = _validate_mask(args.k, args.index)
    except ValueError as error:
        parser.error(str(error))
    return args


if __name__ == "__main__":
    main()
