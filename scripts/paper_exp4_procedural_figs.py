#!/usr/bin/env python3
"""Overlay Experiment 4 DIC on the existing Experiment 3 paper figures.

Procedural RMSE uses the saved Exp3 analytic reference for each speckle
family. The reference speckle locations differ, and the disk reference has
no optical PSF. These curves measure differences between DIC fields and
include pattern and PSF effects as well as pixel integration error.
The ground-truth variants compare DIC and Grid Method fields to the prescribed motion.
"""
from __future__ import annotations

import argparse
from functools import cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

import paper_exp3_figs as exp3
from exp4_procedural_dic import BITS, OUT, RESULTS, SMOKE
from exp4_procedural_render import CASE_DIR, LEVELS
from modules.exp3_dic_data import load_result
from modules.paperfigs import save_figure
from paperparams import LAYOUT_LINE_1X3

SERIES = (
    ("gaussian", "gausscont", "Procedural Gaussian", "0.35", "-", "o"),
    ("disk", "diskaddsat", "Procedural disk", "0.45", "-.", "^"),
    ("disk_psf", "diskaddsat", "Procedural disk + PSF", "0.55", "--", "s"),
)


def dic_interior(x, y) -> np.ndarray:
    crop = exp3.EDGE_EXCLUSION_DIC
    return (
        (x >= x.min() + crop) & (x <= x.max() - crop)
        & (y >= y.min() + crop) & (y <= y.max() - crop)
    )


def interior_rmse(x, y, du, dv) -> float:
    interior = dic_interior(x, y)
    return float(np.sqrt(np.nanmean(du[interior] ** 2 + dv[interior] ** 2)))


def measures(path: Path, reference, frame: int, truth: np.ndarray) -> tuple[float, float, float]:
    data = load_result(path)
    ux, uy = data["u_px"][0], -data["v_px"][0]
    old = exp3.load_dic(reference, frame)
    if old is None:
        raise FileNotFoundError(f"Missing Exp3 analytic DIC for frame {frame:02d} in {reference.directory}")
    x, y, ref_ux, ref_uy = old
    if not (np.array_equal(data["ss_x"], x) and np.array_equal(data["ss_y"], y)):
        raise ValueError(f"Exp4 and Exp3 DIC subset grids differ for {path}")
    bias = float(np.nanmean(ux[dic_interior(x, y)]) - truth[0, frame])
    rmse = interior_rmse(x, y, ux - ref_ux, uy - ref_uy)
    truth_rmse = interior_rmse(x, y, ux - truth[0, frame], uy - truth[1, frame])
    if not np.isfinite([bias, rmse, truth_rmse]).all():
        raise ValueError(f"DIC metrics are not finite for {path}")
    return bias, rmse, truth_rmse


def collect(dic_records, source: Path, truth: np.ndarray, *, smoke: bool):
    measurements = {}
    for pattern, family, *_ in SERIES:
        subset = [
            row for row in dic_records
            if row.case == exp3.EXP3_RIGID_CASE and row.bit_depth == BITS and row.pattern == family
        ]
        reference = exp3.find_rec(subset, "analytic", analytic=True)
        if reference is None:
            raise ValueError(f"No {BITS}-bit Exp3 analytic DIC reference for {family}")
        for level in ((8,) if smoke else LEVELS):
            frames = range(1, 11) if level == 8 and not smoke else (3,)
            for frame in frames:
                path = source / f"{pattern}_ss{level}" / f"dic_b{BITS}_frame{frame:02d}.npz"
                if not path.is_file():
                    raise FileNotFoundError(f"Run exp4_procedural_dic.py to produce {path}")
                measurements[pattern, level, frame] = measures(path, reference, frame, truth)
    return measurements


def overlay(fig, number: int, measurements, *, smoke: bool, ground_truth: bool = False) -> None:
    handles = []
    for pattern, _, label, color, linestyle, marker in SERIES:
        details = [r"$r_{px}$=8"] if number == 1 else []
        if not ground_truth:
            details.append("Exp3 ref.")
        if details:
            label = f"{label} ({', '.join(details)})"
        style = dict(
            label=label, color=color, linestyle=linestyle, marker=marker,
            linewidth=exp3.EXP3_LINE_WIDTH_PT, markersize=exp3.EXP3_MARKER_SIZE_PT,
        )
        if number == 1:
            frames = (3,) if smoke else tuple(range(11))
            metrics = [(0.0, 0.0, 0.0) if frame == 0 else measurements[pattern, 8, frame] for frame in frames]
            bias, analytic_rmse, truth_rmse = zip(*metrics, strict=True)
            rmse = truth_rmse if ground_truth else analytic_rmse
            shifts = [frame / 10 for frame in frames]
            for axis, values in zip(fig.axes[:4], (bias, rmse, bias, rmse), strict=True):
                line, = axis.plot(shifts, values, **style)
            handles.append(line)
            bias_axis, rmse_axis = fig.axes[:2]
            lim = max(abs(bias_axis.get_ylim()[0]), abs(bias_axis.get_ylim()[1]), max(map(abs, bias)) * 1.15)
            bias_axis.set_ylim(-lim, lim)
            rmse_axis.set_ylim(top=max(rmse_axis.get_ylim()[1], max(rmse) * 1.08))
        else:
            levels = (8,) if smoke else LEVELS
            axis = fig.axes[0]
            rmse_index = 2 if ground_truth else 1
            line, = axis.plot(
                levels, [measurements[pattern, level, 3][rmse_index] for level in levels], **style
            )
            handles.append(line)
            axis.autoscale(enable=True, axis="y")
            axis.set_ylim(bottom=0)
    legend, = fig.legends
    original_handles = legend.get_lines()
    legend.remove()
    exp3.add_figure_legend(
        fig, [*original_handles, *handles],
        font_size=exp3.LEGEND_FONT_SIZE_PT, columns=2 if number == 1 else 3,
    )


def subsampling_zooms(panel, legend, stem: Path, formats, dpi, *, ground_truth: bool) -> list[Path]:
    """Use the same curve data as Figure 2(a) with three sets of limits."""
    fig, axes = exp3.make_figure(
        LAYOUT_LINE_1X3, rows=1, columns=3, tick_font_size=exp3.TICK_FONT_SIZE_PT,
    )
    gaussian, _, disk_psf = panel.lines[-3:]
    windows = (
        ("(a) Coarse subsampling", tuple(level for level in LEVELS if level <= 8), None),
        ("(b) Gaussian detail", tuple(level for level in LEVELS if level >= 8), gaussian),
        ("(c) Disk + PSF detail", tuple(level for level in LEVELS if level >= 16), disk_psf),
    )
    for axis, (title, levels, focus) in zip(axes.flat, windows, strict=True):
        for line in panel.lines:
            x, y = line.get_data()
            visible = np.isin(x, levels)
            axis.plot(
                np.asarray(x)[visible], np.asarray(y)[visible],
                color=line.get_color(), marker=line.get_marker(),
                linestyle=line.get_linestyle(), linewidth=line.get_linewidth(),
                markersize=line.get_markersize(),
            )
        axis.set_title(title, fontsize=exp3.FONT_SIZE_PT)
        exp3.set_sample_axis(axis, levels, panel.get_xlabel(), exp3.FONT_SIZE_PT)
        axis.grid(True, which="both", linestyle=":", alpha=0.6)
        if focus is None:
            axis.set_ylim(bottom=0)
        else:
            x, y = focus.get_data()
            values = np.asarray(y)[np.isin(x, levels)]
            if values.size:
                span = max(float(np.ptp(values)), 1e-7)
                axis.set_ylim(values.min() - 0.14 * span, values.max() + 0.14 * span)
                axis.ticklabel_format(axis="y", style="plain", useOffset=False)
    ylabel = "RMSE vs ground truth [px]" if ground_truth else "RMSE at 0.3 px [px]"
    axes[0, 0].set_ylabel(ylabel, fontsize=exp3.FONT_SIZE_PT)
    exp3.add_figure_legend(fig, legend.get_lines(), font_size=exp3.LEGEND_FONT_SIZE_PT, columns=3)
    return save_figure(fig, stem, formats, dpi)


def generate(source: Path, output: Path, *, smoke: bool) -> list[Path]:
    dic_records, grid_records = exp3.discover_dic(), exp3.discover_grid()
    # The rigid camera has one world length unit per sensor pixel. Exp3's
    # load_dic already converts the image-down DIC v component to world-up.
    truth = np.array([
        np.loadtxt(CASE_DIR / f"field_disp_{axis}.csv", delimiter=",", ndmin=2).mean(axis=0)
        for axis in "xy"
    ])
    truth -= truth[:, :1].copy()
    metrics = collect(dic_records, source, truth, smoke=smoke)
    load_dic = exp3.load_dic

    def load_interior_dic(record, frame):
        fields = load_dic(record, frame)
        if fields is None:
            return None
        x, y, ux, uy = fields
        interior = dic_interior(x, y)
        return x, y, np.where(interior, ux, np.nan), np.where(interior, uy, np.nan)

    def generate_pair(prefix: str, *, ground_truth: bool) -> list[Path]:
        written = []
        for number, make_figure, records in (
            (1, exp3.generate_figure1, (dic_records,)),
            (2, exp3.generate_figure2, (dic_records, grid_records)),
        ):
            def save_overlay(fig, path, formats, dpi):
                overlay(fig, number, metrics, smoke=smoke, ground_truth=ground_truth)
                if number == 1:
                    for index in (0, 2):
                        fig.axes[index].set_ylabel("Interior mean bias [px]", fontsize=exp3.FONT_SIZE_PT)
                if ground_truth:
                    if number == 1:
                        fig.axes[1].set_title("(b) DIC RMSE vs ground truth (all)", fontsize=exp3.FONT_SIZE_PT)
                        fig.axes[3].set_title("(d) DIC RMSE vs ground truth (zoom)", fontsize=exp3.FONT_SIZE_PT)
                    else:
                        for axis in (fig.axes[0], fig.axes[3]):
                            axis.set_ylabel("RMSE vs ground truth [px]", fontsize=exp3.FONT_SIZE_PT)
                stem = output / path.name.replace("exp3_riley_gauss", prefix, 1)
                zooms = []
                if number == 2 and not smoke:
                    zoom_stem = output / f"{prefix}_fig2a_subsampling_zooms_b12"
                    zooms = subsampling_zooms(
                        fig.axes[0], fig.legends[0], zoom_stem, formats, dpi, ground_truth=ground_truth
                    )
                return [*save_figure(fig, stem, formats, dpi), *zooms]

            # Reuse the original curves, axis layout and labels before export.
            # Figure 1 computes mean bias from the loaded arrays. Apply the
            # same interior to its Exp3 curves as to the procedural overlays.
            with (
                patch.object(exp3, "save_figure", save_overlay),
                patch.object(exp3, "load_dic", load_interior_dic if number == 1 else load_dic),
            ):
                written.extend(make_figure(*records))
        return written

    @cache
    def rmse_vs_truth(record, _reference, is_dic=True):
        values = []
        for frame in range(truth.shape[1]):
            fields = exp3.load_dic(record, frame) if is_dic else exp3.load_grid(record, frame)
            if fields is None:
                values.append(0.0 if frame == 0 else np.nan)
                continue
            if is_dic:
                x, y, ux, uy = fields
                rmse = interior_rmse(x, y, ux - truth[0, frame], uy - truth[1, frame])
            else:
                ux, uy = fields  # Grid Method stores the y component world-up.
                edge = exp3.EDGE_EXCLUSION_GRID
                roi = np.s_[edge:-edge, edge:-edge]
                du = ux[roi] - truth[0, frame]
                dv = uy[roi] - truth[1, frame]
                rmse = float(np.sqrt(np.nanmean(du**2 + dv**2)))
            values.append(rmse)
        return values

    written = generate_pair("exp4_procedural", ground_truth=False)
    with (
        patch.object(exp3, "get_rmse_vs_ref", rmse_vs_truth),
        patch.object(exp3, "LABEL_ANALYTIC_REFERENCE", "Analytic render + DIC"),
    ):
        written.extend(generate_pair("exp4_groundtruthref", ground_truth=True))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Plot the two 8×8 smoke results")
    args = parser.parse_args()
    written = generate(
        SMOKE / "dic" if args.smoke else RESULTS,
        SMOKE / "figures" if args.smoke else OUT / "paper", smoke=args.smoke,
    )
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
