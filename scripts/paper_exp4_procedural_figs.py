#!/usr/bin/env python3
"""Overlay Experiment 4 DIC on the existing Experiment 3 paper figures.

Procedural RMSE uses the saved Exp3 analytic reference for each speckle
family. The reference speckle locations differ, and the disk reference has
no optical PSF. These curves measure differences between DIC fields and
include pattern and PSF effects as well as pixel integration error.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import paper_exp3_figs as exp3
from exp4_procedural_dic import BITS, OUT, RESULTS, SMOKE
from exp4_procedural_render import LEVELS
from modules.exp3_dic_data import load_result

SERIES = (
    ("gaussian", "gausscont", "Procedural Gaussian (Exp3 ref.)", "0.35", "-", "o"),
    ("disk_psf", "diskaddsat", "Procedural disk + PSF (Exp3 ref.)", "0.55", "--", "s"),
)


def measures(path: Path, reference, frame: int) -> tuple[float, float]:
    data = load_result(path)
    ux, uy = data["u_px"][0], -data["v_px"][0]
    old = exp3.load_dic(reference, frame)
    if old is None:
        raise FileNotFoundError(f"Missing Exp3 analytic DIC for frame {frame:02d} in {reference.directory}")
    x, y, ref_ux, ref_uy = old
    if not (np.array_equal(data["ss_x"], x) and np.array_equal(data["ss_y"], y)):
        raise ValueError(f"Exp4 and Exp3 DIC subset grids differ for {path}")
    crop = exp3.EDGE_EXCLUSION_DIC
    interior = (
        (x >= x.min() + crop) & (x <= x.max() - crop)
        & (y >= y.min() + crop) & (y <= y.max() - crop)
    )
    bias = float(np.nanmean(ux) - frame / 10)
    squared = (ux[interior] - ref_ux[interior]) ** 2 + (uy[interior] - ref_uy[interior]) ** 2
    rmse = float(np.sqrt(np.nanmean(squared)))
    if not np.isfinite([bias, rmse]).all():
        raise ValueError(f"DIC metrics are not finite for {path}")
    return bias, rmse


def collect(dic_records, source: Path, *, smoke: bool):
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
                measurements[pattern, level, frame] = measures(path, reference, frame)
    return measurements


def overlay(fig, number: int, measurements, *, smoke: bool) -> None:
    handles = []
    for pattern, _, label, color, linestyle, marker in SERIES:
        style = dict(
            label=label, color=color, linestyle=linestyle, marker=marker,
            linewidth=exp3.EXP3_LINE_WIDTH_PT, markersize=exp3.EXP3_MARKER_SIZE_PT,
        )
        if number == 1:
            frames = (3,) if smoke else tuple(range(11))
            metrics = [(0.0, 0.0) if frame == 0 else measurements[pattern, 8, frame] for frame in frames]
            bias, rmse = zip(*metrics, strict=True)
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
            line, = axis.plot(levels, [measurements[pattern, level, 3][1] for level in levels], **style)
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


def generate(source: Path, output: Path, *, smoke: bool) -> list[Path]:
    dic_records, grid_records = exp3.discover_dic(), exp3.discover_grid()
    metrics = collect(dic_records, source, smoke=smoke)
    original_save = exp3.save_figure
    written = []
    for number, make_figure, records in (
        (1, exp3.generate_figure1, (dic_records,)),
        (2, exp3.generate_figure2, (dic_records, grid_records)),
    ):
        def save_overlay(fig, path, formats, dpi):
            overlay(fig, number, metrics, smoke=smoke)
            return original_save(fig, output / path.name.replace("exp3_riley_gauss", "exp4_procedural", 1), formats, dpi)

        # Reuse the original curves, axis layout and labels before export.
        with patch.object(exp3, "save_figure", save_overlay):
            written.extend(make_figure(*records))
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
