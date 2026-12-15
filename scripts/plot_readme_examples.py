#!/usr/bin/env python3
"""Render a MAIAC, CAMS, RF–SF and MODIS overpass comparison from daily NetCDFs."""
import argparse
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, PowerNorm
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter
from netCDF4 import Dataset, num2date

from plot_daily_production_2x2 import BORDER, COAST, latlab, lonlab, polylines


MISSING = '#d9dce2'
TERRA = '#ee8935'
AQUA = '#7445b7'
BOTH = '#bc6996'
INK = '#172840'
MUTED = '#4f6279'
FIELDS = (
    ('maiac_observed_only', 'MAIAC observations'),
    ('aod550_cams_full_domain', 'CAMS EAC4 reference'),
    ('aod550_full_domain', 'RF–SF reconstruction'),
)


def plot(source, out_dir, coastline, borders):
    with Dataset(source) as ds:
        ds.set_auto_mask(False)
        day = date.fromisoformat(ds.date)
        lat, lon = ds['lat'][:], ds['lon'][:]
        aod = [ds[name][0] for name, _ in FIELDS]
        terra_share = ds['terra_geometry_fraction'][0]
        covered = ds['geometry_native_count'][0] > 0
        times = ds['orbit_nominal_time']
        stamps = num2date(times[:], times.units, calendar=times.calendar)
        platform = ds['orbit_platform'][:]
        nominal_ranges = []
        orbit_geometry = ds['orbit_geometry_native_count']
        for code in (0, 1):
            on_grid = [i for i in np.flatnonzero(platform == code) if np.any(orbit_geometry[i])]
            if on_grid:
                actual = stamps[on_grid]
                nominal_ranges.append(f'{min(actual):%H:%M}–{max(actual):%H:%M}')
            else:
                nominal_ranges.append('no coverage')

    geometry = np.zeros(covered.shape, dtype=np.uint8)
    geometry[covered & (terra_share == 1)] = 1
    geometry[covered & (terra_share == 0)] = 2
    geometry[covered & (terra_share > 0) & (terra_share < 1)] = 3

    dx, dy = (lon[1] - lon[0]) / 2, (lat[1] - lat[0]) / 2
    left, right, bottom, top = lon[0] - dx, lon[-1] + dx, lat[0] - dy, lat[-1] + dy
    extent = (left, right, bottom, top)
    bounds = (left, bottom, right, top)
    coast_lines = polylines(coastline, bounds)
    border_lines = polylines(borders, bounds)

    aod_map = matplotlib.colormaps['jet'].with_extremes(bad=MISSING)
    aod_norm = PowerNorm(gamma=.6, vmin=0, vmax=2.5)
    geometry_map = ListedColormap([MISSING, TERRA, AQUA, BOTH])
    geometry_norm = BoundaryNorm(np.arange(5) - .5, geometry_map.N)
    titles = [title for _, title in FIELDS] + ['Terra and Aqua overpass coverage']

    fig = plt.figure(figsize=(12.8, 7.15), facecolor='white')
    layout = fig.add_gridspec(2, 2, left=.058, right=.965, top=.833, bottom=.183,
                              wspace=.115, hspace=.26)
    for i, (field, title) in enumerate(zip([*aod, geometry], titles)):
        row, col = divmod(i, 2)
        ax = fig.add_subplot(layout[row, col])
        cmap, norm = (aod_map, aod_norm) if i < 3 else (geometry_map, geometry_norm)
        im = ax.imshow(np.ma.masked_invalid(field), extent=extent, origin='lower',
                       cmap=cmap, norm=norm, interpolation='nearest', aspect='auto')
        if i == 0:
            mappable = im
        ax.add_collection(LineCollection(border_lines, colors=INK, linewidths=.28,
                                         alpha=.46, zorder=2))
        ax.add_collection(LineCollection(coast_lines, colors=INK, linewidths=.49,
                                         alpha=.86, zorder=3))
        ax.set(xlim=(left, right), ylim=(bottom, top))
        ax.set_aspect(1 / np.cos(np.deg2rad((bottom + top) / 2)))
        ax.xaxis.set_major_locator(FixedLocator([-30, -15, 0, 15, 30, 45, 60]))
        ax.yaxis.set_major_locator(FixedLocator([10, 20, 30, 40, 50]))
        ax.xaxis.set_major_formatter(FuncFormatter(lonlab))
        ax.yaxis.set_major_formatter(FuncFormatter(latlab))
        ax.tick_params(length=2.5, labelsize=8, colors=MUTED, labelleft=col == 0,
                       labelbottom=row == 1, pad=3)
        ax.grid(color=INK, alpha=.19, linewidth=.35, linestyle=':', zorder=4)
        for spine in ax.spines.values():
            spine.set_color('#bac3ce')
            spine.set_linewidth(.6)
        ax.set_title(title, loc='left', pad=9, fontsize=13, fontweight='bold', color=INK)

    cax = fig.add_axes((.066, .101, .392, .017))
    cb = fig.colorbar(mappable, cax=cax, orientation='horizontal', extend='both',
                      ticks=[0, .2, .5, 1, 1.5, 2.5])
    cb.ax.tick_params(labelsize=8.5, length=2.5, colors=MUTED)
    cb.outline.set_linewidth(.5)
    cb.set_label('AOD at 550 nm  ·  same scale in all three maps', fontsize=9, color=INK)

    fig.legend(handles=[
        Patch(facecolor=TERRA, label='Terra only'),
        Patch(facecolor=AQUA, label='Aqua only'),
        Patch(facecolor=BOTH, label='Both platforms'),
        Patch(facecolor=MISSING, label='No nominal geometry'),
    ], loc='upper left', bbox_to_anchor=(.534, .135), ncol=2, frameon=False,
        borderaxespad=0, fontsize=8.8, labelcolor=INK, columnspacing=1.3)

    fig.text(.534, .054, f'Nominal UTC  |  Terra {nominal_ranges[0]}  ·  Aqua {nominal_ranges[1]}',
             fontsize=8.5, color=MUTED)

    fraction = np.isfinite(aod[0]).mean()
    fig.text(.058, .974, day.strftime('%d %B %Y').lstrip('0'), va='top',
             fontsize=25, fontweight='bold', color=INK)
    fig.text(.058, .91, 'Daily AOD and MODIS overpasses  /  0.05° grid', va='top', fontsize=11, color=MUTED)
    fig.text(.965, .967, f'{fraction:.1%}', ha='right', va='top',
             fontsize=21, fontweight='bold', color=INK)
    fig.text(.965, .91, 'grid cells with a MAIAC retrieval', ha='right', va='top', fontsize=10, color=MUTED)
    fig.text(.058, .021, 'Grey in the MAIAC panel indicates no accepted retrieval.',
             fontsize=8.5, color=MUTED)
    fig.text(.965, .021, 'Natural Earth coastlines and borders', ha='right',
             fontsize=8.5, color=MUTED)

    path = out_dir / f'aod-{day.isoformat()}.png'
    fig.savefig(path, dpi=165, pil_kwargs={'optimize': True})
    plt.close(fig)
    print(f'{path}  MAIAC={fraction:.1%}  Terra={nominal_ranges[0]}  Aqua={nominal_ranges[1]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('netcdf', type=Path, nargs='*', help='Daily full-domain AOD NetCDFs')
    parser.add_argument('--date', type=date.fromisoformat, help='Select YYYY-MM-DD from an existing archive')
    parser.add_argument('--archive', type=Path, help='Full-domain archive root containing days/')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--coastline', type=Path, default=COAST, help='Natural Earth 1:50m coastline .shp')
    parser.add_argument('--borders', type=Path, default=BORDER, help='Natural Earth 1:50m land borders .shp')
    args = parser.parse_args()
    if args.date is not None:
        if args.archive is None or args.netcdf:
            parser.error('--date requires --archive and no positional NetCDF paths')
        args.netcdf = [args.archive / 'days' / args.date.isoformat() / 'aod550.nc']
    elif args.archive is not None or not args.netcdf:
        parser.error('provide NetCDF paths or use --date with --archive')
    for path in args.netcdf:
        if not path.is_file():
            parser.error(f'daily NetCDF file not found: {path}')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for path in args.netcdf:
        plot(path, args.out_dir, args.coastline, args.borders)


if __name__ == '__main__':
    main()
