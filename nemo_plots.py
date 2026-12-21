#!/usr/bin/env python
# coding: utf-8
"""
Quick-look plots of the processed (recovered) NEMO instrument netCDF files.

    adcp      3 panels: eastward, northward and upward velocity (depth vs time)
    sbe37     CTD-O variables on the left; carbonate proxies (TA/DIC,
              aragonite/calcite saturation, pCO2, pH) on the right when the
              file has them
    hydrocat  CTD variables (plus any pH, chlorophyll or turbidity data)
    seaphox   CTD variables and pH
    sbe56     one panel per thermistor, shallowest at the top

One figure is made per instrument serial number. Files are read from the
recovered output folders that the processing scripts write to
(<data_savedir>/<buoy>/<deployment>/{adcp,ctd}/). Long time series are
bin-averaged for display (a line for the bin mean and a light band for the
bin min-max), so a months-long SBE56 record at 2-second sampling still plots
quickly.

Usage:
    python nemo_plots.py                                     # prompts for everything
    python nemo_plots.py --buoy chaba --deployment chaba24a \
        --instrument sbe37 --start 2024-06-01 --end 2024-07-01 [--save out.png] [--no-show]
"""

import argparse
import glob
import json
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr


INSTRUMENTS = ['adcp', 'sbe37', 'hydrocat', 'seaphox', 'sbe56']

# Output folder and file-name pattern for each instrument; {model} matches
# the lower-cased model name the CTD writers put in the file name
FILE_PATTERNS = {
    'adcp': ('adcp', '{buoy}_{deployment}_adcp_sn*.nc'),
    'sbe37': ('ctd', '{buoy}_{deployment}_ctd_*sbe37*.nc'),
    'hydrocat': ('ctd', '{buoy}_{deployment}_ctd_*hydrocat*.nc'),
    'seaphox': ('ctd', '{buoy}_{deployment}_ctd_*seaphox*.nc'),
    'sbe56': ('ctd', '{buoy}_{deployment}_thermistor_*sbe56*.nc'),
}

INSTRUMENT_LABELS = {'sbe37': 'SBE37', 'hydrocat': 'HydroCAT', 'seaphox': 'SeapHOx'}

# Most time bins drawn per line; longer series are bin-averaged
MAX_LINE_POINTS = 4000
# Most time columns drawn in an ADCP panel; longer records are bin-averaged
MAX_ADCP_COLUMNS = 3000

# Categorical colors, used in this fixed order (validated reference palette)
SERIES_COLORS = ['#257de0', '#f47230']
TEXT_SECONDARY = '#666666'
GRID_COLOR = '#e6e6e6'

# CTD panels: (variable(s), axis label). A panel is drawn only when at least
# one of its variables has data. Two variables share a panel only when they
# share units.
CTD_MEASURED_PANELS = [
    (['sea_water_temperature'], 'Temperature (°C)'),
    (['sea_water_practical_salinity'], 'Salinity (PSU)'),
    (['sea_water_sigma_theta'], 'Sigma-theta (kg m$^{-3}$)'),
    (['mass_concentration_of_oxygen_in_sea_water'], 'Dissolved O$_2$ (mg L$^{-1}$)'),
    (['sea_water_ph_reported_on_total_scale'], 'pH (total scale)'),
    (['mass_concentration_of_chlorophyll_a_in_sea_water'], 'Chlorophyll-a (mg m$^{-3}$)'),
    (['sea_water_turbidity'], 'Turbidity (NTU)'),
]
CTD_PROXY_PANELS = [
    (['total_alkalinity_proxy', 'dissolved_inorganic_carbon_in_sea_water_proxy'], 'TA, DIC (µmol kg$^{-1}$)'),
    (['saturation_state_of_aragonite_proxy', 'saturation_state_of_calcite_proxy'], 'Saturation state Ω'),
    (['partial_pressure_of_carbon_dioxide_in_sea_water_proxy'], 'pCO$_2$ (µatm)'),
    (['sea_water_ph_reported_on_total_scale_proxy'], 'pH (total scale)'),
]
SERIES_LABELS = {
    'total_alkalinity_proxy': 'TA',
    'dissolved_inorganic_carbon_in_sea_water_proxy': 'DIC',
    'saturation_state_of_aragonite_proxy': 'Aragonite',
    'saturation_state_of_calcite_proxy': 'Calcite',
}

ADCP_PANELS = [
    ('eastward_sea_water_velocity', 'Eastward velocity'),
    ('northward_sea_water_velocity', 'Northward velocity'),
    ('upward_sea_water_velocity', 'Upward velocity'),
]



# ---------------------------------------------------------------------------
# Finding files and reading data
# ---------------------------------------------------------------------------

def load_deployment_info(buoy_name):

    script_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(script_dir, 'info_jsons', 'deployments', f'{buoy_name}_deployments.json')
    with open(json_path, 'r') as f:
        return json.load(f)



def recovered_savedir(buoy_name, deployment_name, inst_type):
    """
    The folder the recovered processing writes inst_type ('adcp' or 'ctd')
    files to. Mirrors nemo_general_functions.get_datalocations, without
    creating the folder.
    """

    script_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(script_dir, 'info_jsons', 'pathdirs.json'), 'r') as f:
        savedir = json.load(f).get('data_savedir')
    if savedir is None:
        raise KeyError("'data_savedir' is required in info_jsons/pathdirs.json")
    if buoy_name in ['chaba', 'nemoss']:
        savedir = os.path.join(savedir, buoy_name, deployment_name, inst_type)
    return savedir



def find_netcdf_files(buoy_name, deployment_name, instrument):
    """Paths of the processed netCDF file(s) for one instrument type, one per serial number."""

    inst_type, pattern = FILE_PATTERNS[instrument]
    pattern = pattern.format(buoy=buoy_name.lower(), deployment=deployment_name.lower())
    savedir = recovered_savedir(buoy_name, deployment_name, inst_type)
    files = sorted(glob.glob(os.path.join(savedir, pattern)))
    if instrument == 'adcp':
        # Skip the time-averaged copies (..._adcp_sn<serial>_<N>min.nc)
        files = [path for path in files if not path.lower().endswith('min.nc')]
    if len(files) == 0:
        raise FileNotFoundError(f'No {instrument} netCDF found matching {os.path.join(savedir, pattern)}')
    return files



def _serial_from_path(path):
    """Serial number from a processed file name (its last '_' token, without 'sn')."""

    stem = os.path.splitext(os.path.basename(path))[0]
    token = stem.split('_')[-1]
    return token[2:] if token.lower().startswith('sn') else token



def _parse_time(value):
    """A user-entered time as a naive UTC pandas Timestamp, or None if blank."""

    if value is None or str(value).strip() == '':
        return None
    timestamp = pd.Timestamp(str(value).strip())
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert('UTC').tz_localize(None)
    return timestamp



def _subset_time(dataset, start_time, end_time):

    dataset = dataset.sortby('time')
    return dataset.sel(time=slice(start_time, end_time))



def _has_data(dataset, name):

    return name in dataset and bool(np.isfinite(dataset[name].values.astype(float)).any())



NICE_BIN_WIDTHS = [pd.Timedelta(value) for value in
                   ['1s', '2s', '5s', '10s', '30s', '1min', '2min', '5min', '10min', '15min', '30min',
                    '1h', '2h', '3h', '6h', '12h', '1D', '2D', '7D']]


def _nice_bin_width(span, max_bins):
    """The smallest round bin width giving at most max_bins bins over span."""

    for width in NICE_BIN_WIDTHS:
        if span / width <= max_bins:
            return width
    return NICE_BIN_WIDTHS[-1]


def _format_bin_width(width):

    seconds = int(width.total_seconds())
    for unit_seconds, unit in [(86400, 'day'), (3600, 'h'), (60, 'min'), (1, 's')]:
        if seconds % unit_seconds == 0:
            count = seconds // unit_seconds
            return f'{count} {unit}{"s" if unit == "day" and count > 1 else ""}'
    return str(width)



def _bin_series(times, values, max_points=MAX_LINE_POINTS):
    """
    Bin-average a long series for display. Returns (times, mean, low, high);
    low/high are None when the series is short enough to plot as is.
    """

    series = pd.Series(np.asarray(values, dtype=float), index=pd.DatetimeIndex(times)).dropna()
    if len(series) <= max_points:
        return series.index, series.values, None, None

    bin_width = _nice_bin_width(series.index[-1] - series.index[0], max_points)
    grouped = series.resample(bin_width)
    # Empty bins stay NaN, so gaps in the record show as gaps in the line
    return grouped.mean().index, grouped.mean().values, grouped.min().values, grouped.max().values



# ---------------------------------------------------------------------------
# Shared styling
# ---------------------------------------------------------------------------

def _style_axis(ax):

    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_color('#bbbbbb')
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.yaxis.label.set_color('#191919')



def _format_time_axis(ax):

    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))



def _plot_line(ax, times, values, color, label=None):
    """Bin mean as a line, with a light min-max band when binned."""

    bin_times, mean, low, high = _bin_series(times, values)
    if low is not None:
        ax.fill_between(bin_times, low, high, color=color, alpha=0.18, linewidth=0)
    ax.plot(bin_times, mean, color=color, linewidth=1.2, label=label)
    return low is not None



def _figure_title(fig, deployment_info, deployment_name, instrument_label, start_time, end_time, binned):

    title = f'{deployment_info.get("buoy_title", deployment_info.get("buoy_name"))} · {deployment_name} · {instrument_label}'
    subtitle = f'{start_time:%Y-%m-%d %H:%M} to {end_time:%Y-%m-%d %H:%M} UTC'
    if binned:
        subtitle += '   (line: bin mean; shading: bin min-max)'
    height = fig.get_figheight()
    fig.suptitle(title, x=0.01, y=1 - 0.2 / height, ha='left', va='top', fontsize=13,
                 fontweight='bold', color='#191919')
    fig.text(0.01, 1 - 0.5 / height, subtitle, ha='left', va='top', fontsize=9, color=TEXT_SECONDARY)



def _header_top(fig):
    """Top of the plotting area, leaving room for the title, subtitle and panel titles."""

    return 1 - 1.1 / fig.get_figheight()



# ---------------------------------------------------------------------------
# Instrument plots
# ---------------------------------------------------------------------------

def plot_adcp(path, deployment_info, deployment_name, start_time=None, end_time=None):

    variables = [name for name, _ in ADCP_PANELS]
    with xr.open_dataset(path) as dataset:
        missing = [name for name in variables if name not in dataset]
        if missing:
            raise ValueError(f'{os.path.basename(path)} has no earth-coordinate velocities ({", ".join(missing)}).')
        dataset = _subset_time(dataset[variables], start_time, end_time).load()
    if dataset.sizes['time'] == 0:
        raise ValueError('No ADCP data in the selected time range.')

    # Bin-average long records so each panel has at most MAX_ADCP_COLUMNS columns
    binned = dataset.sizes['time'] > MAX_ADCP_COLUMNS
    if binned:
        times = pd.DatetimeIndex(dataset['time'].values)
        bin_width = _nice_bin_width(times[-1] - times[0], MAX_ADCP_COLUMNS)
        dataset = dataset.resample(time=bin_width).mean()

    times = dataset['time'].values
    depths = dataset['depth'].values

    # Symmetric color limits around zero (diverging scale, neutral at 0).
    # Horizontal components share a scale so they can be compared directly.
    def robust_limit(names):
        values = np.concatenate([np.abs(dataset[name].values).ravel() for name in names])
        values = values[np.isfinite(values)]
        return float(np.percentile(values, 98)) if len(values) else 1.0

    horizontal_limit = robust_limit(variables[:2])
    vertical_limit = robust_limit(variables[2:])

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.92, top=_header_top(fig), bottom=0.07, hspace=0.2)
    for ax, (name, label) in zip(axes, ADCP_PANELS):
        limit = vertical_limit if name.startswith('upward') else horizontal_limit
        mesh = ax.pcolormesh(times, depths, dataset[name].values.T, cmap='RdBu_r',
                             vmin=-limit, vmax=limit, shading='nearest')
        ax.set_ylim(np.nanmax(depths), np.nanmin(depths))  # depth positive down: surface at top
        ax.set_ylabel('Depth (m)')
        ax.set_title(label, loc='left', fontsize=10, color='#191919')
        _style_axis(ax)
        ax.grid(False)
        colorbar = fig.colorbar(mesh, ax=ax, pad=0.015, fraction=0.03)
        colorbar.set_label('m s$^{-1}$', color=TEXT_SECONDARY)
        colorbar.ax.tick_params(labelsize=8, colors=TEXT_SECONDARY)
        colorbar.outline.set_visible(False)
    _format_time_axis(axes[-1])

    first_time, last_time = pd.Timestamp(times[0]), pd.Timestamp(times[-1])
    _figure_title(fig, deployment_info, deployment_name,
                  f'ADCP velocity · SN {_serial_from_path(path)}', first_time, last_time, False)
    if binned:
        fig.text(0.92, 1 - 0.5 / fig.get_figheight(), f'shown as {_format_bin_width(bin_width)} bin means',
                 ha='right', va='top', fontsize=9, color=TEXT_SECONDARY)
    return fig



def plot_ctd(path, deployment_info, deployment_name, instrument_label, start_time=None, end_time=None):
    """SBE37 / HydroCAT / SeapHOx: measured variables, plus a proxy column when present."""

    with xr.open_dataset(path) as dataset:
        dataset = _subset_time(dataset, start_time, end_time).load()
    if dataset.sizes['time'] == 0:
        raise ValueError(f'No {instrument_label} data in the selected time range.')
    times = dataset['time'].values

    def panels_with_data(panels):
        return [(names, label) for names, label in panels
                if any(_has_data(dataset, name) for name in names)]

    columns = [panels_with_data(CTD_MEASURED_PANELS)]
    proxy_panels = panels_with_data(CTD_PROXY_PANELS)
    if proxy_panels:
        columns.append(proxy_panels)
    if len(columns[0]) == 0:
        raise ValueError(f'{os.path.basename(path)} has no plottable data in the selected time range.')

    n_rows = max(len(column) for column in columns)
    n_cols = len(columns)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 2.2 * n_rows + 1.4),
                             sharex=True, squeeze=False)
    fig.subplots_adjust(left=0.06 if n_cols > 1 else 0.09, right=0.98, top=_header_top(fig),
                        bottom=0.6 / fig.get_figheight(), hspace=0.18, wspace=0.18)
    binned = False
    for column_index, panels in enumerate(columns):
        for row in range(n_rows):
            ax = axes[row, column_index]
            if row >= len(panels):
                ax.set_visible(False)
                continue
            names, label = panels[row]
            present = [name for name in names if _has_data(dataset, name)]
            for color, name in zip(SERIES_COLORS, present):
                binned |= _plot_line(ax, times, dataset[name].values, color,
                                     label=SERIES_LABELS.get(name, name))
            if len(present) > 1:
                ax.legend(loc='upper left', ncol=len(present), frameon=False, fontsize=9)
            ax.set_ylabel(label, fontsize=9)
            _style_axis(ax)
        # Time labels on the lowest visible panel of each column
        bottom_ax = axes[len(panels) - 1, column_index]
        bottom_ax.xaxis.set_tick_params(labelbottom=True)
        _format_time_axis(bottom_ax)
    if n_cols > 1:
        axes[0, 0].set_title('Measured', loc='left', fontsize=10, color='#191919')
        axes[0, 1].set_title('Carbonate system (proxies)', loc='left', fontsize=10, color='#191919')

    _figure_title(fig, deployment_info, deployment_name,
                  f'{instrument_label} · SN {_serial_from_path(path)}',
                  pd.Timestamp(times.min()), pd.Timestamp(times.max()), binned)
    return fig



def _depth_from_attr(dataset):

    for attr_name in ['instrument_depth', 'insturment_depth']:
        attr_value = str(dataset.attrs.get(attr_name, '')).replace('m', '').strip()
        try:
            return float(attr_value)
        except ValueError:
            continue
    return None



def _sbe56_instrument_depth(dataset, path, deployment_info, deployment_name):
    """
    Thermistor depth from the file attribute, else the deployment JSON
    (matched by serial number), else the file's depth variable.
    """

    depth = _depth_from_attr(dataset)
    if depth is not None:
        return depth

    serial = _serial_from_path(path).lower()
    instruments = deployment_info['deployments'].get(deployment_name, {}).get('instruments', {})
    for record in instruments.values():
        if (isinstance(record, dict) and str(record.get('sn', '')).strip().lower() == serial
                and record.get('instrument_depth') is not None):
            return float(record['instrument_depth'])

    if _has_data(dataset, 'depth'):
        return float(np.nanmedian(dataset['depth'].values.astype(float)))
    return np.inf



def plot_sbe56(files, deployment_info, deployment_name, start_time=None, end_time=None):

    records = []
    for path in files:
        with xr.open_dataset(path) as dataset:
            depth = _sbe56_instrument_depth(dataset, path, deployment_info, deployment_name)
            subset = _subset_time(dataset[['sea_water_temperature']], start_time, end_time).load()
        if subset.sizes['time'] > 0:
            records.append((depth, _serial_from_path(path), subset['time'].values,
                            subset['sea_water_temperature'].values))
    if len(records) == 0:
        raise ValueError('No SBE56 data in the selected time range.')
    records.sort(key=lambda record: record[0])  # shallowest first

    fig, axes = plt.subplots(len(records), 1, figsize=(12, 1.9 * len(records) + 1.4),
                             sharex=True, sharey=True, squeeze=False)
    axes = axes[:, 0]
    fig.subplots_adjust(left=0.07, right=0.98, top=_header_top(fig),
                        bottom=0.6 / fig.get_figheight(), hspace=0.35)
    binned = False
    for ax, (depth, serial, times, values) in zip(axes, records):
        binned |= _plot_line(ax, times, values, SERIES_COLORS[0])
        depth_text = f'{depth:g} m' if np.isfinite(depth) else 'depth unknown'
        ax.set_title(f'{depth_text}  ·  SN {serial}', loc='left', fontsize=10, color='#191919')
        ax.set_ylabel('°C', fontsize=9)
        _style_axis(ax)
    _format_time_axis(axes[-1])

    first_time = min(pd.Timestamp(record[2].min()) for record in records)
    last_time = max(pd.Timestamp(record[2].max()) for record in records)
    _figure_title(fig, deployment_info, deployment_name, 'SBE56 temperature',
                  first_time, last_time, binned)
    return fig



def _save_path_for(save_path, serial, n_figures):
    """save_path itself for a single figure; otherwise with _sn<serial> before the extension."""

    if n_figures == 1:
        return save_path
    root, ext = os.path.splitext(save_path)
    return f'{root}_sn{serial}{ext or ".png"}'



def plot_buoy_data(buoy_name, deployment_name, instrument, start_time=None, end_time=None,
                   save_path=None, show=True):
    """
    Plot one instrument type for one deployment: one figure per serial
    number (SBE56s share one figure). start_time/end_time are text or
    timestamps (UTC); None means the start/end of the record. Saves to
    save_path when given (adding _sn<serial> when there are several
    figures); shows the figures when show is True. Returns the figures.
    """

    instrument = instrument.strip().lower()
    if instrument not in INSTRUMENTS:
        raise ValueError(f'Instrument must be one of {INSTRUMENTS}.')
    deployment_info = load_deployment_info(buoy_name)
    if deployment_name not in deployment_info.get('deployments', {}):
        raise KeyError(f"Deployment '{deployment_name}' not found for buoy '{buoy_name}'.")

    start_time, end_time = _parse_time(start_time), _parse_time(end_time)
    if start_time is not None and end_time is not None and start_time >= end_time:
        raise ValueError('The start time must be before the end time.')

    files = find_netcdf_files(buoy_name, deployment_name, instrument)
    if instrument == 'sbe56':
        figures = [('sbe56', plot_sbe56(files, deployment_info, deployment_name, start_time, end_time))]
    else:
        figures = []
        for path in files:
            try:
                if instrument == 'adcp':
                    fig = plot_adcp(path, deployment_info, deployment_name, start_time, end_time)
                else:
                    fig = plot_ctd(path, deployment_info, deployment_name, INSTRUMENT_LABELS[instrument],
                                   start_time, end_time)
            except ValueError as e:
                print(f'Skipping {os.path.basename(path)}: {e}')
                continue
            figures.append((_serial_from_path(path), fig))
        if len(figures) == 0:
            raise ValueError(f'No {instrument} data could be plotted for the selected time range.')

    for serial, fig in figures:
        if save_path:
            path = _save_path_for(save_path, serial, len(figures))
            fig.savefig(path, dpi=150)
            print(f'Saved {path}')
    if show:
        plt.show()
    else:
        for _, fig in figures:
            plt.close(fig)
    return [fig for _, fig in figures]



# ---------------------------------------------------------------------------
# Interactive use
# ---------------------------------------------------------------------------

def _prompt_choice(prompt_text, choices):

    while True:
        value = input(prompt_text).strip()
        lowered = {choice.lower(): choice for choice in choices}
        if value.lower() in lowered:
            return lowered[value.lower()]
        print(f'Choose one of: {", ".join(choices)}')



def interactive_plot():

    print('--- Plot recovered NEMO data ---')
    buoy_name = input('Buoy name (e.g. chaba, nemoss): ').strip()
    try:
        deployment_info = load_deployment_info(buoy_name)
    except FileNotFoundError:
        print(f"No deployment info found for buoy '{buoy_name}'.")
        return

    deployments = deployment_info.get('deployments', {})
    print('Deployments: ' + ', '.join(deployments))
    deployment_name = _prompt_choice('Deployment name: ', list(deployments))
    instrument = _prompt_choice(f'Instrument ({"/".join(INSTRUMENTS)}): ', INSTRUMENTS)

    deployment = deployments[deployment_name]
    print(f'Deployment runs {deployment.get("start", "?")} to {deployment.get("end", "present")}.')
    while True:
        try:
            start_time = _parse_time(input('Start time (UTC, e.g. 2024-06-01 or 2024-06-01T12:00; blank for record start): '))
            end_time = _parse_time(input('End time (UTC; blank for record end): '))
            break
        except ValueError as e:
            print(f'Could not read that time: {e}')
    save_path = input('Save figure to (path ending .png/.pdf; blank to only display): ').strip() or None

    try:
        plot_buoy_data(buoy_name, deployment_name, instrument, start_time, end_time,
                       save_path=save_path, show=True)
    except Exception as e:
        print(f'Plotting failed: {e}')



def main():

    parser = argparse.ArgumentParser(description='Plot processed (recovered) NEMO netCDF data')
    parser.add_argument('--buoy', type=str, help='Buoy name, e.g. chaba')
    parser.add_argument('--deployment', type=str, help='Deployment name, e.g. chaba24a')
    parser.add_argument('--instrument', type=str, choices=INSTRUMENTS, help='Instrument to plot')
    parser.add_argument('--start', type=str, default=None, help='Start time (UTC); default record start')
    parser.add_argument('--end', type=str, default=None, help='End time (UTC); default record end')
    parser.add_argument('--save', type=str, default=None, help='Save the figure(s) to this path')
    parser.add_argument('--no-show', action='store_true', help='Do not open a plot window')
    args = parser.parse_args()

    if not (args.buoy and args.deployment and args.instrument):
        interactive_plot()
        return
    plot_buoy_data(args.buoy, args.deployment, args.instrument, args.start, args.end,
                   save_path=args.save, show=not args.no_show)



if __name__ == '__main__':
    main()
