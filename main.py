# Imports
import re
from pathlib import Path

import argparse
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from desktop_notifier import DesktopNotifierSync

# From Local Files
from analysis import compute_channel_mean_differences, find_bumps, measure_bump
from analysis_helpers import get_channel_names_by_arm_code, get_arm_name, get_probe_by_channel, get_probe_index_by_fullname
from data_io import read_keyence, read_probes_csv
from plotting import plot_by_height, plot_channel_mean_differences, plot_full, plotting_newton_cooling_fit, plot_outside_comparison, plot_bump_detail, plot_bump_sizes
import open_meteo as om

# Notification Setup
notifier = DesktopNotifierSync()

# Global plot settings
plt.rcParams["timezone"] = 'America/New_York'

# Sensor Timezone
tz = "America/New_York"  # Eastern Time (ET) for the sensor data

# Setup parser
parser = argparse.ArgumentParser(
    prog='Probe Data Analysis',
    description='Read a Keyence CSV file and create temperature-channel plots and statistics.',
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)

# Parser arguments
parser.add_argument('--database', type=str, default='./Data', help='Input Keyence CSV file database')
parser.add_argument('--probes', type=str, default='./probes.csv', help='Input probes CSV file')
parser.add_argument('--dates', type=str, default=None, help='Date range for analysis in the format YYYY-MM-DD:YYYY-MM-DD') # Assumes ET
parser.add_argument('--last_week', action='store_true', help='Analyze data from the last week')
parser.add_argument('--last_day', action='store_true', help='Analyze data from the last day')

parser.add_argument('--reference_probe', type=int, default=32, help='Reference probe number for temperature analysis')
parser.add_argument('--sigma-multiplier', type=float, default=3.0, help='Multiplier for standard deviation thresholding')
parser.add_argument('--title', type=str, default='Temperature of every probe', help='Title used for the full-data plot')
parser.add_argument('--height_unit', type=str, default='in', help='Unit of the heights (Z column) in probes.csv, shown in legends and axes')
parser.add_argument('--outside_probe', type=str, default='AO1', help='Outside (ambient) probe for --outside_comparison: arm_code + loc_code from probes.csv')
parser.add_argument('--verbose', action='store_true', help='Enable verbose output for debugging and information purposes')
parser.add_argument('--notifyme',action='store_true', help='Enable desktop notifications for analysis progress and completion')

parser.add_argument('--om', action='store_true', help='Open-Meteo API data retrieval for the specified coordinates and date range')

parser.add_argument('--lower_temp_bound', type=float, default=-10)
parser.add_argument('--upper_temp_bound', type=float, default=20)

# Plot Options
parser.add_argument('--plot_by_height', action='store_true', help='Plot the data by height (makes a heatmap plot with the x-axis as time and the y-axis as height)')
parser.add_argument('--outside_comparison', action='store_true', help='Subtracts outside probe from plots') # Assumes probe labelled AO is the outside probe
parser.add_argument('--plot_full', action='store_true', help='Plot the full data')
parser.add_argument('--newton_cooling_fit', action='store_true', help='Fit the Newton cooling model to the data') # TODO: NOT YET IMPLEMENTED
parser.add_argument('--plot_by_arm', action='store_true', help='Plot the data by arm')
parser.add_argument('--plot_by_height_by_arm', action='store_true', help='Plot the data by height and arm (makes a heatmap plot with the x-axis as time and the y-axis as height)')
parser.add_argument('--three_by_two', action='store_true', help='Plot the data in a 3x2 grid of subplots')
parser.add_argument('--bumps', action='store_true', help='Find every bump of the outside temperature; plot each one in detail with the size and delay of every probe')
parser.add_argument('--bump_min', type=float, default=2.0, help='Smallest outside-temperature bump to analyse (degrees C above the lows around it)')

parser.add_argument('--lat', type=float, default=46.643960446689576, help='Latitude for Open-Meteo API requests')
parser.add_argument('--lon', type=float, default=-88.48359437987996, help='Longitude for Open-Meteo API requests')

args = parser.parse_args()
Path("./plots").mkdir(exist_ok=True)  # folder for the figures

# Validate arguments
if args.sigma_multiplier <= 0: parser.error('--sigma-multiplier must be greater than zero')
if args.verbose: print("Verbose output enabled")
if args.notifyme: print("Desktop notifications enabled")
if args.verbose and args.database: print(f"Database path: {args.database}")
if args.verbose and args.probes: print(f"Probes CSV path: {args.probes}")
if args.verbose and args.reference_probe: print(f"Reference probe number: {args.reference_probe}")
if args.verbose and args.sigma_multiplier: print(f"Sigma multiplier: {args.sigma_multiplier}")
if args.verbose and args.title: print(f"Plot title: {args.title}")
if args.verbose and args.lower_temp_bound: print(f"Lower temperature bound: {args.lower_temp_bound}")
if args.verbose and args.upper_temp_bound: print(f"Upper temperature bound: {args.upper_temp_bound}")
if args.verbose and args.om: print(f"Open-Meteo API data retrieval enabled for coordinates: {args.lat}, {args.lon}")

if args.om:
    om.setup()  # Setup Open-Meteo API client

# Interpret arguments
if args.dates:
    start_time = pd.to_datetime(args.dates.split(':')[0]).tz_localize(tz) if args.dates else None
    end_time = pd.to_datetime(args.dates.split(':')[1]).tz_localize(tz) if args.dates else None
elif args.last_week:
    end_time = pd.Timestamp.now(tz=tz).to_datetime()
    start_time = end_time - pd.to_timedelta(7, 'D')
elif args.last_day:
    end_time = pd.Timestamp.now(tz=tz).to_datetime()
    start_time = end_time - pd.to_timedelta(1, 'D')
else:
    start_time = None
    end_time = None

if args.verbose and start_time is not None and end_time is not None:
    print(f"Grabbing date range for analysis (ET): {start_time.tz_convert(tz).strftime('%Y-%m-%d %H:%M:%S')} to {end_time.tz_convert(tz).strftime('%Y-%m-%d %H:%M:%S')}")

# Refers to the main function in data_io.py to read the Keyence CSV file
data, time_array, column_names = read_keyence(args, start_time=start_time, end_time=end_time)

if args.verbose and len(time_array) > 0:
    print(f"Data read successfully. Date range (ET): {time_array[0].tz_convert(tz).strftime('%Y-%m-%d %H:%M:%S')} to {time_array[-1].tz_convert(tz).strftime('%Y-%m-%d %H:%M:%S')}")

start_date = time_array[0] if len(time_array) > 0 else None
end_date = time_array[-1] if len(time_array) > 0 else None
safe_filename = f"{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}" if start_date and end_date else "unknown_dates"

# Read the probes CSV file
probes_df = read_probes_csv(args.probes)

# Arms with at least two probes (a height map needs two heights), in the order of probes.csv.
# A probe alone on its arm, such as the outside air, is left out of the height maps.
arms = [arm for arm in probes_df['arm_code'].unique() if (probes_df['arm_code'] == arm).sum() >= 2]
arm_probes = probes_df[probes_df['arm_code'].isin(arms)]
arm_channels = [name for name in column_names if get_probe_by_channel(name, arm_probes) is not None]

# Identifies the valid probe names from the probes CSV file
if args.verbose:
    for probe in probes_df.itertuples():
        if column_names[probe.Index] == f"(NR-{probe.nr_num})TH-CH0{probe.ch_num}":
            print(f"{column_names[probe.Index]} X{probe.extension_num:02d} : {probe.arm_code}-{probe.loc_code}")

# Plotting the data for plot_full if requested
if(args.plot_full):
    fig, fig2 = plot_full(args, data=data, column_names=column_names, probes_df=probes_df, time_array=time_array, om=(om if args.om else None), title=args.title)
    if fig is not None:
        fig.savefig(f"./plots/temperature_figure_{safe_filename}.png", dpi=500)
        # Succesfully saved fig1 at f"temperature_figure_{safe_filename}.png"
        if args.verbose:
            print(f"Saved full data plot as 'temperature_figure_{safe_filename}.png'")
    if fig2 is not None:
        fig2.savefig(f"./plots/temperature_histogram_{safe_filename}.png", dpi=500)
        if args.verbose:
            print(f"Saved full data histogram as 'temperature_histogram_{safe_filename}.png'")

if args.newton_cooling_fit:
    fig, fig2 = plotting_newton_cooling_fit(args, time_array=time_array, data=data, column_names=column_names, probes_df=probes_df, title="Surrounding temperature estimated with Newton's law of cooling")
    if fig is not None:
        fig.savefig(f"./plots/newton_cooling_fit_figure_{safe_filename}.png", dpi=500)
        if args.verbose:
            print(f"Saved Newton cooling fit plot as 'newton_cooling_fit_figure_{safe_filename}.png'")
    if fig2 is not None:
        fig2.savefig(f"./plots/newton_cooling_fit_histogram_{safe_filename}.png", dpi=500)
        if args.verbose:
            print(f"Saved Newton cooling fit histogram as 'newton_cooling_fit_histogram_{safe_filename}.png'")

if args.outside_comparison:
    fig, fig2 = plot_outside_comparison(data_frame=data, probes_df=probes_df, time_array=time_array, channel_names=column_names, outside_probe_name=args.outside_probe, outside_probe_loc="", title="Each probe compared with the outside probe", args=args)
    if fig is not None:
        fig.savefig(f"./plots/outside_comparison_figure_{safe_filename}.png", dpi=500)
        if args.verbose:
            print(f"Saved outside comparison plot as 'outside_comparison_figure_{safe_filename}.png'")
    if fig2 is not None:
        fig2.savefig(f"./plots/outside_comparison_histogram_{safe_filename}.png", dpi=500)
        if args.verbose:
            print(f"Saved outside comparison histogram as 'outside_comparison_histogram_{safe_filename}.png'")

if args.plot_by_height:
    # Create a heatmap plot with the x-axis as time and the y-axis as height
    fig = plot_by_height(args, data=data, time_array=time_array, column_names=arm_channels, probes_df=arm_probes, title="Temperature at each height, all arms together")
    if fig is not None:
        fig.savefig(f"./plots/temperature_by_height_{safe_filename}.png", dpi=500)
        if args.verbose:
            print(f"Saved temperature by height plot as 'temperature_by_height_{safe_filename}.png'")

if args.plot_by_arm:
    for arm_code in probes_df['arm_code'].unique():
        channel_names = [f"(NR-{row.nr_num})TH-CH0{row.ch_num}" for row in probes_df[probes_df['arm_code'] == arm_code].itertuples()]
        name = get_arm_name(arm_code, probes_df)
        title = f"Temperature on arm {name}" if len(channel_names) > 1 else f"Temperature of the {name} probe"
        fig, fig2 = plot_full(args, data=data, column_names=channel_names, probes_df=probes_df, time_array=time_array, om=(om if args.om else None), title=title)
        if fig is not None:
            fig.savefig(f"./plots/temperature_figure_arm_{arm_code}_{safe_filename}.png", dpi=500)
            if args.verbose:
                print(f"Saved arm {arm_code} data plot as 'temperature_figure_arm_{arm_code}_{safe_filename}.png'")
        if fig2 is not None:
            fig2.savefig(f"./plots/temperature_histogram_arm_{arm_code}_{safe_filename}.png", dpi=500)
            if args.verbose:
                print(f"Saved arm {arm_code} data histogram as 'temperature_histogram_arm_{arm_code}_{safe_filename}.png'")

if args.plot_by_height_by_arm:
    if args.three_by_two:
        # One panel per arm plus one with all arms, on one colour scale (1st to 99th percentile of the arm probes)
        vmin, vmax = np.nanpercentile(data[arm_channels].to_numpy(dtype=float), [1, 99])
        fig, axes = plt.subplots((len(arms) + 2) // 2, 2, figsize=(11, 10), sharex=True, constrained_layout=True, squeeze=False)
        for ax, arm_code in zip(axes.flat, arms):
            plot_by_height(args, ax=ax, data=data, vmin=vmin, vmax=vmax, time_array=time_array, column_names=get_channel_names_by_arm_code(arm_code, probes_df), probes_df=probes_df[probes_df['arm_code'] == arm_code], title=f"Arm {get_arm_name(arm_code, probes_df)}")
        result = plot_by_height(args, ax=axes.flat[len(arms)], data=data, vmin=vmin, vmax=vmax, time_array=time_array, column_names=arm_channels, probes_df=arm_probes, title="All arms together", return_image=True)
        for ax in axes.flat[len(arms) + 1:]:
            ax.set_visible(False)
        for ax in axes[:-1].flat:
            ax.set_xlabel("")  # the time label only under the bottom row
        axes[-1, 0].xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=6))  # fewer dates under the narrow panels, so they don't overlap
        if result is not None:
            fig.colorbar(result[1], ax=axes.ravel().tolist(), label='Temperature (°C)', extend='both')

        fig.savefig(f"./plots/temperature_by_height_3x2_{safe_filename}.png", dpi=500)
        if args.verbose:
            print(f"Saved combined temperature by height 3x2 grid plot as 'temperature_by_height_3x2_{safe_filename}.png'")
    else:
        for arm_code in arms:
            channel_names = get_channel_names_by_arm_code(arm_code, probes_df)
            fig = plot_by_height(args, data=data, time_array=time_array, column_names=channel_names, probes_df=probes_df[probes_df['arm_code'] == arm_code], title=f"Temperature at each height, arm {get_arm_name(arm_code, probes_df)}")
            if fig is None:
                if args.verbose:
                    print(f"Failed to create temperature by height plot for arm {arm_code}")
            else:
                fig.savefig(f"./plots/temperature_by_height_arm_{arm_code}_{safe_filename}.png", dpi=500)
                if args.verbose:
                    print(f"Saved temperature by height for arm {arm_code} plot as 'temperature_by_height_arm_{arm_code}_{safe_filename}.png'")

if args.bumps:
    outside_index = get_probe_index_by_fullname(args.outside_probe, probes_df)
    if outside_index is None:
        print(f"Outside probe '{args.outside_probe}' is not in probes.csv, so no bumps can be found (see --outside_probe)")
    else:
        outside = probes_df.loc[outside_index]
        outside_channel = f"(NR-{outside['nr_num']})TH-CH0{outside['ch_num']}"
        probe_channels = [name for name in arm_channels if name != outside_channel]  # the tank probes: arms with at least two probes
        peaks = find_bumps(data[outside_channel].to_numpy(), time_array, min_rise=args.bump_min)
        print(f"Found {len(peaks)} bumps of the outside temperature (at least {args.bump_min:g} °C)")
        tables = []
        for number, peak in enumerate(peaks, start=1):
            start, end = peak - np.timedelta64(6, "h"), peak + np.timedelta64(18, "h")  # 6 hours before to 18 hours after the outside peak
            peak_time = pd.Timestamp(peak).tz_localize("UTC").tz_convert(plt.rcParams["timezone"])  # as shown on the plots
            table = measure_bump(data, time_array, probe_channels, probes_df, start, end, peak)
            name = f"bump_{number}_{peak_time:%Y%m%d_%H%M}"
            fig = plot_bump_detail(args, data, time_array, probe_channels, probes_df, start, end, peak,
                                   title=f"Bump {number}: outside temperature highest on {peak_time:%b %d at %H:%M} (dashed line)")
            fig.savefig(f"./plots/{name}_detail.png", dpi=500)
            fig = plot_bump_sizes(table, title=f"Bump {number} ({peak_time:%b %d %H:%M}): how much and how late each probe followed the outside air", height_unit=args.height_unit)
            fig.savefig(f"./plots/{name}_size_and_delay.png", dpi=500)
            tables.append(table.assign(bump=number, outside_peak=f"{peak_time:%Y-%m-%d %H:%M}"))
        if tables:
            pd.concat(tables).to_csv(f"./plots/bumps_{safe_filename}.csv", index=False)
            print(f"Saved the size and delay of every probe for every bump in 'bumps_{safe_filename}.csv'")

if args.notifyme:
    notifier.send(
        title="Data Analysis Complete",
        message=f"Analysis for {safe_filename} has completed successfully."
    )
