# Imports
import re
from pathlib import Path

import argparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import asyncio
from desktop_notifier import DesktopNotifier

# From Local Files
from analysis import compute_channel_mean_differences
from analysis_helpers import get_channel_names_by_arm_code
from data_io import read_keyence, read_probes_csv
from plotting import plot_by_height, plot_channel_mean_differences, plot_full, plotting_newton_cooling_fit, plot_outside_comparison
import open_meteo as om

# Notifcation Setup
notifier = DesktopNotifier()

# Global plot settings
plt.rcParams["timezone"] = 'America/New_York'
om.setup()  # Setup Open-Meteo API client

# Setup parser
parser = argparse.ArgumentParser(
    prog='Probe Data Analysis',
    description='Read a Keyence CSV file and create temperature-channel plots and statistics.',
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)

# Parser arguments
parser.add_argument('--database', type=str, default='./Data', help='Input Keyence CSV file database')
parser.add_argument('--probes', type=str, default='./probes.csv', help='Input probes CSV file')
parser.add_argument('--dates', type=str, default=None, help='Date range for analysis in the format YYYY-MM-DD:YYYY-MM-DD')
parser.add_argument('--last_week', action='store_true', help='Analyze data from the last week')
parser.add_argument('--last_day', action='store_true', help='Analyze data from the last day')

parser.add_argument('--reference_probe', type=int, default=32, help='Reference probe number for temperature analysis')
parser.add_argument('--sigma-multiplier', type=float, default=3.0, help='Multiplier for standard deviation thresholding')
parser.add_argument('--title', type=str, default='Temperature Measurement', help='Title used for the full-data plot')

parser.add_argument('--verbose', action='store_true', help='Enable verbose output for debugging and information purposes')
parser.add_argument('--notifications',action='store_true', help='Enable desktop notifications for analysis progress and completion')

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

parser.add_argument('--lat', type=float, default=46.643960446689576, help='Latitude for Open-Meteo API requests')
parser.add_argument('--lon', type=float, default=-88.48359437987996, help='Longitude for Open-Meteo API requests')

args = parser.parse_args()

# Validate arguments
if args.sigma_multiplier <= 0: parser.error('--sigma-multiplier must be greater than zero')
if args.verbose: print("Verbose output enabled")
if args.notifications: print("Desktop notifications enabled")
if args.verbose and args.database: print(f"Database path: {args.database}")
if args.verbose and args.probes: print(f"Probes CSV path: {args.probes}")
if args.verbose and args.reference_probe: print(f"Reference probe number: {args.reference_probe}")
if args.verbose and args.sigma_multiplier: print(f"Sigma multiplier: {args.sigma_multiplier}")
if args.verbose and args.title: print(f"Plot title: {args.title}")
if args.verbose and args.lower_temp_bound: print(f"Lower temperature bound: {args.lower_temp_bound}")
if args.verbose and args.upper_temp_bound: print(f"Upper temperature bound: {args.upper_temp_bound}")
if args.verbose: print(f"Coordinates for Analysis: {args.lat}, {args.lon}")

# Interpret arguments
if args.dates:
    start_time = np.asanyarray(args.dates.split(':')[0], dtype='datetime64[us]') if args.dates else None
    end_time = np.asanyarray(args.dates.split(':')[1], dtype='datetime64[us]') if args.dates else None
elif args.last_week:
    end_time = np.datetime64('now')
    start_time = end_time - np.timedelta64(7, 'D')
elif args.last_day:
    end_time = np.datetime64('now')
    start_time = end_time - np.timedelta64(1, 'D')
else:
    start_time = None
    end_time = None

if args.verbose and start_time is not None and end_time is not None:
    print(f"Grabbing date range for analysis: {start_time} to {end_time}")

# Refers to the main function in data_io.py to read the Keyence CSV file
data, time_array, dates_x, column_names = read_keyence(args, start_time=start_time, end_time=end_time)

if args.verbose and len(dates_x) > 0:
    print(f"Data read successfully. Date range: {dates_x[0]} to {dates_x[-1]}")

start_date = dates_x[0] if len(dates_x) > 0 else None
end_date = dates_x[-1] if len(dates_x) > 0 else None
safe_filename = f"{np.datetime_as_string(start_date,unit='D').replace('-', '')}_{np.datetime_as_string(end_date,unit='D').replace('-', '')}" if start_date and end_date else "unknown_dates"

# Read the probes CSV file
probes_df = read_probes_csv(args.probes)

# Identifies the valid probe names from the probes CSV file
if args.verbose:
    for probe in probes_df.itertuples():
        if column_names[probe.Index] == f"(NR-{probe.nr_num})TH-CH0{probe.ch_num}":
            print(f"{column_names[probe.Index]} X{probe.extension_num:02d} : {probe.arm_code}-{probe.loc_code}")

# Plotting the data for plot_full if requested
if(args.plot_full):
    fig, fig2 = plot_full(args, data=data, column_names=column_names, probes_df=probes_df, dates_x=dates_x, title=args.title)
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
    fig, fig2 = plotting_newton_cooling_fit(args, dates_x=dates_x, data=data, column_names=column_names, title="Newton Cooling Fit")
    if fig is not None:
        fig.savefig(f"./plots/newton_cooling_fit_figure_{safe_filename}.png", dpi=500)
        if args.verbose:
            print(f"Saved Newton cooling fit plot as 'newton_cooling_fit_figure_{safe_filename}.png'")
    if fig2 is not None:
        fig2.savefig(f"./plots/newton_cooling_fit_histogram_{safe_filename}.png", dpi=500)
        if args.verbose:
            print(f"Saved Newton cooling fit histogram as 'newton_cooling_fit_histogram_{safe_filename}.png'")

if args.outside_comparison:
    fig, fig2 = plot_outside_comparison(data_frame=data, probes_df=probes_df, dates_x=dates_x, channel_names=column_names, title="Temperature Difference from Outside Probe")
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
    fig = plot_by_height(args, data=data, dates_x=dates_x, column_names=column_names, probes_df=probes_df, title="Temperature Data by Height")
    if fig is not None:
        fig.savefig(f"./plots/temperature_by_height_{safe_filename}.png", dpi=500)
        if args.verbose:
            print(f"Saved temperature by height plot as 'temperature_by_height_{safe_filename}.png'")

if args.plot_by_arm:
    for arm_code in probes_df['arm_code'].unique():
        channel_names = [f"(NR-{row.nr_num})TH-CH0{row.ch_num}" for row in probes_df[probes_df['arm_code'] == arm_code].itertuples()]
        fig, fig2 = plot_full(args, data=data, column_names=channel_names, probes_df=probes_df, dates_x=dates_x, title=f"Temperature Data for Arm {arm_code}")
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

        fig, axes = plt.subplots(3, 2, figsize=(15, 10), constrained_layout=True)
        _, im = plot_by_height(args, ax=axes[2, 1], vmin=args.lower_temp_bound, vmax=args.upper_temp_bound, fig=fig, data=data, dates_x=dates_x, column_names=column_names, probes_df=probes_df, title=f"Combined Plot", return_image=True)

        def arm_code_plot(arm_code, ax):
            return plot_by_height(args, ax=ax, fig=fig, data=data, vmin=args.lower_temp_bound, vmax=args.upper_temp_bound, dates_x=dates_x, column_names=get_channel_names_by_arm_code(arm_code, probes_df), probes_df=probes_df[probes_df['arm_code'] == arm_code], title=f"Arm {arm_code}")

        arm_code_plot('EO', axes[0, 0])
        arm_code_plot('EM', axes[0, 1])
        arm_code_plot('C', axes[1, 0])
        arm_code_plot('NO', axes[1, 1])
        arm_code_plot('NM', axes[2, 0])

        fig.colorbar(im, ax=axes.ravel().tolist(), label='Temperature (°C)')

        fig.savefig(f"./plots/temperature_by_height_3x2_{safe_filename}.png", dpi=500)
        if args.verbose:
            print(f"Saved combined temperature by height 3x2 grid plot as 'temperature_by_height_3x2_{safe_filename}.png'")
    else:
        for arm_code in probes_df['arm_code'].unique():
            channel_names = get_channel_names_by_arm_code(arm_code, probes_df)
            fig = plot_by_height(args, data=data, dates_x=dates_x, column_names=channel_names, probes_df=probes_df[probes_df['arm_code'] == arm_code], title=f"Temperature Data by Height for Arm {arm_code}")
            if fig is None:
                if args.verbose:
                    print(f"Failed to create temperature by height plot for arm {arm_code}")
            else:
                fig.savefig(f"./plots/temperature_by_height_arm_{arm_code}_{safe_filename}.png", dpi=500)
                if args.verbose:
                    print(f"Saved temperature by height for arm {arm_code} plot as 'temperature_by_height_arm_{arm_code}_{safe_filename}.png'")

if args.notifications:
    async def send_completion_notification():
        await notifier.send(
            title="Data Analysis Complete",
            message=f"Analysis for {safe_filename} has completed successfully."
        )
    asyncio.run(send_completion_notification())