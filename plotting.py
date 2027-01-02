import math
from types import SimpleNamespace

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path

from analysis_helpers import get_probe_index_by_NR_CH, get_probe_index_by_name, get_probe_label, get_arm_name, sort_by_height
from analysis import compute_channel_mean_differences, histogram_layout, numeric_columns, fit_newton_cooling
from scipy.interpolate import interp1d

# Text sizes for every plot: change them here to make all text bigger or smaller
plt.rcParams.update({"font.size": 14, "axes.titlesize": 14, "legend.fontsize": 12,
                     "legend.title_fontsize": 12, "xtick.labelsize": 12, "ytick.labelsize": 12})

def format_time_axis(ax):
    """Readable dates on the time axis: 'Nov 28' with the hour under it."""
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    # ax.set_xlabel(f"Date and time ({plt.rcParams['timezone']})")
    ax.set_xlabel("Date and time")

def plot_outside_comparison(data_frame, probes_df, time_array, channel_names, outside_probe_name="AO", outside_probe_loc="1", title="Temperature Difference from Outside Probe", args=None):
    outside_probe_index = get_probe_index_by_name(outside_probe_name, outside_probe_loc, probes_df)
    if outside_probe_index is None:
        print(f"Warning: Outside probe '{outside_probe_name}{outside_probe_loc}' not found in the data. Skipping outside comparison plot.")
        return None, None
    if data_frame.empty or time_array is None or len(time_array) == 0:
        return None, None

    outside_probe = probes_df.loc[outside_probe_index]
    outside_probe_column = f"(NR-{outside_probe['nr_num']})TH-CH0{outside_probe['ch_num']}"
    if outside_probe_column not in data_frame.columns:
        print(f"Warning: Outside probe channel '{outside_probe_column}' not found in the data. Skipping outside comparison plot.")
        return None, None

    column_names = [
        name for name in channel_names
        if name != outside_probe_column and name in data_frame.columns
    ]
    if not column_names:
        return None, None

    value_columns = [*column_names, outside_probe_column]
    max_time_points = 5000
    samples_per_bin = max(1, math.ceil(len(data_frame) / max_time_points))
    if samples_per_bin > 1:
        column_indices = data_frame.columns.get_indexer(value_columns)
        bin_values = []
        bin_dates = []
        for start in range(0, len(data_frame), samples_per_bin):
            stop = min(start + samples_per_bin, len(data_frame))
            bin_values.append(
                data_frame.iloc[start:stop, column_indices].mean(axis=0).to_numpy()
            )
            bin_dates.append(time_array[(start + stop - 1) // 2])
        comparison_data = pd.DataFrame(bin_values, columns=value_columns)
        plot_dates = np.asarray(bin_dates)
    else:
        comparison_data = data_frame.loc[:, value_columns]
        plot_dates = time_array

    diff_frame = comparison_data[column_names].sub(
        comparison_data[outside_probe_column], axis=0
    )
    plot_args = SimpleNamespace(**vars(args)) if args is not None else SimpleNamespace()
    plot_args.rolling_window = max(1, math.ceil(3000 / samples_per_bin))
    outside_name = get_arm_name(outside_probe['arm_code'], probes_df)
    fig, fig2 = plot_full(plot_args, plot_dates, data=diff_frame, column_names=column_names, probes_df=probes_df, no_hist=True,
                          title=title, ylabel=f"Probe minus {outside_name} (°C)")
    if fig is not None:
        fig.axes[0].axhline(0, color="black", linewidth=1)  # 0 = same temperature as the outside probe
    return fig, fig2

def plot_full(args, time_array, data=None, dataMatrix=None, column_names=None, om=None, no_hist=True, probes_df=None, title="Temperature Measurement", ylabel="Temperature (°C)"):
    if data is not None:
        return std_plot_full(args, time_array, column_names, data, probes_df=probes_df, om=om, no_hist=no_hist, title=title, ylabel=ylabel)
    if dataMatrix is not None:
        data = pd.DataFrame(data=dataMatrix, columns=column_names)
        return std_plot_full(args, time_array, column_names, data, probes_df=probes_df, om=om, no_hist=no_hist, title=title, ylabel=ylabel)
    return None, None

def plotting_newton_cooling_fit(args, time_array, data=None, column_names=None, no_hist=False, probes_df=None, title="Temperature Measurement"):
    # Only the raw readings, so running means left by an earlier plot are not reused
    data = data[list(column_names)].copy()
    for column_name in tqdm(column_names, desc="Fitting Newton cooling model"):
        T_env_fit = fit_newton_cooling(data[column_name].to_numpy(), temp_lower_bound=args.lower_temp_bound, temp_upper_bound=args.upper_temp_bound)
        data[column_name] = T_env_fit

    return std_plot_full(args, time_array, column_names, data, no_hist=no_hist, probes_df=probes_df, title=title,
                         ylabel="Estimated surrounding temperature (°C)")

def std_plot_full(args, time_array, column_names, data, no_hist=False, probes_df=None, om=None, title="Temperature Measurement", ylabel="Temperature (°C)"):
    # Lines sorted from the highest probe to the lowest, named "arm, height" from probes.csv
    signal_columns = sort_by_height(column_names, probes_df)
    labels = [get_probe_label(name, probes_df, getattr(args, "height_unit", "in")) for name in signal_columns]
    colors = plt.cm.plasma(np.linspace(0, 0.62, len(signal_columns)))  # dark = highest probe, orange = lowest

    working_data = data
    rolling_window = getattr(args, "rolling_window", 3000)
    sigma_multiplier = getattr(args, "sigma_multiplier", 3.0)
    verbose = getattr(args, "verbose", False)

    for column_name in tqdm(signal_columns,desc=f"Rolling calculations"):
        if f"Rolling Mean ({column_name})" not in working_data.columns:
            working_data[f"Rolling Mean ({column_name})"] = working_data[column_name].rolling(
                window=rolling_window, center=True, min_periods=1
            ).mean()
        if f"Rolling STD ({column_name})" not in working_data.columns:
            ch_residual = working_data[column_name] - working_data[f"Rolling Mean ({column_name})"]
            working_data[f"Rolling STD ({column_name})"] = ch_residual.rolling(
                window=rolling_window, center=True, min_periods=1
            ).std()

    if verbose:
        print(f"Calculated rolling means and standard deviations for {title}")

    # Length of the running mean in time, for the second title line
    us_to_min = np.timedelta64(1, "m") / np.timedelta64(1, "us")
    window_minutes = rolling_window * np.median(np.nonzero(np.diff(time_array))) / us_to_min
    window_text = f"{window_minutes / 60:.1f} hours" if window_minutes >= 120 else f"{window_minutes:.1f} minutes"


    fig, ax = plt.subplots(figsize=(11, 8.5), constrained_layout=True)
    ax.set_title(f"{title}\nLines: running mean over {window_text}. Bands: ±{sigma_multiplier:g} standard deviations.")
    format_time_axis(ax)
    ax.grid(True)
    ax.set_ylabel(ylabel)

    for column_name, label, color in zip(tqdm(signal_columns, desc="Plotting temperature data"), labels, colors):
        rolling_mean = working_data[f"Rolling Mean ({column_name})"]
        rolling_std = working_data[f"Rolling STD ({column_name})"]
        ax.fill_between(time_array, rolling_mean - sigma_multiplier * rolling_std, rolling_mean + sigma_multiplier * rolling_std,
                        color=color, alpha=0.2, linewidth=0)
        ax.plot(time_array, rolling_mean, color=color, linewidth=1.5, label=label)

    if om is not None:
        om.get_hourly_temperature(args.lat, args.lon, time_array[0], time_array[-1])
        ax.plot(om.hourly_df["date"], om.hourly_df["temperature_2m"], '*', color="black", label="OM", markersize=5, alpha=0.5)

    # y axis from the lowest band to the highest (not the fixed temperature bounds)
    means = working_data[[f"Rolling Mean ({name})" for name in signal_columns]].to_numpy(dtype=float)
    spreads = sigma_multiplier * working_data[[f"Rolling STD ({name})" for name in signal_columns]].to_numpy(dtype=float)
    if np.isfinite(means - spreads).any():
        low, high = np.nanmin(means - spreads), np.nanmax(means + spreads)
        margin = 0.05 * (high - low) if high > low else 0.5
        ax.set_ylim(low - margin, high + margin)

    if len(signal_columns) > 0:  # legend right of the plot, highest probe on top; one more column per 16 probes
        ax.legend(title="Probe (arm, height)", loc="upper left", bbox_to_anchor=(1.01, 1), ncol=1 + (len(signal_columns) - 1) // 16)

    if no_hist:
        fig2 = None
    else:
        n_rows, n_cols = histogram_layout(len(signal_columns))
        fig2, axes = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(n_cols * 3.0, n_rows * 2.6), squeeze=False)
        flat_axes = axes.flat

        all_values = working_data[signal_columns].to_numpy().ravel()
        valid_values = all_values[np.isfinite(all_values)]
        if valid_values.size:
            min_value = max(-10.0, float(valid_values.min()))
            max_value = min(20.0, float(valid_values.max()))
            bin_step = 0.1
            bins = np.arange(
                np.floor(min_value / bin_step) * bin_step,
                np.ceil(max_value / bin_step) * bin_step + bin_step,
                bin_step,
            )
        else:
            bins = np.linspace(-1, 1, 11)

        for idx, (column_name, label) in tqdm(list(enumerate(zip(signal_columns, labels))), desc="Generating temperature histograms"):
            channel_ax = flat_axes[idx]
            channel_ax.grid(True)
            channel_ax.hist(working_data[column_name], bins=bins, color='steelblue', alpha=1)
            channel_ax.set_title(label)
            channel_ax.set_xlabel("Temperature (°C)")
            channel_ax.set_ylabel("Count")

        for axis in flat_axes[len(signal_columns):]:
            axis.set_visible(False)

        fig2.suptitle(f"{title}: histogram of each probe")
        fig2.tight_layout(rect=[0, 0, 1, 0.98])

    return fig, fig2

def plot_by_height(args, time_array, data=None, column_names=None, probes_df=None, vmin=None, vmax=None, ax=None, fig=None, title="Temperature Measurement by Height", return_image=False):
    if data is None or column_names is None or probes_df is None:
        print("Error: Missing required data for plotting by height.")
        return None
    
    if data.empty or time_array is None or len(time_array) == 0:
        if args.verbose:
            print("No data available for plotting by height.")
        return None

    probe_channels = probes_df.copy()
    probe_channels["channel"] = [
        f"(NR-{nr_num})TH-CH0{ch_num}"
        for nr_num, ch_num in zip(probe_channels["nr_num"], probe_channels["ch_num"])
    ]
    available_channels = set(column_names) & set(data.columns)
    probe_channels["Z"] = pd.to_numeric(probe_channels["Z"], errors="coerce")
    probe_channels = probe_channels[
        probe_channels["channel"].isin(available_channels)
        & np.isfinite(probe_channels["Z"])
    ]

    if probe_channels.empty:
        if args.verbose:
            print("No valid probe channels with height information found for plotting by height.")
        return None

    values_by_probe = data.loc[:, probe_channels["channel"].tolist()].T
    values_by_probe.index = probe_channels["Z"].to_numpy(dtype=float)
    values_by_height = values_by_probe.groupby(level=0, sort=True).mean().T
    height_values = values_by_height.columns.to_numpy(dtype=float)
    if height_values.size < 2:
        if args.verbose:
            print("At least two distinct probe heights are required for interpolation.")
        return None

    # Average into 1000 equal time steps; steps with no data (a gap between files) stay blank
    values_by_height.index = pd.DatetimeIndex(time_array)
    values_by_height = values_by_height.resample(pd.Timedelta(time_array[-1] - time_array[0]) / 1000).mean()
    if vmin is None or vmax is None:  # colour scale from the data: 1st to 99th percentile
        vmin, vmax = np.nanpercentile(values_by_height.to_numpy(dtype=float), [1, 99])

    y_uniform = np.linspace(height_values.min(), height_values.max(), num=1000)
    data_uniform = interp1d(
        height_values,
        values_by_height.to_numpy(),
        kind="linear",
        axis=1,
    )(y_uniform)

    add_colorbar = ax is None
    if add_colorbar:
        if fig is None:
            fig, ax = plt.subplots(figsize=(11, 8.5), constrained_layout=True)
        else:
            ax = fig.add_subplot(111)
    else:
        fig = ax.figure

    times = values_by_height.index
    image = ax.imshow(data_uniform.T, aspect='auto', extent=[times[0].to_datetime64(), times[-1].to_datetime64(), y_uniform.min(), y_uniform.max()], origin='lower', cmap='viridis', vmin=vmin, vmax=vmax)
    ax.set_title(title)
    format_time_axis(ax)
    ax.set_ylabel(f"Height ({getattr(args, 'height_unit', 'in')})")
    ax.set_yticks(height_values, minor=True)  # longer ticks on the left mark the probe heights
    ax.yaxis.remove_overlapping_locs = False  # keep them where a labelled tick is at the same height
    ax.tick_params(axis="y", which="minor", length=6, width=1.5)

    if add_colorbar:
        fig.colorbar(image, label='Temperature (°C)', ax=ax, extend='both')

    if return_image:
        return fig, image
    return fig

def plot_bump_detail(args, data, time_array, channels, probes_df, start, end, peak_time, title):
    """One bump in detail: each probe's change since the start of the window, with a 10-minute running mean."""
    in_window = (time_array >= start) & (time_array <= end)
    window_data = data.loc[in_window, channels].reset_index(drop=True)
    change = window_data - window_data.bfill().iloc[0]  # change since the start of the window
    detail_args = SimpleNamespace(**vars(args))
    detail_args.rolling_window = max(1, round(10 / (np.median(np.diff(time_array)) / np.timedelta64(1, "m"))))  # 10 minutes
    fig, _ = std_plot_full(detail_args, time_array[in_window], channels, change, probes_df=probes_df, no_hist=True,
                           title=title, ylabel="Change since the start of this period (°C)")
    fig.axes[0].axvline(peak_time, color="black", linestyle="--", linewidth=1.5)  # highest outside temperature
    return fig

def plot_bump_sizes(table, title, height_unit="in"):
    """Size and delay of one bump for every probe, against height above the bottom and distance from the center."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharex="row", constrained_layout=True)
    for row, (distance, name) in enumerate([("height_from_bottom", "Height above the bottom"), ("distance_from_center", "Distance from the center")]):
        for col, (measure, label) in enumerate([("bump_size_C", "Size of the bump (°C)"), ("delay_h", "Delay after the outside peak (hours)")]):
            ax = axes[row, col]
            for i, (arm, group) in enumerate(table.groupby("arm", sort=False)):
                ax.plot(group[distance], group[measure], linestyle="none", marker="osD^vP*X"[i % 8], markersize=8, label=arm)
            ax.set_xlabel(f"{name} ({height_unit})")
            ax.set_ylabel(label)
            ax.grid(True)
            if table[distance].isna().all():
                ax.text(0.5, 0.5, "Fill in the R column (distance from\nthe center) in probes.csv", transform=ax.transAxes, ha="center", va="center")
    axes[0, 1].legend(*axes[0, 0].get_legend_handles_labels(), title="Arm", loc="upper left", bbox_to_anchor=(1.02, 1))  # right of the plots, so it hides no point
    fig.suptitle(title)
    return fig

def plot_channel_mean_differences(data_frame, time_array, channel_names, title="Temperature Difference from Mean"):
    diff_frame, _ = compute_channel_mean_differences(data_frame, channel_names)
    if diff_frame.empty:
        return None, None

    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.grid(True)
    ax.axhline(0, color='black', linewidth=1, linestyle='--')
    ax.set_title(title)
    ax.set_ylabel("Temperature Difference (°C)")
    ax.set_xlabel("Time")

    for column_name in diff_frame.columns:
        ax.plot(time_array, diff_frame[column_name], label=column_name)

    if len(diff_frame.columns) <= 8:
        ax.legend(loc='upper right', fontsize='x-small')

    n_rows = max(1, math.ceil(len(diff_frame.columns) / 4))
    fig2, axes = plt.subplots(nrows=n_rows, ncols=4, figsize=(15, 2.7 * n_rows), squeeze=False)
    flat_axes = axes.flat

    for idx, column_name in tqdm(enumerate(diff_frame.columns), desc="Generating temperature difference histograms"):
        channel_ax = flat_axes[idx]
        channel_ax.grid(True)
        values = diff_frame[column_name].dropna().to_numpy()
        if values.size > 0:
            bins = np.histogram_bin_edges(values, bins=30)
            channel_ax.hist(values, bins=bins, color='purple', alpha=0.7)
        channel_ax.axvline(0, color='black', linestyle='--', linewidth=1)
        channel_ax.set_title(column_name)
        channel_ax.set_xlabel("ΔT (°C)")
        channel_ax.set_ylabel("Count")

    for axis in flat_axes[len(diff_frame.columns):]:
        axis.set_visible(False)

    fig2.tight_layout(rect=[0, 0, 1, 0.98])
    return fig, fig2