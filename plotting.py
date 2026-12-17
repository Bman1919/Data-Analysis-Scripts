import math
from types import SimpleNamespace

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path

from analysis_helpers import get_probe_index_by_NR_CH, get_probe_index_by_name
from analysis import compute_channel_mean_differences, histogram_layout, numeric_columns, fit_newton_cooling
from scipy.interpolate import interp1d

def plot_outside_comparison(data_frame, probes_df, dates_x, channel_names, outside_probe_name="AO", outside_probe_loc="1", title="Temperature Difference from Outside Probe"):
    outside_probe_index = get_probe_index_by_name(outside_probe_name, outside_probe_loc, probes_df)
    if outside_probe_index is None:
        print(f"Warning: Outside probe '{outside_probe_name}{outside_probe_loc}' not found in the data. Skipping outside comparison plot.")
        return None, None
    if data_frame.empty or dates_x is None or len(dates_x) == 0:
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
            bin_dates.append(dates_x[(start + stop - 1) // 2])
        comparison_data = pd.DataFrame(bin_values, columns=value_columns)
        plot_dates = np.asarray(bin_dates)
    else:
        comparison_data = data_frame.loc[:, value_columns]
        plot_dates = dates_x

    diff_frame = comparison_data[column_names].sub(
        comparison_data[outside_probe_column], axis=0
    )
    plot_args = SimpleNamespace(rolling_window=max(1, math.ceil(3000 / samples_per_bin)))
    return plot_full(plot_args, plot_dates, data=diff_frame, column_names=column_names, no_hist=True, title=title)

def plot_full(args, dates_x, data=None, dataMatrix=None, column_names=None, no_hist=True, probes_df=None, title="Temperature Measurement"):
    if data is not None:
        return std_plot_full(args, dates_x, column_names, data, probes_df=probes_df, no_hist=no_hist, title=title)
    if dataMatrix is not None:
        data = pd.DataFrame(data=dataMatrix, columns=column_names)
        return std_plot_full(args, dates_x, column_names, data, probes_df=probes_df, no_hist=no_hist, title=title)
    return None, None

def plotting_newton_cooling_fit(args, dates_x, data=None, column_names=None, no_hist=False, title="Temperature Measurement"):
    # Dereferencing data and creating a new DataFrame
    
    data = data.copy()
    for column_name in tqdm(column_names, desc="Fitting Newton cooling model"):
        T_env_fit = fit_newton_cooling(data[column_name].to_numpy(), temp_lower_bound=args.lower_temp_bound, temp_upper_bound=args.upper_temp_bound)
        data[column_name] = T_env_fit

    return std_plot_full(args, dates_x, column_names, data, no_hist=no_hist, title=title)

def std_plot_full(args, dates_x, column_names, data, no_hist=False, probes_df=None, title="Temperature Measurement"):
    # signal_columns = numeric_columns(data, column_names)
    # if not signal_columns:
    #     return None, None

    # print(f"{len(column_names)} columns found for plotting: {', '.join(column_names)}")
    # signal_columns = [name for name in column_names if name in data.columns and pd.api.types.is_numeric_dtype(data[name])]
    # print(f"{len(signal_columns)} numeric columns found for plotting: {', '.join(signal_columns)}")
    signal_columns = column_names

    working_data = data
    rolling_window = getattr(args, "rolling_window", 3000)
    sigma_multiplier = getattr(args, "sigma_multiplier", 3.0)
    newton_cooling_fit = getattr(args, "newton_cooling_fit", False)
    verbose = getattr(args, "verbose", False)

    min_plotted = getattr(args, "lower_temp_bound", -10)
    max_plotted = getattr(args, "upper_temp_bound", 20)

    legend_labels = {}
    if probes_df is not None:
        if len(signal_columns) <= 8:
            for column_name in signal_columns:
                # (NR-1)TH-CH01
                nr_num = int(column_name.split(')TH-CH0')[0].split('(NR-')[-1])
                ch_num = int(column_name.split('-CH0')[-1])
                probe_index = get_probe_index_by_NR_CH(nr_num, ch_num, probes_df)
                if probe_index is not None:
                    probe = probes_df.loc[probe_index]
                    legend_labels[column_name] = f"{probe['arm_code']}-{probe['loc_code']}"
                else:
                    legend_labels[column_name] = column_name
        else:
            for probes in probes_df.itertuples():
                if probes.arm_code.startswith('A'):
                    legend_labels[f"(NR-{probes.nr_num})TH-CH0{probes.ch_num}"] = f"{probes.arm_code}-{probes.loc_code}"
    else:
        if len(signal_columns) <= 8:
            for column_name in signal_columns:
                legend_labels[column_name] = column_name
        else:
            legend_labels = None

    if 1 or not args.no_mean:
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
            min_plotted = min(min_plotted, working_data[f"Rolling Mean ({column_name})"].min())
            max_plotted = max(max_plotted, working_data[f"Rolling Mean ({column_name})"].max())

    if verbose:
        print(f"Calculated rolling means and standard deviations for {title}")

    fig, ax = plt.subplots(figsize=(11, 8.5))
    plt.gcf().autofmt_xdate()

    ax.set_title(
        f"{title} (Mean +/- {sigma_multiplier:g} Sigma Noise)"
        if 1 or not args.no_mean
        else title
    )
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%dth %H:%M:%S"))
    ax.set_xlabel("Time")
    ax.grid(True)
    ax.set_ylabel("Temperature (°C)")
    ax.set_ylim(max(getattr(args, "lower_temp_bound", -10), min_plotted), min(getattr(args, "upper_temp_bound", 20), max_plotted))

    for column_name in tqdm(signal_columns, desc="Plotting temperature data"):
        if 1 or not args.no_mean:
            rolling_mean = working_data[f"Rolling Mean ({column_name})"]
            rolling_std = working_data[f"Rolling STD ({column_name})"]
            lower_bound = rolling_mean - sigma_multiplier * rolling_std
            upper_bound = rolling_mean + sigma_multiplier * rolling_std
            ax.fill_between(
                dates_x,
                lower_bound,
                upper_bound,
                color='skyblue',
                alpha=0.5,
                linewidth=0,
            )
            if legend_labels is not None:
                if column_name in legend_labels.keys():
                    ax.plot(dates_x, rolling_mean, linewidth=1, label=legend_labels[column_name])
                else:
                    ax.plot(dates_x, rolling_mean, linewidth=1)
        else:
            ax.plot(dates_x, working_data[column_name], label=column_name)

    if len(signal_columns) > 0 and legend_labels is not None:
        ax.legend(loc='best')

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

        for idx, column_name in tqdm(list(enumerate(signal_columns)), desc="Generating temperature histograms"):
            channel_ax = flat_axes[idx]
            channel_ax.grid(True)
            channel_ax.hist(working_data[column_name], bins=bins, color='steelblue', alpha=1)
            channel_ax.set_title(column_name)
            channel_ax.set_xlabel("Temperature (°C)")
            channel_ax.set_ylabel("Count")

        for axis in flat_axes[len(signal_columns):]:
            axis.set_visible(False)

        fig2.suptitle("Temperature Histogram")
        fig2.tight_layout(rect=[0, 0, 1, 0.98])

    return fig, fig2

def plot_by_height(args, dates_x, data=None, column_names=None, probes_df=None, vmin=-10.0, vmax=20.0, ax=None, fig=None, title="Temperature Measurement by Height", return_image=False):
    if data is None or column_names is None or probes_df is None:
        print("Error: Missing required data for plotting by height.")
        return None
    
    if data.empty or dates_x is None or len(dates_x) == 0:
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

    max_time_points = 5000
    if len(values_by_height) > max_time_points:
        samples_per_bin = int(np.ceil(len(values_by_height) / max_time_points))
        time_bin_ids = np.arange(len(values_by_height)) // samples_per_bin
        values_by_height = values_by_height.groupby(time_bin_ids, sort=True).mean()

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
            fig, ax = plt.subplots(figsize=(11, 8.5))
        else:
            ax = fig.add_subplot(111)
    else:
        fig = ax.figure

    image = ax.imshow(data_uniform.T, aspect='auto', extent=[dates_x[0], dates_x[-1], y_uniform.min(), y_uniform.max()], origin='lower', cmap='viridis', vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel("Height (Z)")

    if add_colorbar:
        fig.colorbar(image, label='Temperature (°C)', ax=ax)

    if return_image:
        return fig, image
    return fig

def plot_channel_mean_differences(data_frame, dates_x, channel_names, title="Temperature Difference from Mean"):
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
        ax.plot(dates_x, diff_frame[column_name], label=column_name)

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
