import math

import numpy as np
import pandas as pd

def rolling_mean(data, window_size):
    return pd.Series(data).rolling(window=window_size, min_periods=1, center=True).mean().to_numpy()

def histogram_layout(num_channels):
    n_cols = min(4, max(1, num_channels))
    n_rows = max(1, math.ceil(num_channels / n_cols))
    return n_rows, n_cols

def get_probe_index_by_NR_CH(probe_nr, probe_ch, probes_df):
    matching_probes = probes_df[(probes_df['nr_num'] == probe_nr) & (probes_df['ch_num'] == probe_ch)]
    if not matching_probes.empty:
        return matching_probes.index[0]
    else:
        return None

def get_channel_names_by_arm_code(arm_code, probes_df):
    matching_probes = probes_df[probes_df['arm_code'] == arm_code]
    return [f"(NR-{row.nr_num})TH-CH0{row.ch_num}" for row in matching_probes.itertuples()]

def get_probe_index_by_fullname(probe_name, probes_df):
    matching_probes = probes_df[probes_df['arm_code'] + probes_df['loc_code'].astype(str) == probe_name]
    if not matching_probes.empty:
        return matching_probes.index[0]
    else:
        return None

def get_probe_index_by_name(probe_arm_code, probe_loc_code, probes_df):
    return get_probe_index_by_fullname(probe_arm_code + probe_loc_code, probes_df)

def get_probe_name_by_index(probe_index, probes_df):
    if probe_index in probes_df.index:
        probe = probes_df.loc[probe_index]
        return f"{probe['arm_code']}", f"{probe['loc_code']}"
    else:
        return None

def get_probe_fullname_by_index(probe_index, probes_df):
    if probe_index in probes_df.index:
        probe = probes_df.loc[probe_index]
        return f"{probe['arm_code']}{probe['loc_code']}"
    else:
        return None

# ---- Labels for plots. Everything comes from probes.csv, so nothing about the setup is written in the code ----

def get_probe_by_channel(channel_name, probes_df):
    """The row of probes.csv for a logger channel such as '(NR-1)TH-CH01', or None if it is not listed."""
    if probes_df is None:
        return None
    for _, probe in probes_df.iterrows():
        if f"(NR-{probe['nr_num']})TH-CH0{probe['ch_num']}" == channel_name:
            return probe
    return None

def get_arm_name(arm_code, probes_df):
    """Readable arm name from the optional 'arm_name' column of probes.csv; without it, the code itself (e.g. 'EO')."""
    if probes_df is not None and "arm_name" in probes_df.columns:
        names = probes_df.loc[probes_df["arm_code"] == arm_code, "arm_name"].dropna()
        if len(names) > 0:
            return str(names.iloc[0])
    return arm_code

def get_probe_label(channel_name, probes_df, height_unit="in"):
    """Legend text for a channel: arm and height, e.g. 'EO, 80 in'. A channel missing from probes.csv keeps its logger name;
    a probe with no height in probes.csv (such as the outside air) shows only its arm name."""
    probe = get_probe_by_channel(channel_name, probes_df)
    if probe is None:
        return channel_name
    if pd.isna(probe['Z']):
        return get_arm_name(probe['arm_code'], probes_df)
    return f"{get_arm_name(probe['arm_code'], probes_df)}, {probe['Z']:g} {height_unit}"

def sort_by_height(channel_names, probes_df):
    """Channel names from the highest probe to the lowest; channels missing from probes.csv go last."""
    def height(channel_name):
        probe = get_probe_by_channel(channel_name, probes_df)
        return -np.inf if probe is None or pd.isna(probe['Z']) else float(probe['Z'])
    return sorted(channel_names, key=height, reverse=True)
