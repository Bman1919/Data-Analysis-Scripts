from scipy.optimize import curve_fit
from tqdm import tqdm
from analysis_helpers import *

def fit_newton_cooling(raw_temperature_array,temp_lower_bound=-10,temp_upper_bound=20):
    temperature_values = raw_temperature_array.astype(float)

    mean_window = 10

    rolling_temp = rolling_mean(temperature_values, mean_window)

    window_fit = 10

    T_env = np.zeros(len(rolling_temp))
    for i in tqdm(range(len(rolling_temp))):
        if i < window_fit:
            T_env[i] = np.mean(rolling_temp[:i+1])
        elif i >= len(rolling_temp) - window_fit:
            T_env[i] = np.mean(rolling_temp[i:])
        else:
            Delta_T = temperature_values[i+window_fit] - temperature_values[i-window_fit]
            Delta_Tw = rolling_temp[i+window_fit] - rolling_temp[i-window_fit]
            T = np.mean(temperature_values[i-window_fit:i+window_fit])
            T_w = np.mean(rolling_temp[i-window_fit:i+window_fit])

            if Delta_T - Delta_Tw == 0:
                T_env[i] = T_w
            else:
                T_env[i] = (T_w * Delta_T - T * Delta_Tw) / (Delta_T - Delta_Tw)
                if T_env[i] < temp_lower_bound or T_env[i] > temp_upper_bound:
                    T_env[i] = np.mean(temperature_values[i-window_fit:i+window_fit])


    return T_env


def numeric_columns(data_frame, column_names=None):
    if column_names is None:
        column_names = list(data_frame.columns)
    return [
        column_name
        for column_name in column_names
        if column_name in data_frame.columns and pd.api.types.is_numeric_dtype(data_frame[column_name])
    ]


def compute_channel_mean_differences(data_frame, channel_names):
    numeric = numeric_columns(data_frame, channel_names)
    if len(numeric) < 2:
        return pd.DataFrame(), numeric

    channel_mean = data_frame[numeric].mean(axis=1)
    diff_frame = data_frame[numeric].sub(channel_mean, axis=0)
    diff_frame.columns = [f"{column_name} - Mean" for column_name in numeric]
    return diff_frame, numeric


# ---- Bumps: warm-ups of the outside air, and how much and how late each probe follows them ----
from scipy.signal import find_peaks

def smooth(values, dates_x, minutes):
    """Running mean over a number of minutes (the same for any sampling rate)."""
    series = pd.Series(np.asarray(values, dtype=float), index=pd.DatetimeIndex(dates_x))
    return series.rolling(f"{minutes}min", center=True, min_periods=1).mean().to_numpy()

def find_bumps(outside_values, dates_x, min_rise=2.0, min_hours_apart=12):
    """Times of the outside-temperature peaks that rise at least min_rise °C above the lows around them."""
    smoothed = pd.Series(smooth(outside_values, dates_x, 30)).interpolate(limit_direction="both").to_numpy()
    hours_per_reading = np.median(np.diff(dates_x)) / np.timedelta64(1, "h")
    peaks, _ = find_peaks(smoothed, prominence=min_rise, distance=max(1, int(min_hours_apart / hours_per_reading)))
    return dates_x[peaks]

def measure_bump(data, dates_x, channels, probes_df, start, end, peak_time, min_size=0.05):
    """For each probe between start and end: bump size = highest rise above its value at the start (°C);
    delay = hours from the outside peak to the probe's highest point (only for bumps of at least min_size °C)."""
    in_window = (dates_x >= start) & (dates_x <= end)
    times = dates_x[in_window]
    rows = []
    for channel in channels:
        values = smooth(data[channel].to_numpy()[in_window], times, 10)
        if np.isnan(values).all():
            continue
        change = values - values[np.isfinite(values)][0]
        i = np.nanargmax(change)
        probe = get_probe_by_channel(channel, probes_df)
        rows.append({"channel": channel, "arm": get_arm_name(probe["arm_code"], probes_df),
                     "height_from_bottom": probe["Z"], "distance_from_center": probe.get("R", np.nan),
                     "bump_size_C": round(change[i], 3),
                     "delay_h": round((times[i] - peak_time) / np.timedelta64(1, "h"), 2) if change[i] >= min_size else np.nan})
    return pd.DataFrame(rows)
