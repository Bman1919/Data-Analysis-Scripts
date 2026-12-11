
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

