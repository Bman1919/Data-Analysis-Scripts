import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


# Reading probes.csv file
def read_probes_csv(filename):
    if not Path(filename).is_file():
        raise ValueError(f"Probes CSV file '{filename}' does not exist")
    if not filename.lower().endswith(".csv"):
        raise ValueError(f"Probes CSV file '{filename}' is not a CSV file")

    probes_df = pd.read_csv(filename)

    probes_df.columns = probes_df.columns.str.strip()  # Strip whitespace from column names
    return probes_df

# Keyence CSV file reading functions
def read_keyence(args, start_time=None, end_time=None):
    if not args.database:
        raise ValueError("Database path is not provided")
    if not Path(args.database).is_dir():
        return read_keyence_csv(args, args.database, start_time=start_time, end_time=end_time)
    return read_keyence_dir(args, start_time=start_time, end_time=end_time)


def read_keyence_dir(args, start_time=None, end_time=None):
    data_files = list(Path(args.database).glob("*.csv"))
    if not data_files:
        raise ValueError("No CSV files found in the database directory")

    data_out, time_array_out, dates_x_out, signal_columns_out = pd.DataFrame(), pd.Series([], dtype=float), np.array([],dtype='datetime64[us]'), pd.Series([], dtype=str)
    for file in tqdm(data_files, desc="Reading data files"):
        data, time_array, dates_x, _ = read_keyence_csv(args, file, start_time=start_time, end_time=end_time)
        if data is None or time_array is None or dates_x is None:
            # if args.verbose:
            #     print(f"Skipping file '{file}' as it contains no data in the specified date range")
            continue  # Skip files with no data in the specified date range
        data_out = pd.concat([data_out, data], ignore_index=True)
        time_array_out = pd.concat([time_array_out, time_array], ignore_index=True)
        dates_x_out = np.append(dates_x_out, dates_x)

    sorted_idx = time_array_out.argsort()

    time_array_out = time_array_out[sorted_idx]
    data_out = data_out.iloc[sorted_idx]
    dates_x_out = dates_x_out[sorted_idx]

    signal_columns_out = data_out.columns[2:]  # Assuming the first two columns are Date and Time

    return data_out, np.array(time_array_out), np.array(dates_x_out), signal_columns_out

def read_keyence_csv(args, filename, start_time=None, end_time=None):
    skip_rows = None
    data_end = None
    column_names = None

    start_acquisition_time = None
    end_acquisition_time = None
    sample_count = None
    sample_rate = None
    start_index = None

    # TODO: Fix implementation of the dates arguments to filter data based on the provided date range. Currently, it is not implemented correctly.

    with open(filename, "r", encoding="utf-8", errors="ignore") as handle:
        for i, line in enumerate(handle):
            if line.startswith("Time of Starting Acq.,"):
                start_acquisition_time = line.split(",")[1].strip()
                start_acquisition_time = np.datetime64(datetime.strptime(start_acquisition_time, "%m/%d/%Y %H:%M:%S"), "us")
            elif line.startswith("Sampling Rate,"):
                # Second element contains the sampling rate with a unit attached (e.g., "100ms"), and it can be any arbitrary metric unit. We will extract the numeric part and convert it to microseconds.
                sample_rate_str = line.split(",")[1].strip()
                sample_rate_value = float("".join(filter(str.isdigit, sample_rate_str)))
                sample_rate_unit = "".join(filter(str.isalpha, sample_rate_str)).lower()
                if sample_rate_unit == "ms":
                    sample_rate = sample_rate_value * 1000  # Convert milliseconds to microseconds
                elif sample_rate_unit == "s":
                    sample_rate = sample_rate_value * 1_000_000  # Convert seconds to microseconds
                else:
                    raise ValueError(f"Unsupported sample rate unit: {sample_rate_unit}")
            elif line.startswith("Data amount,"):
                sample_count = int(line.split(",")[1].strip())
            elif line.startswith("#EndHeader,"):
                header_fields = next(csv.reader([line]))
                column_names = ["Date", "Time (µs)", *header_fields[2:]]
                skip_rows = i + 1
            elif skip_rows is not None:
                line = line.split(",")[0].strip()
                start_acquisition_time = np.datetime64(datetime.strptime(line.split(",")[0].strip(), "%m/%d/%Y %H:%M:%S"), "us")
                break  # Stop reading after the data section

    end_acquisition_time = start_acquisition_time + np.timedelta64(int(sample_count * sample_rate), "us") if start_acquisition_time is not None else None
    start_index = (start_time.astype("datetime64[us]") - start_acquisition_time.astype("datetime64[us]")).astype(int) // sample_rate if start_acquisition_time is not None and start_time is not None else 0
    end_index = (end_time.astype("datetime64[us]") - start_acquisition_time.astype("datetime64[us]")).astype(int) // sample_rate if end_time is not None else start_index + int(sample_count)

    # if args.verbose:
    #     print(f"Reading Keyence CSV file: {filename}")
    #     print(f"Start acquisition time: {start_acquisition_time}")
    #     print(f"End acquisition time: {end_acquisition_time}")
    #     print(f"Sample rate (µs): {sample_rate}")
    #     print(f"Sample count: {sample_count}")
    #     print(f"Column names: {column_names}")
    #     print(f"Start index: {start_index}")
    #     print(f"End index: {end_index}")
    #     print(f"Start time: {start_time}")
    #     print(f"End time: {end_time}")

    if ((start_index > sample_count) and (end_index > sample_count)) or (start_index < 0 and end_index < 0):
        return None, None, None, None  # No data in the specified range

    start_index = max(0, start_index)
    end_index = min(sample_count, end_index)

    if skip_rows is None or column_names is None:
        raise ValueError("Could not find the measurement section in the CSV file")

    data = pd.read_csv(
        filename,
        encoding="cp1252",
        skiprows=int(skip_rows) + int(start_index),
        nrows=int(end_index) - int(start_index),
        header=None,
        names=column_names,
    )
    data.columns = data.columns.str.strip()

    date_format = "%m/%d/%Y %H:%M:%S"
    time_array = data["Time (µs)"] + data["Date"].apply(
        lambda value: datetime.strptime(value, date_format).timestamp() * 1e6
    )
    dates_x = np.array(time_array).astype("datetime64[us]")
    signal_columns = data.columns[2:]

    bad_values = [1372.0,-32768.0]
    min_possible = args.lower_temp_bound
    max_possible = args.upper_temp_bound

    for column_name in signal_columns:
        data[column_name] = pd.to_numeric(data[column_name], errors="coerce")
        data[column_name] = data[column_name].apply(lambda x: np.nan if x in bad_values or x < min_possible or x > max_possible else x)
    return data, time_array, dates_x, signal_columns
