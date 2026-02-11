# -*- coding: utf-8 -*-
"""
Created on Sun Mar 16 00:25:26 2025

@author: ianhe
"""

import pyxdf
import numpy as np
import mne
import os
import pandas as pd
from mne.preprocessing import ICA
from mne.decoding import CSP
from scipy.signal import welch

os.chdir("C:/Users/ianhe/Documents/MOSS/MOSS-Signal-Processing-2025/Grip strength")

def parse_timestamps(file_path, skip_events=0):
    """
    Parse timestamps and markers from an XDF file, skipping the first `skip_events` events.

    Args:
        file_path (str): Path to the XDF file.
        skip_events (int): Number of events to skip at the beginning of the file.

    Returns:
        list: List of (start_time, end_time, label) tuples.
    """
    streams, _ = pyxdf.load_xdf(file_path)

    # Find the "Protocol_Markers" stream
    markers_stream = None
    for stream in streams:
        if stream['info']['name'][0] == "Protocol_Markers":
            markers_stream = stream
            break

    if markers_stream is None:
        raise ValueError("No 'Protocol_Markers' stream found in the XDF file.")

    # Extract timestamps and markers
    timestamps = markers_stream['time_stamps']
    markers = markers_stream['time_series']

    # Skip the first `skip_events` events
    timestamps = timestamps[skip_events:]
    markers = markers[skip_events:]

    # Organize timestamps into (start_time, end_time, label) format
    parsed_timestamps = []
    for i in range(0, len(markers) - 1, 2):  # Process pairs of start/end events
        start_time = timestamps[i]  # Already in seconds
        end_time = timestamps[i + 1]  # Already in seconds
        label = markers[i][0]  # Event label (e.g., "Squeeze Start")
        parsed_timestamps.append((start_time, end_time, label))

    return parsed_timestamps

def load_eeg_data(file_path):
    """
    Load EEG data and its time axis from an XDF file.
    """
    streams, _ = pyxdf.load_xdf(file_path)

    # Find the EEG stream
    eeg_stream = None
    for stream in streams:
        if 'EEG' in stream['info']['name'][0]:  # Adjust this condition based on your XDF file
            eeg_stream = stream
            break

    if eeg_stream is None:
        raise ValueError("No EEG stream found in the XDF file.")

    # Extract EEG data, time stamps, and sampling rate
    eeg_data = eeg_stream['time_series'].T  # Shape: (n_channels, n_samples)
    eeg_timestamps = eeg_stream['time_stamps']  # Time axis of the EEG data (absolute time values)
    sfreq = float(eeg_stream['info']['nominal_srate'][0])  # Sampling rate

    return eeg_data, eeg_timestamps, sfreq

def find_indices_for_timestamps(protocol_timestamps, eeg_timestamps):
    """
    Find the indices in the EEG data that correspond to the Protocol_Markers timestamps.
    """
    indices = []
    for start_time, end_time, label in protocol_timestamps:
        # Find the closest sample indices in the EEG data
        start_index = np.argmin(np.abs(eeg_timestamps - start_time))
        end_index = np.argmin(np.abs(eeg_timestamps - end_time))
        indices.append((start_index, end_index, label))
    return indices

def filter_epochs(epochs, sfreq, l_freq=1, h_freq=100):
    """
    Apply bandpass and notch filters to a list of epochs.

    Args:
        epochs (list): List of (epoch_data, label) tuples, where epoch_data is a numpy array of shape (n_channels, n_samples).
        sfreq (float): Sampling rate of the EEG data (in Hz).

    Returns:
        list: List of (filtered_epoch, label) tuples, where filtered_epoch is a numpy array of shape (n_channels, n_samples).
    """
    filtered_epochs = []

    for epoch_data, label in epochs:
        # Convert input data to float64 if it's not already
        if epoch_data.dtype != np.float64:
            epoch_data = epoch_data.astype(np.float64)

        # Step 1: Apply a bandpass filter (1–100 Hz)
        epoch_filtered = mne.filter.filter_data(
            epoch_data, 
            sfreq=sfreq, 
            l_freq=l_freq,  # Lower cutoff frequency (1 Hz)
            h_freq=h_freq,  # Upper cutoff frequency (100 Hz)
            method='fir',  # Finite impulse response filter
            fir_window='hamming'  # Hamming window for the FIR filter
        )

        # Step 2: Apply a notch filter (60 Hz)
        epoch_filtered = mne.filter.notch_filter(
            epoch_filtered, 
            Fs=sfreq, 
            freqs=60,  # Frequency to notch out (60 Hz)
            method='fir',  # Finite impulse response filter
            fir_window='hamming'  # Hamming window for the FIR filter
        )

        # Store the filtered epoch and its label
        filtered_epochs.append((epoch_filtered, label))

    return filtered_epochs

def separate_into_epochs(eeg_data, indices):
    """
    Separate each event into its own epoch, remove "rest" epochs, and skip epochs shorter than 2000 indices.

    Args:
        eeg_data (np.ndarray): EEG data (shape: n_channels x n_samples).
        indices (list): List of (start_index, end_index, label) tuples.

    Returns:
        list: List of (epoch, label) tuples, where epoch is a numpy array of shape (n_channels, n_samples).
    """
    epochs = []

    for start_index, end_index, label in indices:
        
        if not label or label.strip() == "":
            print("Warning: Empty label for epoch. Skipping this epoch.")
            continue
        
        # Ensure indices are within bounds
        if start_index < 0 or end_index > eeg_data.shape[1]:
            print(f"Warning: Indices out of bounds for {label}. Skipping this epoch.")
            continue

        # Skip epochs shorter than 2000 indices
        if end_index - start_index < 2000:
            print(f"Warning: Epoch for {label} is shorter than 2000 indices. Skipping this epoch.")
            continue

        # Extract the epoch
        epoch_data = eeg_data[:, start_index:end_index]

        # Store the epoch and its label
        epochs.append((epoch_data, label))

    # Remove "rest" epochs
    epochs = [epoch for epoch in epochs if "Rest" not in epoch[1]]

    return epochs

def ica_remove_artifacts(epochs, sfreq, n_components=None):
    """
    Apply ICA to remove blink artifacts from a list of epochs.

    Args:
        epochs (list): List of (epoch_data, label) tuples, where epoch_data is a numpy array of shape (n_channels, n_samples).
        sfreq (float): Sampling rate of the EEG data (in Hz).
        n_components (int, optional): Number of components for ICA. If None, uses the number of channels.

    Returns:
        list: List of (cleaned_epoch, label) tuples, where cleaned_epoch is a numpy array of shape (n_channels, n_samples).
    """
    cleaned_epochs = []

    for epoch_data, label in epochs:
        # Convert input data to float64 if it's not already
        if epoch_data.dtype != np.float64:
            epoch_data = epoch_data.astype(np.float64)

        # Get the number of channels
        n_channels = epoch_data.shape[0]

        # Set the number of ICA components
        if n_components is None:
            n_components = n_channels

        # Create an MNE Raw object
        info = mne.create_info(ch_names=[f"EEG{i}" for i in range(n_channels)], sfreq=sfreq, ch_types="eeg")
        raw = mne.io.RawArray(epoch_data, info)

        # Fit ICA
        ica = ICA(n_components=n_components, method='fastica', random_state=42)
        ica.fit(raw)

        # Detect blink artifacts (EOG components)
        corrs = np.abs(ica.get_components()).mean(axis=1)  # Average component magnitude
        threshold = np.percentile(corrs, 90)  # Select top 10% highest magnitude
        eog_indices = np.where(corrs > threshold)[0].tolist() 
        ica.exclude = eog_indices

        # Apply ICA to remove artifacts
        cleaned_raw = raw.copy()
        ica.apply(cleaned_raw)
        cleaned_data = cleaned_raw.get_data()

        # Store the cleaned epoch and its label
        cleaned_epochs.append((cleaned_data, label))

    return cleaned_epochs

def compute_band_powers(epochs, sfreq, freq_bands=None):
    """
    Compute band powers for each epoch.

    Args:
        epochs (list): List of (epoch_data, label) tuples, where epoch_data is a numpy array of shape 
        (n_channels, n_samples).
        sfreq (float): Sampling rate of the EEG data (in Hz).
        freq_bands (dict, optional): Dictionary of frequency bands to compute power for. 
                                     

    Returns:
        list: List of (band_power, label) tuples, where band_power is a dictionary 
        of band powers for each frequency band.
    """
    # Define default frequency bands if not provided
    if freq_bands is None:
        freq_bands = {
        "delta": (0.5, 4),
        "theta": (4, 8),
        "alpha": (8, 12),
        "beta": (12, 30),
        "gamma": (30, 100)
        }

    band_powers = []

    for epoch_data, label in epochs:
        # Compute Power Spectral Density (PSD) using Welch's method
        freqs, psd = welch(epoch_data, fs=sfreq, nperseg=256, noverlap=128)

        # Compute band powers for each frequency band
        band_power = {}
        for band, (fmin, fmax) in freq_bands.items():
            # Find frequencies within the band
            band_idx = np.logical_and(freqs >= fmin, freqs <= fmax)
            # Average power within the band
            band_power[band] = np.mean(psd[:, band_idx], axis=1)

        # Store the band powers and label
        band_powers.append((band_power, label))

    return band_powers

def compute_csp_log_variance(data, n_components=2):
    """
    Compute log-variance features for each epoch using CSP.

    Parameters:
        data (list of tuples): List of tuples, where each tuple contains:
            - An array of shape (n_channels, n_samples) representing an epoch.
            - A label for the epoch.
        n_components (int): Number of CSP components to use.

    Returns:
        X_csp (numpy array): Log-variance features for each epoch, shape (n_epochs, n_components).
        labels (numpy array): Labels for each epoch, shape (n_epochs,).
    """
 
    # Check if all epochs have the same shape
    shapes = [epoch.shape for epoch, label in data]
    if len(set(shapes)) > 1:
        print("Warning: Epochs have inconsistent shapes. Trimming to the smallest length.")
        # Find the minimum number of samples across all epochs
        min_samples = min(epoch.shape[1] for epoch, label in data)
        # Trim all epochs to the same length
        data = [(epoch[:, :min_samples], label) for epoch, label in data]

    # Separate epochs and labels
    epochs = np.array([epoch for epoch, label in data], dtype=np.float64)  # Shape (n_epochs, n_channels, n_samples)
    labels = np.array([label for epoch, label in data])  # Shape (n_epochs,)

    # Transpose epochs to match MNE's expected format (n_epochs, n_channels, n_samples)
    
    # Check for NaN or inf values
    if np.isnan(epochs).any() or np.isinf(epochs).any():
        raise ValueError("Input data contains NaN or inf values. Please clean the data.")

    # Check for zero variance
    if np.any(np.std(epochs, axis=-1) == 0):
        raise ValueError("Input data contains channels or epochs with zero variance. Please remove or fix them.")

    # Normalize the EEG data
    epochs_normalized = (epochs - np.mean(epochs, axis=-1, keepdims=True)) / np.std(epochs, axis=-1, keepdims=True)


    # Initialize CSP
    csp = CSP(n_components=n_components, log=True, norm_trace=False, transform_into='average_power', reg=0.01)

    # Fit CSP to the data and transform it
    X_csp = csp.fit_transform(epochs_normalized, labels)  # Shape (n_epochs, n_components)

    return X_csp, labels

def compute_average_band_powers(band_power_results):
    """
    Compute the average band power across channels for each epoch.

    Args:
        band_power_results (list): List of tuples, where each tuple contains:
            - A dictionary with keys as frequency band names and values as arrays of shape (n_channels,).
            - A label for the epoch.

    Returns:
        list: List of tuples, where each tuple contains:
            - A dictionary with keys as frequency band names and values as the average band power across channels.
            - The epoch label.
    """
    averaged_results = []

    for band_power_dict, label in band_power_results:
        # Compute the average band power across channels for each frequency band
        averaged_band_power = {band: np.mean(power) for band, power in band_power_dict.items()}
        
        # Append the result as a tuple (averaged_band_power, label)
        averaged_results.append((averaged_band_power, label))

    return averaged_results

def create_feature_dataset(band_power_results, gamma_logs, beta_logs):
    """
    Create a feature dataset from band power results, CSP log variances, and labels.

    Args:
        band_power_results (list): List of (band_power, label) tuples, where band_power is a dictionary
                                   with keys 'beta' and 'gamma', and label is a string.
        gamma_logs (np.ndarray): Array of gamma log variances (shape: n_epochs x 2).
        beta_logs (np.ndarray): Array of beta log variances (shape: n_epochs x 2).

    Returns:
        pd.DataFrame: DataFrame containing the following columns:
                      - beta_power: Beta band power.
                      - gamma_power: Gamma band power.
                      - gamma log_var 1: First gamma log variance component.
                      - gamma log_var 2: Second gamma log variance component.
                      - beta log_var 1: First beta log variance component.
                      - beta log_var 2: Second beta log variance component.
                      - imagined_trial: Binary column indicating imagined (1) or actual (0) trial.
                      - strength_level: Strength level (Min, 50%, Max, or Unknown).
    """
    # Initialize lists to store the data
    beta_powers = []
    gamma_powers = []
    strength_levels = []
    imagined_trials = []

    # Iterate over the results
    for band_power, label in band_power_results:
        # Extract beta and gamma powers
        beta_powers.append(band_power['beta'])
        gamma_powers.append(band_power['gamma'])
        
        # Parse the label
        parts = label.split()
        
        # Extract strength level
        if 'Min' in parts:
            strength_level = 'Min'
        elif '50%' in parts:
            strength_level = '50%'
        elif 'Max' in parts:
            strength_level = 'Max'
        else:
            strength_level = 'Unknown'  # Handle unexpected cases
        
        # Extract imagined/actual trial
        if 'Actual' in parts:
            imagined_trial = 0
        elif 'Imagined' in parts:
            imagined_trial = 1
        else:
            imagined_trial = -1  # Handle unexpected cases
        
        # Append to lists
        strength_levels.append(strength_level)
        imagined_trials.append(imagined_trial)

    # Create a DataFrame
    feature_dataset = pd.DataFrame({
        'beta_power': beta_powers,
        'gamma_power': gamma_powers,
        'gamma log_var 1': gamma_logs[:, 0],
        'gamma log_var 2': gamma_logs[:, 1],
        'beta log_var 1': beta_logs[:, 0],
        'beta log_var 2': beta_logs[:, 1],
        'imagined_trial': imagined_trials,
        'strength_level': strength_levels,
    })

    return feature_dataset
    

# List of XDF files
xdf_files = ["ashley eeg.xdf", "jessica eeg.xdf", "tarini eeg.xdf"]

# Dictionary to store results for each file
results_all_files = {}

# Loop through each file
for file_path in xdf_files:
    print(f"Processing file: {file_path}")
    
    # Step 1: Parse timestamps
    if file_path == "jessica eeg.xdf":
        # Skip the first 13 events for Jessica's file
        parsed_timestamps = parse_timestamps(file_path, skip_events=13)
    else:
        # Do not skip any events for other files
        parsed_timestamps = parse_timestamps(file_path)
    
    # Step 2: Load EEG data
    eeg_data, eeg_timestamps, sfreq = load_eeg_data(file_path)
    
    # Step 3: Convert Protocol_Markers timestamps to Unix time
    start_time_unix = eeg_timestamps[0] - parsed_timestamps[0][0]
    parsed_timestamps_unix = [
        (start_time + start_time_unix, end_time + start_time_unix, label)
        for start_time, end_time, label in parsed_timestamps
    ]
    
    # Step 4: Find indices corresponding to Protocol_Markers timestamps
    indices = find_indices_for_timestamps(parsed_timestamps_unix, eeg_timestamps)
    
    # Step 5: Separate events into epochs and remove "rest" epochs
    epochs = separate_into_epochs(eeg_data, indices)
    
    # Step 6: Apply filters to the epochs
    filtered_epochs = filter_epochs(epochs, sfreq)
    
    # Step 7: Apply ICA to remove blink artifacts
    cleaned_epochs = ica_remove_artifacts(filtered_epochs, sfreq)
    
    # Step 8: Compute band powers for each cleaned epoch
    band_powers = compute_band_powers(cleaned_epochs, sfreq)
    avg_band_pow = compute_average_band_powers(band_powers)
    
    # Step 9: Compute CSP log variances for gamma and beta bands
    gamma_epochs = filter_epochs(epochs, sfreq, l_freq=30, h_freq=100)
    gamma_logs, _ = compute_csp_log_variance(gamma_epochs)
    
    beta_epochs = filter_epochs(epochs, sfreq, l_freq=12, h_freq=30)
    beta_logs, _ = compute_csp_log_variance(beta_epochs)
    
    # Step 10: Store results for this file
    results_all_files[file_path] = {
        'avg_band_pow': avg_band_pow,
        'gamma_logs': gamma_logs,
        'beta_logs': beta_logs,
    }
    
feature_datasets = {}
for file_path, results in results_all_files.items():
    feature_datasets[file_path] = create_feature_dataset(
        results['avg_band_pow'],
        results['gamma_logs'],
        results['beta_logs']
    )

combined_featuresets = pd.concat([feature_datasets['ashley eeg.xdf'], feature_datasets['jessica eeg.xdf'],
                                  feature_datasets['tarini eeg.xdf']], axis=0, ignore_index=True)

combined_featuresets.to_csv('Combined Datasets.csv', index = False)
