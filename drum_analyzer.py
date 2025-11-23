# drum_analyzer.py
import os
import argparse
import numpy as np
import madmom
from madmom.audio.signal import Signal
from madmom.features.onsets import (
    CNNOnsetProcessor,
    RNNOnsetProcessor,
    OnsetPeakPickingProcessor,
)
from madmom.processors import SequentialProcessor
from madmom.io.midi import MIDIFile
from audio_separator.separator import Separator
import os
from madmom.audio.signal import Signal

# Default threshold constants
DEFAULT_RMS_THRESHOLD = 0.025
DEFAULT_CNN_THRESHOLD = 0.3

def parse_arguments():
    parser = argparse.ArgumentParser(description="Drum Onset Detection")
    parser.add_argument("input_audio", help="Path to the input audio file, or directory containing labeled  separated drum stems")
    parser.add_argument(
        "--skip_stem_separation",
        action="store_true",
        help="Skip stem separation and assume the input audio is already a drum stem.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Optional output path for results. If not provided, will be based on input path.",
    )
    parser.add_argument(
        "--kick-rms-threshold",
        type=float,
        default=DEFAULT_RMS_THRESHOLD,
        help="Custom RMS threshold for kick onset filtering.",
    )
    parser.add_argument(
        "--snare-rms-threshold",
        type=float,
        default=DEFAULT_RMS_THRESHOLD,
        help="Custom RMS threshold for snare onset filtering.",
    )
    parser.add_argument(
        "--cnn-threshold",
        type=float,
        default=DEFAULT_CNN_THRESHOLD,
        help=f"CNN onset threshold (default: {DEFAULT_CNN_THRESHOLD})",
    )
    args = parser.parse_args()
    return args


def detect_onsets(audio, threshold=0.3):
    """Takes in audio file path or Signal object and returns onset times"""
    onset_processor = SequentialProcessor(
        [
            CNNOnsetProcessor(),
            # RNNOnsetProcessor(), only picking CNN bc it has slightly less false positives
            OnsetPeakPickingProcessor(
                threshold=threshold, fps=100
            ),  # i'm pretty sure model is trained for 100 fps, so don't change
        ]
    )
    return onset_processor(audio)


def writeOnsets(
    onset_times, output_file="onsets.wav", sample_rate=44100, duration=None
):
    """
    Convert an array of onset times (in seconds) to a WAV file.

    Parameters:
    -----------
    onset_times : array-like
        Array of timestamps (in seconds) where onsets occur
    sample_rate : int, optional
        Sample rate of the output WAV file (default: 44100 Hz)
    duration : float, optional
        Total duration of the audio file in samples. If None, it will be
        set to slightly longer than the last onset time.
    output_file : str, optional
        Path to output WAV file (default: 'onsets.wav')

    Returns:
    --------
    numpy.ndarray
        The audio signal (all zeros except at onset positions)
    """
    if duration is None:
        duration = sample_rate * (np.max(onset_times) + 0.5)


    duration = int(duration)
    audio = np.zeros(duration)

    # Set value to 1 for at least the length of 1 frame in a 24 fps video
    frame_length = int(sample_rate / 24)  # samples per video frame

    for onset in onset_times:
        sample_idx = int(onset * sample_rate)

        end_idx = min(sample_idx + frame_length, duration)
        if 0 <= sample_idx < duration:
            audio[sample_idx:end_idx] = 1.0

    madmom.io.audio.write_wave_file(audio, output_file, sample_rate)

    return audio


def process_drums_file(drums_path, output_dir=None):
    """
    Takes a path to a drums stem audio file and separates it into kick, snare, and cymbals.
    Returns: new_kick, snare, cymbals (madmom Signal objects)
    """
    try:
        drum_separator_model = "MDX23C-DrumSep-aufr33-jarredou.ckpt"
        s = Separator(log_level=1, use_directml=True, output_dir=output_dir)
        s.load_model(model_filename=drum_separator_model)
        return s.separate(drums_path)

    except Exception as e:
        print(f"Error during drum separation: {e}")
        return None, None, None


def process_audio_file(input_path, output_dir=None):
    """
    Takes a path to a full mix audio file, separates stems, then separates drums into components.
    Returns: new_kick, snare, cymbals (madmom Signal objects)
    """
    try:
        stems_model = "htdemucs_ft.yaml"
        s = Separator(log_level=1, use_directml=True, output_dir=output_dir)
        s.load_model(model_filename=stems_model)
        files = s.separate(input_path)
        bass, drums, other, vocals = files
        return process_drums_file(drums, output_dir=output_dir)
    except Exception as e:
        print(f"Error during stem separation: {e}")
        return None, None, None


def get_stems_from_directory(input_path):
    drum_files = {
        "hh": None,
        "ride": None,
        "crash": None,
        "toms": None,
        "snare": None,
        "kick": None,
    }
    # Find the first matching file for each drum type
    for filename in os.listdir(input_path):
        lower = filename.lower()
        full_path = os.path.join(input_path, filename)
        if filename.endswith((".wav", ".mp3", ".flac")):
            if "hh" in lower and drum_files["hh"] is None:
                drum_files["hh"] = full_path
            elif "ride" in lower and drum_files["ride"] is None:
                drum_files["ride"] = full_path
            elif "crash" in lower and drum_files["crash"] is None:
                drum_files["crash"] = full_path
            elif "toms" in lower and drum_files["toms"] is None:
                drum_files["toms"] = full_path
            elif (
                "snare" in lower
                and "onset" not in lower
                and drum_files["snare"] is None
            ):
                drum_files["snare"] = full_path
            elif (
                "kick" in lower and "onset" not in lower and drum_files["kick"] is None
            ):
                drum_files["kick"] = full_path

    # print(f"Drum files found: {drum_files}")
    drum_list = ["kick", "snare", "toms", "hh", "ride", "crash"]

    return [drum_files[drum] for drum in drum_list]

def compute_rms_at_onsets(audio, onset_times, sample_rate=44100, window_size=0.05):
    """
    Compute RMS around each onset time.
    window_size: seconds before and after onset to include in RMS calculation (total window = 2*window_size)
    Returns: list of RMS values, one per onset
    """
    rms_values = []
    half_window = int(window_size * sample_rate)
    for onset in onset_times:
        center = int(onset * sample_rate)
        start = max(center - half_window, 0)
        end = min(center + half_window, len(audio))
        window = audio[start:end]

        rms = np.mean(window**2) ** 0.5
        rms_values.append(rms)
    return rms_values

def filter_onsets_by_rms(onset_times, rms_values, threshold):
    """
    Filter out onsets where the RMS is below the threshold.
    Returns: filtered onset_times
    """
    return [onset for onset, rms in zip(onset_times, rms_values) if rms >= threshold]

def detect_filtered_onsets(audio, nn_threshold=0.3, rms_threshold=0.025):
    # Normalize audio to max absolute value for consistent thresholding
    audio = audio / np.max(np.abs(audio))
    """
    Detect onsets and filter them based on RMS.
    Returns: filtered onset times
    """
    onset_times = detect_onsets(audio, nn_threshold)
    rms_values = compute_rms_at_onsets(audio, onset_times)

    return filter_onsets_by_rms(onset_times, rms_values, rms_threshold)

def onsets_to_csv(onsets, output_path, onset_seconds_length=1/24):
    """CSV is formatted for unreal engine 5 timeline curves"""
    csv_rows = []
    for time in onsets:
        csv_rows.append(str(time - onset_seconds_length) + ',0')
        csv_rows.append(str(time) + ',1')
        csv_rows.append(str(time + onset_seconds_length) + ',0')
    with open(output_path, 'w') as file:
        file.write('Time,Value\n')
        file.write('\n'.join(csv_rows))
  

def midi_to_onsets(filename):
    midi = MIDIFile(filename)
     

def process_paths(input_path, output_path=None, skip_stem_separation=False, cnn_threshold=DEFAULT_CNN_THRESHOLD, kick_rms_threshold=DEFAULT_RMS_THRESHOLD, snare_rms_threshold=DEFAULT_RMS_THRESHOLD):
    print(f"Input path: {input_path}")
    print(f"Skip stem separation: {skip_stem_separation}")
    print(f"CNN threshold: {cnn_threshold}")
    print(f"Kick RMS threshold: {kick_rms_threshold}")
    print(f"Snare RMS threshold: {snare_rms_threshold}")

    if not output_path:
        if os.path.isfile(input_path):
            base, extension = os.path.splitext(input_path)
            output_path = base
        else:
            output_path = input_path
    print(f"Output path: {output_path}")

    if not os.path.exists(output_path):
        os.mkdir(output_path)

    if os.path.isfile(input_path):
        if skip_stem_separation:
            drum_stem_paths = process_drums_file(input_path, output_dir=output_path)
        else:
            drum_stem_paths = process_audio_file(input_path, output_dir=output_path)
    elif os.path.isdir(input_path):
        drum_stem_paths = get_stems_from_directory(input_path)
    else:
        print(f"Error: {input_path} is not a valid file or directory.")
        return
    if output_path and not os.path.isdir(output_path):
        Exception(f"Output path {output_path} is not a valid directory.")

    cymbals_path = os.path.join(output_path, "_cymbals.wav")
    kick_onsets_path = os.path.join(output_path, "_kick_onsets.wav")
    snare_onsets_path = os.path.join(output_path, "_snare_onsets.wav")

    kick_onsets_path_csv = os.path.join(output_path, "_kick_onsets.csv")
    snare_onsets_path_csv = os.path.join(output_path, "_snare_onsets.csv")

    kick, snare, toms, hh, ride, crash = [
        Signal(path, dtype=np.float32) for path in drum_stem_paths
    ]
    new_kick = kick + toms
    cymbals = hh + ride + crash

    madmom.io.audio.write_wave_file(
        cymbals,
        cymbals_path,
        sample_rate=44100,
    )

    kick_onsets = detect_filtered_onsets(new_kick, nn_threshold=cnn_threshold, rms_threshold=kick_rms_threshold)
    snare_onsets = detect_filtered_onsets(snare, nn_threshold=cnn_threshold, rms_threshold=snare_rms_threshold)


    onsets_to_csv(kick_onsets, kick_onsets_path_csv)
    onsets_to_csv(snare_onsets, snare_onsets_path_csv)

    writeOnsets(kick_onsets, kick_onsets_path, duration=cymbals.num_samples)
    writeOnsets(snare_onsets, snare_onsets_path, duration=cymbals.num_samples)

    return new_kick, snare, kick_onsets, snare_onsets

def main():
    args = parse_arguments()
    process_paths(
        args.input_audio,
        args.output_path,
        args.skip_stem_separation,
        cnn_threshold=args.cnn_threshold,
        kick_rms_threshold=args.kick_rms_threshold,
        snare_rms_threshold=args.snare_rms_threshold,
    )

if __name__ == "__main__":
    main()
    print("completed")
