# drum_analyzer.py
import os
import argparse
import numpy as np
import madmom
from madmom.audio.signal import Signal
from madmom.features.onsets import (
    RNNOnsetProcessor,
    OnsetPeakPickingProcessor,
)
from madmom.processors import SequentialProcessor
from audio_separator.separator import Separator


def parse_arguments():
    parser = argparse.ArgumentParser(description="Drum Onset Detection")
    parser.add_argument("input_audio", help="Path to the input audio file")
    parser.add_argument(
        "--skip_stem_separation",
        action="store_true",
        help="Skip stem separation and use the input audio directly",
    )
    args = parser.parse_args()
    return args


def detect_onsets(audio, threshold=0.3):
    """Takes in audio file path or Signal object and returns onset times"""
    rnn_proc = SequentialProcessor(
        [
            RNNOnsetProcessor(),
            OnsetPeakPickingProcessor(
                threshold=threshold, fps=100
            ),  # i'm pretty sure model is trained for 100 fps, so don't change
        ]  # originally 0.3 threshold
    )
    return rnn_proc(audio)


def writeOnsets(
    onset_times, output_file="onsets.wav", sample_rate=44100, duration=1.0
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
        Total duration of the audio file in seconds. If None, it will be
        set to slightly longer than the last onset time.
    output_file : str, optional
        Path to output WAV file (default: 'onsets.wav')

    Returns:
    --------
    numpy.ndarray
        The audio signal (all zeros except at onset positions)
    """
    if len(onset_times) > 0:
        duration = np.max(onset_times) + 0.5

    print(f"Duration: {duration}")
    print(f"Sample rate: {sample_rate}")

    num_samples = int(duration * sample_rate)
    audio = np.zeros(num_samples)

    # Set value to 1 for at least the length of 1 frame in a 24 fps video
    frame_length = int(sample_rate / 24)  # samples per video frame
    
    for onset in onset_times:
        print(f"Onset: {onset}")
        print("onset type:", type(onset))
        sample_idx = int(onset * sample_rate)

        end_idx = min(sample_idx + frame_length, num_samples)
        if 0 <= sample_idx < num_samples:
            audio[sample_idx:end_idx] = 1.0

    madmom.io.audio.write_wave_file(audio, output_file, sample_rate)

    return audio


def process_drums_file(drums_path):
    """
    Takes a path to a drum stem audio file and separates it into kick, snare, and cymbals.
    Returns: new_kick, snare, cymbals (madmom Signal objects)
    """
    try:
        drum_separator_model = "MDX23C-DrumSep-aufr33-jarredou.ckpt"
        s = Separator(log_level=1, use_directml=True)
        s.load_model(model_filename=drum_separator_model)
        output_files = s.separate(drums_path)
        kick, snare, toms, hh, ride, crash = output_files
        cymbals = Signal(hh) + Signal(ride) + Signal(crash)
        new_kick = Signal(kick) + Signal(toms)
        return new_kick, snare, cymbals
    except Exception as e:
        print(f"Error during drum separation: {e}")
        return None, None, None


def process_audio_file(input_path):
    """
    Takes a path to a full mix audio file, separates stems, then separates drums into components.
    Returns: new_kick, snare, cymbals (madmom Signal objects)
    """
    try:
        stems_model = "htdemucs_ft.yaml"
        s = Separator(log_level=1, use_directml=True)
        s.load_model(model_filename=stems_model)
        files = s.separate(input_path)
        bass, drums, other, vocals = files
        return process_drums_file(drums)
    except Exception as e:
        print(f"Error during stem separation: {e}")
        return None, None, None


def get_stems_from_directory(input_path):
    import os
    from madmom.audio.signal import Signal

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
            elif "snare" in lower and drum_files["snare"] is None:
                drum_files["snare"] = full_path
            elif "kick" in lower and drum_files["kick"] is None:
                drum_files["kick"] = full_path


    print(f"Drum files found: {drum_files}")

    signals = {}
    
    for key, paths in drum_files.items():
        if paths:
            signals[key] = Signal(paths)

    print(f"Signals: {signals.keys()}")
    new_kick = signals["kick"] + signals["toms"]

    snare = signals["snare"]

    # cymbals = hh + ride + crash
    cymbals = signals["hh"] + signals["ride"] + signals["crash"]

    return new_kick, snare, cymbals




def compute_rms_at_onsets(audio, onset_times, sample_rate, window_size=0.05):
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
        if len(window) > 0:
            rms = np.sqrt(np.mean(window ** 2))
        else:
            rms = 0.0
        rms_values.append(rms)
    return rms_values


def filter_onsets_by_rms(onset_times, rms_values, threshold):
    """
    Filter out onsets where the RMS is below the threshold.
    Returns: filtered onset_times
    """
    return [onset for onset, rms in zip(onset_times, rms_values) if rms >= threshold]


def main():
    args = parse_arguments()
    input_path = args.input_audio

    print(f"Input path: {input_path}")
    print(f"Skip stem separation: {args.skip_stem_separation}")

    if os.path.isfile(input_path):
        if args.skip_stem_separation:
            new_kick, snare, cymbals = process_drums_file(input_path)
        else:
            new_kick, snare, cymbals = process_audio_file(input_path)
    elif os.path.isdir(input_path):
        new_kick, snare, cymbals = get_stems_from_directory(input_path)
    else:
        print(f"Error: {input_path} is not a valid file or directory.")
        return

    madmom.io.audio.write_wave_file(
        cymbals,
        input_path + "_cymbals.wav",
        
        sample_rate=44100,
    )

    kick_onsets = detect_onsets(new_kick)

    snare_onsets = detect_onsets(snare)

    # print(f"Kick onsets: {kick_onsets}")

    writeOnsets(kick_onsets, input_path + "_kick_onsets.wav")
    writeOnsets(snare_onsets, input_path + "_snare_onsets.wav")


if __name__ == "__main__":
    main()
