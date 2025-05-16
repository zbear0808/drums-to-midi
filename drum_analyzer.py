# drum_analyzer.py
import argparse
import numpy as np
import madmom
from madmom.audio.signal import Signal
from madmom.features.onsets import (
    RNNOnsetProcessor,
    OnsetPeakPickingProcessor,
)
from madmom.processors import SequentialProcessor
from audio_separator.separator import Separator  # Import the Separator class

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
    onset_times, sample_rate=44100, duration=None, output_file="onsets.wav"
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
    # Determine duration if not provided
    if duration is None:
        if len(onset_times) == 0:
            duration = 1.0  # Default 1 second if no onsets provided
        else:
            duration = max(onset_times) + 0.5  # Add half a second after the last onset

    # Create an array of zeros with the appropriate length
    num_samples = int(duration * sample_rate)
    audio = np.zeros(num_samples)

    # Set samples at onset times to 1.0
    for onset in onset_times:
        sample_idx = int(onset * sample_rate)
        if 0 <= sample_idx < num_samples:
            audio[sample_idx] = 1.0

    madmom.io.audio.write_wave_file(audio, output_file, sample_rate)

    return audio

def process_audio_file(input_path, skip_stem_separation):
    if not skip_stem_separation:
        try:
            drums_model = "htdemucs_ft.yaml"
            drum_separator_model = "MDX23C-DrumSep-aufr33-jarredou.ckpt"

            s = Separator(log_level=1, use_directml=True)
            s.load_model(model_filename=drums_model)
            files = s.separate(input_path)
            bass, drums, other, vocals = files
            s.load_model(model_filename=drum_separator_model)
            output_files = s.separate(drums)
            kick, snare, toms, hh, ride, crash = output_files

            cymbals = Signal(hh) + Signal(ride) + Signal(crash)

            madmom.io.audio.write_wave_file(
                "cymbals.wav",
                cymbals,
                sample_rate=44100,
            )

            # Use kick and toms for onset detection
            try:
                new_kick = Signal(kick) + Signal(toms)
            except Exception as e:
                print(f"Error loading drum stems: {e}")
                return None
            return new_kick

        except Exception as e:
            print(f"Error during stem separation: {e}")
            print("Skipping stem separation and attempting to load the original audio file.")
            try:
                new_kick = Signal(input_path)
                return new_kick
            except Exception as e2:
                print(f"Error loading original audio file: {e2}")
                return None
    else:
        try:
            new_kick = Signal(input_path)
            return new_kick
        except Exception as e:
            print(f"Error loading audio file: {e}")
            return None

def process_directory(input_path):
    import os
    drum_files = {
        "hh": [],
        "ride": [],
        "crash": [],
        "toms": [],
        "snare": [],
        "kick": [],
    }
    for filename in os.listdir(input_path):
        if filename.endswith(".wav") or filename.endswith(".mp3"):
            if "hh" in filename.lower():
                drum_files["hh"].append(os.path.join(input_path, filename))
            elif "ride" in filename.lower():
                drum_files["ride"].append(os.path.join(input_path, filename))
            elif "crash" in filename.lower():
                drum_files["crash"].append(os.path.join(input_path, filename))
            elif "toms" in filename.lower():
                drum_files["toms"].append(os.path.join(input_path, filename))
            elif "snare" in filename.lower():
                drum_files["snare"].append(os.path.join(input_path, filename))
            elif "kick" in filename.lower():
                drum_files["kick"].append(os.path.join(input_path, filename))

    for drum_type, files in drum_files.items():
        for file_path in files:
            try:
                new_kick = Signal(file_path)
                onsets = detect_onsets(new_kick)
                print(f"Onsets for {drum_type} in {file_path}:", onsets)
            except Exception as e:
                print(f"Error processing {file_path}: {e}")

def main():
    args = parse_arguments()
    input_path = args.input_audio
    import os

    if os.path.isfile(input_path):
        new_kick = process_audio_file(input_path, args.skip_stem_separation)
        if new_kick is not None:
            onsets = detect_onsets(new_kick)
            print("Onsets:", onsets)
    elif os.path.isdir(input_path):
        process_directory(input_path)
    else:
        print(f"Error: {input_path} is not a valid file or directory.")

if __name__ == "__main__":
    main()
