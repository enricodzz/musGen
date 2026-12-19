"""Render MIDI to WAV for listening, with the FluidSynth command line tool.

symusic 0.6.0 ships a synthesizer, but its ``render()`` fails ("Unable to convert function
return value"), so we use FluidSynth, which also handles the sustain pedal (CC64) correctly.
In Colab: ``!apt-get -qq install -y fluidsynth fluid-soundfont-gm``.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

DEFAULT_SOUNDFONT = "/usr/share/sounds/sf2/FluidR3_GM.sf2"  # from the Debian/Ubuntu package fluid-soundfont-gm


def render_wav(midi_path: str | Path, wav_path: str | Path, soundfont: str | Path = DEFAULT_SOUNDFONT,
               sample_rate: int = 44100, gain: float = 0.8) -> Path:
    exe = shutil.which("fluidsynth")
    if exe is None:
        raise RuntimeError("fluidsynth not found. In Colab: !apt-get -qq install -y fluidsynth fluid-soundfont-gm")
    if not Path(soundfont).exists():
        raise FileNotFoundError(f"SoundFont not found: {soundfont}")
    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [exe, "-ni", "-g", str(gain), "-r", str(sample_rate), "-F", str(wav_path), str(soundfont), str(midi_path)]
    subprocess.run(cmd, check=True, capture_output=True)
    return wav_path
