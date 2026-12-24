"""Render MIDI to audio for listening, with the FluidSynth command line tool.

symusic 0.6.0 ships a synthesizer, but its ``render()`` fails ("Unable to convert function
return value"), so we use FluidSynth, which also handles the sustain pedal (CC64) correctly.
In Colab: ``!apt-get -qq install -y fluidsynth fluid-soundfont-gm``.

The General MIDI piano of FluidR3_GM sounds thin. ``download_soundfont`` fetches MuseScore
General (MIT license, S. Christian Collins, based on FluidR3), whose piano sounds fuller;
``soundfont_works`` checks that FluidSynth can play it (SF3 needs Ogg Vorbis support).
For a listening test ``render_audio`` also evens out the loudness, so that no sample wins just
by being louder, and writes MP3 if ffmpeg is there.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import urllib.request
import wave
from pathlib import Path

import numpy as np

DEFAULT_SOUNDFONT = "/usr/share/sounds/sf2/FluidR3_GM.sf2"  # from the Debian/Ubuntu package fluid-soundfont-gm
MUSESCORE_GENERAL = {
    "url": "https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf3",
    "sha256": "5b85b6c2c61d10b2b91cddd41efcce7b25cd31c8271d511c73afafbef20b6fa3",
}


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


def download_soundfont(dest: str | Path, url: str = MUSESCORE_GENERAL["url"],
                       sha256: str | None = MUSESCORE_GENERAL["sha256"]) -> Path:
    """Download a SoundFont once (checked against ``sha256``) and return its path."""
    from .data.maestro import file_hash

    dest = Path(dest)
    if dest.exists() and (sha256 is None or file_hash(dest) == sha256):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(url, part)
    if sha256 is not None and file_hash(part) != sha256:
        part.unlink()
        raise ValueError(f"checksum of {url} does not match; the file on the server may have changed")
    part.replace(dest)
    return dest


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """16-bit PCM WAV as float samples in [-1, 1], shape (frames, channels), and the sample rate."""
    with wave.open(str(path), "rb") as f:
        if f.getsampwidth() != 2:
            raise ValueError("only 16-bit WAV files are supported")
        data = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
        return data.reshape(-1, f.getnchannels()).astype(np.float32) / 32768.0, f.getframerate()


def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int) -> Path:
    samples = np.asarray(samples, dtype=np.float32)
    samples = samples.reshape(len(samples), -1)
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(samples.shape[1])
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(pcm.tobytes())
    return Path(path)


def normalize_wav(path: str | Path, target_dbfs: float = -20.0, peak_dbfs: float = -1.0) -> float:
    """Scale a WAV file to an RMS level of ``target_dbfs`` without peaks above ``peak_dbfs``.

    Returns the applied gain in dB (0 for a silent file).
    """
    samples, rate = read_wav(path)
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if samples.size else 0.0
    peak = float(np.abs(samples).max()) if samples.size else 0.0
    if rms < 1e-6:
        return 0.0
    gain = min(10 ** (target_dbfs / 20) / rms, 10 ** (peak_dbfs / 20) / peak)
    write_wav(path, samples * gain, rate)
    return float(20 * np.log10(gain))


def to_mp3(wav_path: str | Path, mp3_path: str | Path, quality: int = 4) -> Path:
    """Convert to MP3 with ffmpeg (VBR, ``quality`` 0 = best .. 9); without ffmpeg the WAV is copied."""
    exe = shutil.which("ffmpeg")
    mp3_path = Path(mp3_path)
    if exe is None:
        target = mp3_path.with_suffix(".wav")
        shutil.copyfile(wav_path, target)
        return target
    subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(wav_path), "-codec:a", "libmp3lame",
                    "-qscale:a", str(quality), str(mp3_path)], check=True, capture_output=True)
    return mp3_path


def cut_audio(path: str | Path, start_s: float, out_path: str | Path, fade_s: float = 0.03) -> Path | None:
    """Everything from ``start_s`` on, with a short fade-in against a click. A WAV source gives a
    WAV, an MP3 source an MP3 (needs ffmpeg; without it None). Returns the file written."""
    path, out_path = Path(path), Path(out_path)
    if path.suffix.lower() == ".wav":
        samples, rate = read_wav(path)
        part = samples[int(round(start_s * rate)):].copy()
        ramp = min(len(part), int(fade_s * rate))
        part[:ramp] *= np.linspace(0.0, 1.0, ramp, dtype=np.float32)[:, None]
        return write_wav(out_path.with_suffix(".wav"), part, rate)
    exe = shutil.which("ffmpeg")
    if exe is None:
        return None
    out_path = out_path.with_suffix(path.suffix)
    subprocess.run([exe, "-y", "-loglevel", "error", "-ss", f"{start_s:.3f}", "-i", str(path), "-af",
                    f"afade=t=in:st=0:d={fade_s}", "-codec:a", "libmp3lame", "-qscale:a", "4", str(out_path)],
                   check=True, capture_output=True)
    return out_path


def render_audio(midi_path: str | Path, out_path: str | Path, soundfont: str | Path = DEFAULT_SOUNDFONT,
                 normalize: bool = True, mp3: bool = True, gain: float = 0.5) -> Path:
    """MIDI -> WAV (FluidSynth) -> equal loudness -> MP3 (if ffmpeg is there). Returns the file written.

    The low synthesizer ``gain`` keeps loud chords from clipping; the normalisation makes up for it.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        wav = render_wav(midi_path, Path(tmp) / "audio.wav", soundfont, gain=gain)
        if normalize:
            normalize_wav(wav)
        if mp3:
            return to_mp3(wav, out_path.with_suffix(".mp3"))
        return Path(shutil.copyfile(wav, out_path.with_suffix(".wav")))


def soundfont_works(soundfont: str | Path) -> bool:
    """Render a short test chord with ``soundfont`` and check that it is audible."""
    from symusic import Note, Score, Tempo, Track

    if not Path(soundfont).exists():
        return False
    score = Score(480)
    score.tempos.append(Tempo(0, qpm=120))
    track = Track(name="piano", program=0, is_drum=False)
    for pitch in (60, 64, 67):
        track.notes.append(Note(0, 480, pitch, 90))
    score.tracks.append(track)
    with tempfile.TemporaryDirectory() as tmp:
        midi = Path(tmp) / "test.mid"
        score.dump_midi(str(midi))
        try:
            samples, _ = read_wav(render_wav(midi, Path(tmp) / "test.wav", soundfont))
        except (subprocess.CalledProcessError, ValueError, OSError):
            return False
    return samples.size > 0 and float(np.sqrt(np.mean(samples ** 2))) > 1e-3
