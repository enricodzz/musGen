"""CLaMP 2 embeddings of all MIDI files in a folder, for the Fréchet Music Distance (FMD).

Runs as a stand-alone script with the Python of a separate environment that has the package
``frechet-music-distance`` installed. That package needs ``transformers``, which clashes with
the ``tokenizers`` pin of musgen, so this file must not import musgen.

Usage: python clamp2_embed.py <midi_folder> <out.npz>
Writes ``embeddings`` (files x 768) and ``files`` (sorted file names).
"""

import sys
from pathlib import Path

import numpy as np


def main() -> None:
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".mid", ".midi"))
    if not files:
        sys.exit(f"no MIDI files in {folder}")
    from frechet_music_distance.models import CLaMP2Extractor

    extractor = CLaMP2Extractor(verbose=False)
    embeddings = np.concatenate([extractor.extract_feature(p) for p in files])
    np.savez(out, embeddings=embeddings, files=np.array([p.name for p in files]))
    print(f"{len(files)} files -> {out}")


if __name__ == "__main__":
    main()
