"""Process pool defaults.

On Windows, worker processes are spawned and each re-imports MidiTok (~6 s); measured on an
8-core machine, 8 workers were ~2x slower than one process. On Linux (Colab) workers are forked
and cheap, so all cores are used there.
"""

from __future__ import annotations

import os


def default_workers() -> int:
    if os.name == "nt":
        return 1
    return os.cpu_count() or 1
