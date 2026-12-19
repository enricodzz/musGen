"""Command line entry points for local runs.

    python -m musgen.cli extract   --zip maestro-v3.0.0.zip --out data
    python -m musgen.cli download  --out data
    python -m musgen.cli audit     --data data/maestro-v3.0.0 --out artifacts/audit
    python -m musgen.cli roundtrip --data data/maestro-v3.0.0 --config configs/tokenizer/tsd_v1.json --split validation
    python -m musgen.cli cache     --data data/maestro-v3.0.0 --config configs/tokenizer/tsd_v1.json --out artifacts/cache
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="musgen")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("extract", help="extract MIDI + metadata from a MAESTRO zip (full or MIDI-only)")
    a.add_argument("--zip", required=True)
    a.add_argument("--out", default="data")

    a = sub.add_parser("download", help="download the MIDI-only zip (56 MB), verify SHA256, extract")
    a.add_argument("--out", default="data")

    for name in ("audit", "roundtrip", "cache"):
        a = sub.add_parser(name)
        a.add_argument("--data", required=True, help="dataset root (folder with maestro-v3.0.0.csv)")
        a.add_argument("--workers", type=int, default=None)
        if name in ("roundtrip", "cache"):
            a.add_argument("--config", required=True)
        if name == "roundtrip":
            a.add_argument("--split", default="validation")
            a.add_argument("--limit", type=int, default=None)
        a.add_argument("--out", default=f"artifacts/{name}")

    args = p.parse_args(argv)

    if args.cmd == "extract":
        from .data.maestro import extract_midi
        print(extract_midi(args.zip, args.out))
        return 0
    if args.cmd == "download":
        from .data.maestro import download, extract_midi
        zip_path = download(Path(args.out) / "maestro-v3.0.0-midi.zip")
        print(extract_midi(zip_path, args.out))
        return 0

    from .data.maestro import load_metadata
    df = load_metadata(args.data)
    out = Path(args.out)

    if args.cmd == "audit":
        from .data.audit import audit_dataset, format_report
        per_file, summary = audit_dataset(df["path"], workers=args.workers or 1)
        out.mkdir(parents=True, exist_ok=True)
        per_file.to_csv(out / "audit_per_file.csv", index=False)
        _write_json(summary, out / "audit_summary.json")
        print(format_report(summary))
    elif args.cmd == "roundtrip":
        from .tokenization.roundtrip import roundtrip_dataset
        from .tokenization.tokenizer import load_config
        cfg = load_config(args.config)
        paths = df.loc[df["split"] == args.split, "path"].tolist()[: args.limit]
        per_file, summary = roundtrip_dataset(paths, cfg, workers=args.workers)
        out.mkdir(parents=True, exist_ok=True)
        per_file.to_csv(out / f"roundtrip_{cfg['name']}_{args.split}.csv", index=False)
        _write_json(summary, out / f"roundtrip_{cfg['name']}_{args.split}.json")
        print(json.dumps(summary, indent=2))
    elif args.cmd == "cache":
        from .tokenization.cache import build_cache
        from .tokenization.tokenizer import load_config
        summary = build_cache(df, load_config(args.config), out, workers=args.workers)
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
