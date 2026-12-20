"""Command line entry points for local runs.

    python -m musgen.cli extract   --zip maestro-v3.0.0.zip --out data
    python -m musgen.cli download  --out data
    python -m musgen.cli audit     --data data/maestro-v3.0.0 --out artifacts/audit
    python -m musgen.cli roundtrip --data data/maestro-v3.0.0 --config configs/tokenizer/tsd_v1.json --split validation
    python -m musgen.cli cache     --data data/maestro-v3.0.0 --config configs/tokenizer/tsd_v1.json --out artifacts/cache
    python -m musgen.cli pianocore --config configs/data/pianocore_v1.json --maestro data/maestro-v3.0.0
    python -m musgen.cli train     --config configs/train/smoke.json --cache artifacts/cache/tsd_v1
    python -m musgen.cli generate  --checkpoint artifacts/runs/smoke/best.pt --out sample.mid --composer chopin
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _pianocore(args) -> int:
    from .data import pianocore as pc
    from .data.maestro import CSV_NAME

    cfg = pc.load_config(args.config)
    data = Path(args.data)
    selection, matches = pc.build_selection(data, Path(args.maestro) / CSV_NAME, cfg)
    report = data / cfg["name"]
    report.mkdir(parents=True, exist_ok=True)
    selection.drop(columns=["composer_name"]).to_csv(report / "selection.csv", index=False)
    matches.to_csv(report / "heldout_matches.csv", index=False)
    hours = (selection.groupby("split")["performance_duration"].sum() / 3600).round(1).to_dict()
    print(json.dumps({"selection": {s: {"performances": int((selection["split"] == s).sum()),
                                        "works": int(selection.loc[selection["split"] == s, "work"].nunique()),
                                        "hours": hours[s]} for s in hours},
                      "excluded_works": int(matches["work"].nunique()), "report": str(report)}, indent=2))
    steps = {s for s in args.steps.split(",") if s}
    if not steps & {"extract", "cache"}:
        return 0
    paths = pc.extract(pc.download(pc.ZIP_NAME, data), selection, data / "midi")
    if "cache" in steps:
        from .tokenization.cache import build_cache
        from .tokenization.tokenizer import load_config
        tok = load_config(args.tokenizer)
        summary = build_cache(pc.cache_table(selection, paths), tok, args.cache, workers=args.workers,
                              splits=("train", "validation"), name=f"{tok['name']}_{cfg['name']}",
                              columns=pc.CACHE_COLUMNS, normalize=True, skip_errors=True)
        print(json.dumps(summary, indent=2))
    return 0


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

    a = sub.add_parser("pianocore", help="PianoCoRe as extra training data: select, extract, tokenize")
    a.add_argument("--config", default="configs/data/pianocore_v1.json")
    a.add_argument("--maestro", default="data/maestro-v3.0.0", help="MAESTRO root, for its held-out works")
    a.add_argument("--data", default="data/pianocore", help="folder for downloads and extracted MIDI")
    a.add_argument("--tokenizer", default="configs/tokenizer/tsd_v1.json")
    a.add_argument("--cache", default="artifacts/cache")
    a.add_argument("--steps", default="extract,cache",
                   help="select (only the selection and its report), extract, cache; comma-separated")
    a.add_argument("--workers", type=int, default=None)

    a = sub.add_parser("train", help="train or resume a model (run folder = <runs>/<config name>)")
    a.add_argument("--config", required=True)
    a.add_argument("--cache", required=True,
                   help="token cache folder, e.g. artifacts/cache/tsd_v1; for configs with 'data' "
                        "the folder that holds the caches, e.g. artifacts/cache")
    a.add_argument("--runs", default="artifacts/runs")
    a.add_argument("--max-minutes", type=float, default=None)
    a.add_argument("--device", default=None)

    a = sub.add_parser("generate", help="generate a MIDI file from a checkpoint")
    a.add_argument("--checkpoint", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--composer")
    a.add_argument("--density", help="0-4 or a level name, e.g. 'hoch'; segment models: a comma list is a curve")
    a.add_argument("--dynamics", help="0-4 or a level name, e.g. 'niedrig'; segment models: a comma list is a curve")
    a.add_argument("--source", default=None, help="recording style for models with a source token (default MAESTRO)")
    a.add_argument("--seconds", type=float, default=30.0)
    a.add_argument("--temperature", type=float, default=1.0)
    a.add_argument("--top-p", type=float, default=0.95)
    a.add_argument("--cfg", type=float, default=1.0, help="classifier-free guidance scale (1 = off)")
    a.add_argument("--seed", type=int, default=None)

    args = p.parse_args(argv)

    if args.cmd == "train":
        from .training.train import load_run_config, train
        cfg = load_run_config(args.config)
        status = train(cfg, args.cache, Path(args.runs) / cfg["name"], max_minutes=args.max_minutes, device=args.device)
        print(json.dumps(status, indent=2))
        return 0
    if args.cmd == "generate":
        from .inference import Generator
        gen = Generator.load(args.checkpoint)

        def level(value):
            if value is None:
                return None
            parts = [int(p) if p.strip().isdigit() else p.strip() for p in value.split(",")]
            return parts if len(parts) > 1 else parts[0]

        condition = {"composer": args.composer, "density": level(args.density), "dynamics": level(args.dynamics)}
        if args.source:
            condition["source"] = args.source
        tokens, score = gen.piece(condition, seconds=args.seconds, temperature=args.temperature,
                                  top_p=args.top_p, cfg_scale=args.cfg, seed=args.seed)
        score.dump_midi(args.out)
        print(json.dumps({"out": args.out, "tokens": len(tokens), **gen.measure(tokens)}, indent=2))
        return 0
    if args.cmd == "extract":
        from .data.maestro import extract_midi
        print(extract_midi(args.zip, args.out))
        return 0
    if args.cmd == "download":
        from .data.maestro import download, extract_midi
        zip_path = download(Path(args.out) / "maestro-v3.0.0-midi.zip")
        print(extract_midi(zip_path, args.out))
        return 0
    if args.cmd == "pianocore":
        return _pianocore(args)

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
