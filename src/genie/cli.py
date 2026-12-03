"""
GENIE-Forensics — Command-Line Interface
Provides subcommands for model training, evaluation, media analysis, batch processing, and bundle signing.
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="GENIE unvalidated research prototype")
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("--manifest", required=True)
    training.add_argument("--config", default="configs/research.json")
    training.add_argument("--output", required=True)
    training.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("--manifest", required=True)
    evaluation.add_argument("--checkpoint", required=True)
    evaluation.add_argument("--split", default="test", choices=["train", "val", "test", "holdout"])
    evaluation.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    for name in ("analyze", "batch"):
        command = sub.add_parser(name)
        command.add_argument("--input", required=True)
        command.add_argument("--checkpoint", required=True)
        command.add_argument("--output", default="work")
        command.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
        command.add_argument("--analyst", default="local-research-user")
        command.add_argument("--case", default="research")
    keys = sub.add_parser("keygen")
    keys.add_argument("--keys", required=True)
    signing = sub.add_parser("sign")
    signing.add_argument("--bundle", required=True)
    signing.add_argument("--keys", required=True)
    verification = sub.add_parser("verify")
    verification.add_argument("--bundle", required=True)
    verification.add_argument("--trusted-public-key", required=True)
    audit = sub.add_parser("audit-verify")
    audit.add_argument("--database", default="work/audit.sqlite3")
    gen_stego = sub.add_parser("generate-stego")
    gen_stego.add_argument("--technique", default="gan", choices=["gan", "diffusion"])
    gen_stego.add_argument("--message", default=None)
    gen_stego.add_argument("--size", type=int, default=256)
    gen_stego.add_argument("--output", default="work/generated")
    gen_stego.add_argument("--auto-analyze", action="store_true")
    gen_stego.add_argument("--checkpoint", default="runs/baseline/best.pt")
    imp_stego = sub.add_parser("import-stego")
    imp_stego.add_argument("--input", required=True)
    imp_stego.add_argument("--technique", default="gan", choices=["gan", "diffusion", "unknown"])
    imp_stego.add_argument("--family", default="unknown")
    imp_stego.add_argument("--checkpoint", default="runs/baseline/best.pt")
    imp_stego.add_argument("--output", default="work")
    args = parser.parse_args()
    if args.command == "train":
        from .training import train
        train(args.manifest, args.config, args.output, args.device)
    elif args.command == "evaluate":
        from .training import evaluate
        print(json.dumps(evaluate(args.manifest, args.checkpoint, args.split, args.device), indent=2))
    elif args.command in {"analyze", "batch"}:
        from .inference import analyze
        from .media import IMAGE, AUDIO, VIDEO
        if args.command == "analyze":
            files = [Path(args.input)]
        else:
            files = sorted(path for path in Path(args.input).iterdir() if path.is_file() and path.suffix.lower() in IMAGE | AUDIO | VIDEO)
            if not files:
                parser.error("No supported files found")
        failures = 0
        for path in files:
            try:
                result = analyze(path, args.checkpoint, args.output, args.analyst, args.case, args.device)
                print(json.dumps(result))
            except Exception as error:
                failures += 1
                print(json.dumps({"file": path.name, "error_type": type(error).__name__, "error": str(error)}))
        if failures:
            raise SystemExit(1)
    elif args.command == "keygen":
        from .security import keygen
        keygen(args.keys)
    elif args.command == "sign":
        from .security import sign
        sign(args.bundle, args.keys)
    elif args.command == "verify":
        from .security import verify
        print(json.dumps(verify(args.bundle, args.trusted_public_key)))
    elif args.command == "generate-stego":
        from .stego_generator import generate_stego_pair
        provenance = generate_stego_pair(
            output_dir=args.output,
            technique=args.technique,
            message=args.message,
            size=args.size
        )
        print(json.dumps({"status": "generated", "provenance": provenance}, indent=2))
        if args.auto_analyze:
            from .inference import analyze
            analysis = analyze(provenance["files"]["stego"], args.checkpoint, args.output, case_id=f"cli-gen-{provenance['id']}")
            print(json.dumps({"status": "analyzed", "report": analysis}, indent=2))
    elif args.command == "import-stego":
        from .inference import analyze
        from .common import digest
        imported_path = Path(args.input).resolve()
        if not imported_path.is_file():
            parser.error("Imported file does not exist")
        analysis = analyze(imported_path, args.checkpoint, args.output, case_id=f"cli-imp-{args.technique}")
        analysis["import_metadata"] = {
            "claimed_technique": args.technique,
            "claimed_family": args.family,
            "original_file": str(imported_path),
            "sha256": digest(imported_path)
        }
        print(json.dumps(analysis, indent=2))
    else:
        from .reporting import Audit
        if not Path(args.database).is_file():
            parser.error("Audit database does not exist")
        print(json.dumps(Audit(args.database).verify()))


if __name__ == "__main__":
    main()
