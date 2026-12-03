"""Command-line interface: `modelpassport scan <folder>`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .bom import build_bom
from .inspect import human_count, inspect_folder
from .policy import evaluate, load_policy
from .report import render_markdown

EXIT_OK, EXIT_POLICY_FAILED, EXIT_ERROR = 0, 1, 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="modelpassport",
        description="Give every AI model a passport: provenance, licenses, safety checks and evidence.",
    )
    parser.add_argument("--version", action="version", version=f"modelpassport {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="scan a local model folder and write its passport")
    scan.add_argument("folder", help="path to a model or adapter folder")
    scan.add_argument("--manifest", help="training manifest JSON (default: <folder>/training_manifest.json)")
    scan.add_argument("--policy", help="policy YAML (default: built-in policy)")
    scan.add_argument("--out-dir", default="passport-out", help="where to write outputs (default: passport-out)")
    scan.add_argument("--format", choices=["json", "md", "both"], default="both", help="outputs to write")
    scan.add_argument(
        "--fail-on",
        choices=["error", "warning", "never"],
        default="error",
        help="exit 1 when findings at this level fail (default: error)",
    )
    return parser


def run_scan(args: argparse.Namespace) -> int:
    try:
        inspection = inspect_folder(args.folder, manifest_path=args.manifest)
        policy = load_policy(args.policy)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    result = evaluate(inspection, policy)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    if args.format in {"json", "both"}:
        path = out_dir / "passport.cdx.json"
        path.write_text(json.dumps(build_bom(inspection, result), indent=2) + "\n", encoding="utf-8")
        written.append(path)
    if args.format in {"md", "both"}:
        path = out_dir / "passport.md"
        path.write_text(render_markdown(inspection, result), encoding="utf-8")
        written.append(path)

    print(f"modelpassport {__version__}: {inspection.name}")
    print(
        f"  files: {len(inspection.files)}  parameters: {human_count(inspection.weights.parameter_count)}"
        f"  unsafe files: {len(inspection.unsafe_files)}"
    )
    for f in result.findings:
        marker = {"pass": "ok  ", "fail": "FAIL", "warn": "warn", "skip": "skip"}[f.status]
        print(f"  [{marker}] {f.rule}: {f.message}")
    for path in written:
        print(f"  wrote {path}")

    if args.fail_on == "never":
        return EXIT_OK
    if not result.passed:
        print("policy: FAILED", file=sys.stderr)
        return EXIT_POLICY_FAILED
    if args.fail_on == "warning" and result.has_warnings:
        print("policy: FAILED (warnings treated as failures)", file=sys.stderr)
        return EXIT_POLICY_FAILED
    print("policy: PASSED")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "scan":
        return run_scan(args)
    parser.print_help()
    return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
