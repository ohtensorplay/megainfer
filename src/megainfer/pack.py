"""CLI to compile and verify Kern-style self-contained MegaInfer model packages.

Examples::

    python -m megainfer.pack build /path/to/hf-checkpoint
    python -m megainfer.pack verify /path/to/hf-checkpoint
    python -m megainfer.pack show /path/to/hf-checkpoint
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from megainfer.manifest import (
    ManifestError,
    ModelPackageManifest,
    compile_checkpoint_to_manifest,
    verify_manifest_package,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and verify Kern-style MegaInfer model packages."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser(
        "build",
        help="Compile a HuggingFace checkpoint's config.json into manifest.json",
    )
    p_build.add_argument("model_path", help="Checkpoint directory or config.json")
    p_build.add_argument("--output", default=None, help="Output manifest.json path")
    p_build.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
    )

    p_verify = sub.add_parser(
        "verify",
        help="Verify manifest digest, static dataflow, kernel hashes, and weights",
    )
    p_verify.add_argument("package_path", help="Model package directory or manifest.json")
    p_verify.add_argument(
        "--no-weight-check",
        action="store_true",
        help="Skip safetensors header key verification",
    )
    p_verify.add_argument("--json", action="store_true")

    p_show = sub.add_parser("show", help="Print manifest summary")
    p_show.add_argument("package_path", help="Model package directory or manifest.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "build":
            manifest, written = compile_checkpoint_to_manifest(
                args.model_path,
                output_path=args.output,
                dtype=args.dtype,
            )
            print(
                f"Wrote {written} (model_type={manifest.metadata.model_type}, "
                f"digest={manifest.manifest_digest[:16]}, "
                f"weights={len(manifest.weights)}, "
                f"prefill_ops={len(manifest.program('prefill').calls)})"
            )
            return 0
        if args.command == "verify":
            _manifest, report = verify_manifest_package(
                args.package_path,
                check_weights=not args.no_weight_check,
            )
            if args.json:
                print(
                    json.dumps(
                        {
                            "ok": report.ok,
                            "package_dir": report.package_dir,
                            "manifest_digest": report.manifest_digest,
                            "model_type": report.model_type,
                            "architecture": report.architecture,
                            "num_weights": report.num_weights,
                            "num_buffers": report.num_buffers,
                            "num_programs": report.num_programs,
                            "num_kernels_verified": report.num_kernels_verified,
                            "safetensors_checked": report.safetensors_checked,
                        },
                        indent=2,
                    )
                )
            else:
                print(
                    f"OK: {Path(report.package_dir)} "
                    f"[{report.model_type} / {report.architecture}] "
                    f"digest={report.manifest_digest[:16]} "
                    f"weights={report.num_weights} "
                    f"kernels_verified={report.num_kernels_verified} "
                    f"safetensors_checked={report.safetensors_checked}"
                )
            return 0
        if args.command == "show":
            manifest = ModelPackageManifest.load(args.package_path)
            print(manifest.to_json(), end="")
            return 0
    except ManifestError as exc:
        print(f"error: {exc}")
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
