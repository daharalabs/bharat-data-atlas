"""Refuse a study whose runs cannot be compared (spec Verification).

    python -m bda.proxy.check_study experiments

A study is one folder of committed run summaries, ``<root>/<study>/runs/*.json``; a summary is a run's
``run_manifest.json``. The runs of a study must share the platform, the precision, the torch minor version, the
tokenizer, the train and eval shard sets and the tokens a step (``STEP_TOKENS``). A summary that does not say one of
them is an error too. The command exits non-zero on any error. It reads committed summaries only, never ``data/``.
"""
import argparse
import json
from pathlib import Path

KEYS = ("platform", "precision", "torch", "tokenizer_sha256", "train_shard_set_sha256", "eval_shard_set_sha256",
        "step_tokens")


def _value(manifest: dict, key: str):
    value = manifest.get(key)
    if key == "torch" and value is not None:
        return ".".join(str(value).split("+")[0].split(".")[:2])  # "2.16.0+cu126" is torch 2.16
    return value


def check_study(manifests: list[dict]) -> list[str]:
    """The errors of one study's run summaries; an empty list if the runs can be compared."""
    errors = []
    for key in KEYS:
        name = "torch minor version" if key == "torch" else "step_tokens (STEP_TOKENS)" if key == "step_tokens" else key
        runs: dict = {}
        for manifest in manifests:
            run = f"{manifest.get('arm')} seed {manifest.get('seed')}"
            if (value := _value(manifest, key)) is None:
                errors.append(f"{run}: its summary has no {name}")
            else:
                runs.setdefault(value, []).append(run)
        if len(runs) > 1:
            errors.append(f"study mixes {name}: " + "; ".join(f"{v} ({', '.join(r)})" for v, r in runs.items()))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bda.proxy.check_study", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="folder of the studies (experiments)")
    root = parser.parse_args(argv).root
    if not root.is_dir():
        parser.error(f"{root}: no such folder")
    studies: dict[str, list[Path]] = {}
    for path in sorted(root.glob("*/runs/*.json")):
        studies.setdefault(path.parts[-3], []).append(path)
    errors = 0
    for study, paths in studies.items():
        manifests, found = [], []
        for path in paths:
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(manifest, dict):
                    raise TypeError("not a JSON object")
                manifests.append(manifest)
            except (ValueError, TypeError) as error:
                found.append(f"{path.name}: not a run summary ({error})")
        for error in found + check_study(manifests):
            print(f"{study}: {error}")
            errors += 1
    total = sum(len(paths) for paths in studies.values())
    print(f"check_study: {total} run summaries in {len(studies)} studies, {errors} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
