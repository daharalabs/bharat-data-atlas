"""Refuse a study whose runs cannot be compared (spec Verification, ruling R-M3-14).

    python -m bda.proxy.check_study experiments

A study is one folder of committed run summaries, ``<root>/<study>/runs/*.json``; a summary is a run's
``run_manifest.json``.

* **All runs of a study** share the platform, the device name, the precision, the dtype of Muon's Newton-Schulz
  iteration (``ns_dtype``), the torch minor version, the tokenizer, the eval shard set, the tokens a step
  (``STEP_TOKENS``), the model and the training tokens.
* **The runs of one arm** (its seeds) also share the train shard set, the mix file, the schedule, the optimizer
  settings and the gradient clip. Arms may differ in these.
* **Train shard sets that differ** (ruling R-M4-19, 27 Dec 2026). A dataset may gain packs between the runs of one arm
  (E6's control, added after its pilot). Where ``<root>/<study>/results/pools.json`` places every pack of both runs in a
  lane, what the seeds have to share is the sha256 of each pack their mix reads: every pack of a lane with weight above
  0 (``read_packs``). The sampler draws from no other. Where that cannot be told, the whole shard set is compared.
  ``train_shard_set_sha256`` stays in every summary either way.
* **A train shard name** that two summaries both list has the same hash in both. A summary lists every train shard of
  the dataset its run was given, read or not.
* **The branched runs** of a study, of every arm, share the step they branched at, the last step and the step where the
  decay starts.
* **Repeated data** (``max_epochs`` above 1, from the run's mix; a summary that does not say has 1) is for a study that
  declares it: ``<root>/<study>/study.json`` with ``"allow_repeat": true``.
* **A replica** (a summary with ``replica``: one seed trained once more) is not a seed of its arm: it is held to the
  study-wide rules, and to what the runs of one arm share only against its twin, the run of the same arm and seed.

A summary that does not say one of these is an error too. The command exits non-zero on any error. It reads committed
summaries only, never ``data/``.
"""
import argparse
import json
from pathlib import Path

STUDY_KEYS = ("platform", "device_name", "precision", "ns_dtype", "torch", "tokenizer_sha256",
              "eval_shard_set_sha256", "step_tokens", "model", "total_tokens")
ARM_KEYS = ("train_shard_set_sha256", "weights_sha256", "schedule", "optim_config", "grad_clip")
SHARDS = "train_shard_manifests_sha256"  # shard name -> hash
SHARD_SET = "train_shard_set_sha256"  # of every train shard of the dataset the run was given, read or not
NAMES = {"torch": "torch minor version", "step_tokens": "step_tokens (STEP_TOKENS)"}


def _run(manifest: dict) -> str:
    tag = manifest.get("replica")
    return f"{manifest.get('arm')} seed {manifest.get('seed')}" + (f" [{tag}]" if tag else "")


def _value(manifest: dict, key: str) -> str | None:
    """A summary's ``key`` in a form two summaries can be compared and printed in; None if it does not say."""
    value = manifest.get(key)
    if value is None:
        return None
    if key == "torch":
        return ".".join(str(value).split("+")[0].split(".")[:2])  # "2.16.0+cu126" is torch 2.16
    return json.dumps(value, sort_keys=True) if isinstance(value, dict | list) else str(value)


def pack_lanes(pools: dict) -> dict[str, str]:
    """Train pack -> its lane, from a ``pools.json``."""
    return {row["name"]: row["lane"] for row in pools["shards"] if row["split"] == "train"}


def read_packs(manifest: dict, lanes: dict[str, str] | None) -> dict[str, str] | None:
    """Pack -> sha256 of the packs the run's mix reads: those of its dataset in a lane with weight above 0. None if that
    cannot be told: no ``lanes``, a summary without ``lane_weights`` or shard hashes, a pack that ``lanes`` does not
    place, or a lane the mix reads without a pack."""
    shards, weights = manifest.get(SHARDS), manifest.get("lane_weights")
    if not lanes or not shards or not weights or set(shards) - set(lanes):
        return None
    read = {name: sha256 for name, sha256 in shards.items() if weights.get(lanes[name], 0) > 0}
    if {lanes[name] for name in read} != {lane for lane, weight in weights.items() if weight > 0}:
        return None
    return read


def same_packs_read(manifests: list[dict], lanes: dict[str, str] | None) -> bool:
    """Whether every run is known to have read the same packs, each with the same hash."""
    read = [read_packs(manifest, lanes) for manifest in manifests]
    return all(packs is not None and packs == read[0] for packs in read)


def _of_one_arm(manifests: list[dict], who: str, lanes: dict[str, str] | None) -> list[str]:
    keys = tuple(k for k in ARM_KEYS if k != SHARD_SET) if same_packs_read(manifests, lanes) else ARM_KEYS
    return _mixed(manifests, keys, who)


def _mixed(manifests: list[dict], keys: tuple[str, ...], who: str) -> list[str]:
    errors = []
    for key in keys:
        runs: dict[str, list[str]] = {}
        for manifest in manifests:
            if (value := _value(manifest, key)) is not None:
                runs.setdefault(value, []).append(_run(manifest))
        if len(runs) > 1:
            errors.append(f"{who} mixes {NAMES.get(key, key)}: "
                          + "; ".join(f"{value} ({', '.join(found)})" for value, found in runs.items()))
    return errors


def _shards_that_differ(manifests: list[dict]) -> list[str]:
    seen: dict[str, dict[str, list[str]]] = {}
    for manifest in manifests:
        for name, sha256 in (manifest.get(SHARDS) or {}).items():
            seen.setdefault(name, {}).setdefault(sha256, []).append(_run(manifest))
    return [f"train shard {name!r} is not the same in every run that lists it: "
            + "; ".join(f"{sha256} ({', '.join(found)})" for sha256, found in hashes.items())
            for name, hashes in sorted(seen.items()) if len(hashes) > 1]


def branch_schedule_errors(manifests: list[dict]) -> list[str]:
    """The branched runs of a study that are not on the schedule of the others (a control run with another
    ``--decay-start`` is no control): each error names the runs off the most common value. Replicas are not counted."""
    runs = [m for m in manifests if m.get("branch") and not m.get("replica")]
    errors = []
    for key in ("branch_parent_step", "total_steps", "decay_start"):
        found: dict = {}
        for manifest in runs:
            source = manifest if key == "branch_parent_step" else manifest.get("schedule") or {}
            found.setdefault(source.get(key), []).append(_run(manifest))
        errors += [f"{run}: its summary has no {key}" for run in found.pop(None, [])]
        if len(found) < 2:
            continue
        most = max(map(len, found.values()))
        common = [value for value, names in found.items() if len(names) == most]
        differ = "; ".join(f"{value} ({', '.join(names)})" for value, names in found.items() if common != [value])
        rest = f"the other branched runs have {common[0]}" if len(common) == 1 else "no value is the most common"
        errors.append(f"branched runs differ in {key}: {differ}; {rest}")
    return errors


def check_study(manifests: list[dict], *, allow_repeat: bool = False,
                lanes: dict[str, str] | None = None) -> list[str]:
    """The errors of one study's run summaries; an empty list if the runs can be compared. ``allow_repeat``: the study
    declares that its runs may repeat data. ``lanes`` (``pack_lanes``): the lane of each train pack of the study."""
    errors = [f"{_run(manifest)}: its summary has no {NAMES.get(key, key)}"
              for manifest in manifests for key in (*STUDY_KEYS, *ARM_KEYS, SHARDS) if manifest.get(key) is None]
    if not allow_repeat:
        errors += [f"{_run(manifest)}: max_epochs is {manifest['max_epochs']}, so it repeats data, which only a study "
                   f'with "allow_repeat": true in its study.json may'
                   for manifest in manifests if (manifest.get("max_epochs") or 1) > 1]
    errors += _mixed(manifests, STUDY_KEYS, "study")
    arms: dict = {}
    twins: dict = {}
    for manifest in manifests:
        if not manifest.get("replica"):
            arms.setdefault(manifest.get("arm"), []).append(manifest)
            twins[manifest.get("arm"), manifest.get("seed")] = manifest
    for arm, runs in arms.items():
        errors += _of_one_arm(runs, f"arm {arm}", lanes)
    for manifest in manifests:
        if manifest.get("replica") and (twin := twins.get((manifest.get("arm"), manifest.get("seed")))):
            errors += _of_one_arm([twin, manifest], f"replica of {_run(twin)}", lanes)
    return errors + _shards_that_differ(manifests) + branch_schedule_errors(manifests)


def _allows_repeat(study_json: Path) -> bool:
    """Whether the study's ``study.json`` says ``"allow_repeat": true``; a study without the file does not."""
    if not study_json.is_file():
        return False
    declared = json.loads(study_json.read_text(encoding="utf-8"))
    if not isinstance(declared, dict):
        raise TypeError("not a JSON object")
    return declared.get("allow_repeat") is True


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
        allow_repeat = False
        try:
            allow_repeat = _allows_repeat(root / study / "study.json")
        except (ValueError, TypeError) as error:
            found.append(f"study.json: cannot be read ({error})")
        lanes, pools = None, root / study / "results" / "pools.json"
        try:
            if pools.is_file():
                lanes = pack_lanes(json.loads(pools.read_text(encoding="utf-8")))
        except (ValueError, TypeError, KeyError) as error:
            found.append(f"pools.json: cannot be read ({error})")
        for error in found + check_study(manifests, allow_repeat=allow_repeat, lanes=lanes):
            print(f"{study}: {error}")
            errors += 1
    total = sum(len(paths) for paths in studies.values())
    print(f"check_study: {total} run summaries in {len(studies)} studies, {errors} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
