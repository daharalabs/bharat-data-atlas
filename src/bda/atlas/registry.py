"""Load and check the source registry, ``atlas/sources.yaml``.

``python -m bda.atlas.registry --check atlas/sources.yaml``
"""

import argparse
import re
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal

import yaml

GATED = ("no", "auto", "manual")
ORIGINS = ("human", "synthetic", "mixed", "ocr", "translated")
STAGES = ("PT", "MID", "SFT", "PREF", "RL", "EVAL")
STATUSES = ("green", "amber", "red", "hold")
# SPDX ids the atlas uses; anything else must be a LicenseRef-<slug>. A short list catches typos such as "CC-BY".
SPDX_IDS = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "MPL-2.0",
        "ODC-By-1.0",
        "CC0-1.0",
        "CC-BY-4.0",
        "CC-BY-SA-3.0",
        "CC-BY-SA-4.0",
        "CC-BY-NC-4.0",
        "CC-BY-NC-SA-4.0",
    }
)
SAMPLE_REQUIRED = frozenset({"config", "split", "text_field"})
SAMPLE_OPTIONAL = frozenset({"lang_field", "data_files", "lang_configs", "lang_splits", "lang_values", "revision"})

COMMIT = re.compile(r"[0-9a-f]{40}")  # a pinned revision; a branch or tag name can move
_ID = re.compile(r"[a-z0-9][a-z0-9._-]*")
_LICENSE_REF = re.compile(r"LicenseRef-[A-Za-z0-9.-]+")


@dataclass(frozen=True)
class Source:
    id: str
    name: str
    url: str
    hf_id: str | None
    licence: str  # SPDX id or LicenseRef-<slug>
    gated: Literal["no", "auto", "manual"]  # Hugging Face click-through gate
    origin: Literal["human", "synthetic", "mixed", "ocr", "translated"]
    stages: tuple[str, ...]
    status: Literal["green", "amber", "red", "hold"]
    reason: str
    course_ref: str | None
    languages: tuple[str, ...]
    sample: dict | None  # config, split, text_field; optional lang_field, data_files, lang_configs, lang_splits, lang_values, revision


def load_registry(path: Path) -> list[Source]:
    """Read the registry. Raise ``ValueError`` if an entry does not have exactly the fields of ``Source``."""
    entries = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError(f"{path}: expected a list of sources")  # noqa: TRY004 - bad file content
    names = {f.name for f in fields(Source)}
    sources = []
    for number, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: entry {number} is not a mapping")  # noqa: TRY004 - bad file content
        label = entry.get("id", f"entry {number}")
        if set(entry) != names:
            missing, unknown = sorted(names - set(entry)), sorted(set(entry) - names)
            raise ValueError(f"{label}: missing fields {missing}, unknown fields {unknown}")
        for key in ("stages", "languages"):
            if not isinstance(entry[key], list):
                raise ValueError(f"{label}: {key} must be a list")  # noqa: TRY004 - bad file content
        sources.append(Source(**{**entry, "stages": tuple(entry["stages"]), "languages": tuple(entry["languages"])}))
    return sources


def _sample_errors(source: Source) -> list[str]:
    sample = source.sample
    if sample is None:
        return []
    if not isinstance(sample, dict):
        return ["sample must be null or a mapping"]
    keys = set(sample)
    if not (SAMPLE_REQUIRED <= keys <= SAMPLE_REQUIRED | SAMPLE_OPTIONAL):
        return [f"sample keys {sorted(map(str, keys))} must include {sorted(SAMPLE_REQUIRED)}"]
    if not source.hf_id or source.status not in ("green", "amber"):
        return ["sample is only for green or amber sources with an hf_id"]
    errors = []
    for key in ("split", "text_field"):
        if not isinstance(sample[key], str) or not sample[key]:
            errors.append(f"sample {key} must be a non-empty string")
    # config is null for a dataset without configs
    for key in ("config", "lang_field", "revision"):
        if sample.get(key) is not None and not isinstance(sample[key], str):
            errors.append(f"sample {key} must be a string or null")
    revision = sample.get("revision")
    if isinstance(revision, str) and not COMMIT.fullmatch(revision):
        errors.append(f"sample revision {revision!r} is not a 40-hex commit sha")
    if "lang_values" in sample and not sample.get("lang_field"):
        errors.append("sample lang_values needs a lang_field")
    for key, noun in (("lang_configs", "config"), ("lang_splits", "split"), ("lang_values", "field value")):
        if key not in sample:
            continue
        mapping = sample[key]
        if not isinstance(mapping, dict) or not all(isinstance(v, str) and v for pair in mapping.items() for v in pair):
            errors.append(f"sample {key} must map language codes to {noun} names")
        if "data_files" in sample and key != "lang_values":
            errors.append(f"sample cannot have both data_files and {key}")
    return errors


def _errors(source: Source) -> list[str]:
    errors = []
    if not isinstance(source.id, str) or not _ID.fullmatch(source.id):
        errors.append("id must be a lower-case slug (it names the card file)")
    for field, allowed in (("gated", GATED), ("origin", ORIGINS), ("status", STATUSES)):
        value = getattr(source, field)
        if value not in allowed:
            errors.append(f"{field} {value!r} is not one of {allowed}")
    bad_stages = [s for s in source.stages if s not in STAGES]
    if bad_stages:
        errors.append(f"unknown stages {bad_stages}")
    licence = source.licence
    if not isinstance(licence, str) or (licence not in SPDX_IDS and not _LICENSE_REF.fullmatch(licence)):
        errors.append(f"licence {source.licence!r} is neither a known SPDX id nor LicenseRef-<slug>")
    if source.licence == "LicenseRef-unknown" and source.status in ("green", "amber"):
        errors.append(f"status {source.status} needs a known licence; use red or hold")
    if source.status == "red" and any(s != "EVAL" for s in source.stages):
        errors.append("a red source cannot have a training stage")
    if not source.reason:
        errors.append("reason is empty")
    return errors + _sample_errors(source)


def validate(sources: Sequence[Source]) -> list[str]:
    """Return one message per problem, each starting with the source id."""
    errors, seen = [], set()
    for source in sources:
        if str(source.id) in seen:
            errors.append(f"{source.id}: duplicate id")
        seen.add(str(source.id))
        errors.extend(f"{source.id}: {message}" for message in _errors(source))
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the source registry.")
    parser.add_argument("--check", type=Path, required=True, metavar="SOURCES_YAML")
    args = parser.parse_args(argv)
    sources = load_registry(args.check)
    errors = validate(sources)
    for error in errors:
        print(error)
    print(f"{'FAIL' if errors else 'OK'} {len(sources)} sources, {len(errors)} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
