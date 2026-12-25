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
SAMPLE_REQUIRED = frozenset({"config", "split", "text_field", "revision"})
SAMPLE_OPTIONAL = frozenset(
    {"lang_field", "data_files", "lang_configs", "lang_splits", "lang_values", "lang_codes", "fetch", "files",
     "shuffle_buffer"}
)
# How a sample block is read: "sample" (the default) by bda.fetch.sample, the others by bda.fetch.extra. "hplt" and
# "pmindia" come from their own servers, not the Hub: their block holds a data_files URL and needs no hf_id.
HUB_FETCHERS = ("sample", "hf_files")
URL_FETCHERS = ("hplt", "pmindia")
URL_REQUIRED = frozenset({"fetch", "data_files", "lang_codes"})
URL_OPTIONAL = frozenset({"text_field"})
LANG_TEMPLATE = "{lang}"  # in a data_files path: the language, or its lang_codes value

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
    # config, split, text_field, revision; optional lang_field, data_files, lang_configs, lang_splits, lang_values,
    # lang_codes, fetch, files, shuffle_buffer (see the module constants)
    sample: dict | None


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


def hub_sample(source: "Source") -> bool:
    """Whether ``bda.fetch.sample`` can sample the source: it has a sample block of a Hub fetch."""
    return source.sample is not None and source.sample.get("fetch", "sample") in HUB_FETCHERS


def templated(data_files: object) -> bool:
    """Whether a sample's ``data_files`` (a path or a list of them) has the ``{lang}`` template."""
    entries = [data_files] if isinstance(data_files, str) else list(data_files or [])
    return any(LANG_TEMPLATE in str(entry) for entry in entries)


def _path_errors(sample: dict) -> list[str]:
    """The ``{lang}`` template of ``data_files`` and the ``lang_codes`` that fill it."""
    errors = []
    data_files = sample.get("data_files")
    entries = [data_files] if isinstance(data_files, str) else list(data_files or [])
    if any(brace != LANG_TEMPLATE for entry in entries for brace in re.findall(r"\{[^}]*\}", str(entry))):
        errors.append("sample data_files may only be templated with {lang}")
    if sample.get("fetch") in URL_FETCHERS and not templated(data_files):
        errors.append("sample data_files of this fetch needs the {lang} template")
    if "lang_codes" in sample:
        mapping = sample["lang_codes"]
        if not isinstance(mapping, dict) or not all(isinstance(v, str) and v for p in mapping.items() for v in p):
            errors.append("sample lang_codes must map language codes to the source's codes")
        elif not templated(data_files) and sample.get("fetch") not in URL_FETCHERS:  # those are reported above
            errors.append("sample lang_codes needs a {lang} template in data_files")
    return errors


def _sample_errors(source: Source) -> list[str]:
    sample = source.sample
    if sample is None:
        return []
    if not isinstance(sample, dict):
        return ["sample must be null or a mapping"]
    keys = set(sample)
    fetch = sample.get("fetch", "sample")
    if fetch not in HUB_FETCHERS + URL_FETCHERS:
        return [f"sample fetch {fetch!r} is not one of {HUB_FETCHERS + URL_FETCHERS}"]
    hub = fetch in HUB_FETCHERS
    required, optional = (SAMPLE_REQUIRED, SAMPLE_OPTIONAL) if hub else (URL_REQUIRED, URL_OPTIONAL)
    if not (required <= keys <= required | optional):
        return [f"sample keys {sorted(map(str, keys))} must include {sorted(required)}"]
    if source.status not in ("green", "amber"):
        return ["sample is only for green or amber sources"]
    if hub and not source.hf_id:
        return [f"sample fetch {fetch!r} needs an hf_id"]
    errors = []
    for key in ("split", "text_field"):
        if key in sample and (not isinstance(sample[key], str) or not sample[key]):
            errors.append(f"sample {key} must be a non-empty string")
    errors += _path_errors(sample)
    if ("files" in sample) != (fetch == "hf_files"):
        errors.append("sample files goes with fetch hf_files")
    elif fetch == "hf_files" and not (type(sample["files"]) is int and sample["files"] > 0):
        errors.append("sample files must be a positive integer")
    if fetch == "hf_files" and "data_files" not in sample:
        errors.append("sample fetch hf_files needs data_files")
    if "shuffle_buffer" in sample:
        if fetch != "sample":
            errors.append("sample shuffle_buffer goes with fetch sample")
        elif not (type(sample["shuffle_buffer"]) is int and sample["shuffle_buffer"] > 0):
            errors.append("sample shuffle_buffer must be a positive integer")
    if not hub:
        return errors
    # config is null for a dataset without configs
    for key in ("config", "lang_field"):
        if sample.get(key) is not None and not isinstance(sample[key], str):
            errors.append(f"sample {key} must be a string or null")
    revision = sample["revision"]
    if not (isinstance(revision, str) and COMMIT.fullmatch(revision)):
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
