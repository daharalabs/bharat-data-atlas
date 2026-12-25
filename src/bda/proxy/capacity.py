"""Pool capacity: whether a run would wrap a pack, and how large a pool has to be.

    python -m bda.proxy.capacity --mix experiments/B0/mix.yaml --pools experiments/B0/results/pools.json \\
        --tokens 99991552 [--parent-mix <yaml> --parent-steps <n>] [--margin 1.1] [--out <json>]

A pack that has handed out every document starts again (``bda.proxy.mixture``), so a run must not draw more from a pack
than its pool holds, ``max_epochs`` times over (a key of the mix file, 1 unless the run means to repeat data). The draw
is the expected one, E = lane share x tokens x the pack's share in its lane. The sampler holds to it: by deficit
scheduling a pack starts another document only while it has handed out less than E + 1 tokens, because a lane draws one
only while it is below its target. So a pack with a token to spare (E <= ``max_epochs`` x pool - 1) never goes past
``max_epochs``, however long its documents are (each of 2 tokens or more, as ``write_shard`` leaves them).

Two thresholds, in each row of a report:

* ``wraps``: more is drawn than ``max_epochs`` x the pool. Training refuses such a run (``check_run``,
  ``refuse_wrapping``).
* ``short``: ``max_epochs`` x the pool is less than ``SUPPLY_MARGIN`` x the tokens drawn from it (**the supply rule**,
  ``required_pool_tokens``). Pool building and planning require it (``refuse_short``, this command); training only warns
  and records it, so a run whose pool was not built to the margin but does not wrap can be run again.

A branch goes on from its parent's cursors, so what the parent drew counts too (``--parent-mix``, ``--parent-steps``);
both mixes are read against the same ``pools.json``. Exit status 1 if any pool is short.
"""
import argparse
import hashlib
import json
import math
import shlex
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from bda.proxy.mixture import MixtureSampler, MixWeights, PackStream, load_mix

# bda.proxy.train imports check_run from here, so its STEP_TOKENS is imported where it is used

SUPPLY_MARGIN = 1.1  # a pool holds at least this many times what is drawn from it


def required_pool_tokens(drawn: float, margin: float = SUPPLY_MARGIN) -> int:
    """The smallest pool that ``drawn`` tokens may be taken from: the one supply rule."""
    return math.ceil(round(drawn * margin, 3))  # rounded first: 10,000,000 x 1.1 is 11,000,000.000000002


def pack_draws(mix: MixWeights, pool_tokens: dict[str, int], lane_of: dict[str, str], tokens: int) -> dict[str, float]:
    """The expected tokens each pack of ``lane_of`` serves in a run of ``tokens`` of ``mix``: lane share x tokens x the
    pack's share in its lane (its weight in the mix, else its pool's tokens). Refuses what ``MixtureSampler`` refuses."""
    draws = dict.fromkeys(lane_of, 0.0)
    total = math.fsum(mix.lanes.values())
    for lane, weight in mix.lanes.items():
        if weight == 0:
            continue
        names = sorted(pack for pack, of in lane_of.items() if of == lane)
        if not names:
            raise ValueError(f"{mix.path}: lane {lane} has weight {weight} but no train shards")
        if targets := mix.packs.get(lane):
            missing, unlisted = sorted(set(targets) - set(names)), sorted(set(names) - set(targets))
            if missing or unlisted:
                raise ValueError(f"{mix.path}: packs.{lane} of the mix and the shards differ: not in the shards "
                                 f"{missing}, not in the mix {unlisted}")
        else:
            targets = {pack: float(pool_tokens[pack]) for pack in names}
        in_lane = math.fsum(targets[pack] for pack in names)
        for pack in names:
            draws[pack] = weight / total * tokens * (targets[pack] / in_lane)
    return draws


def _train_packs(pools_path: Path) -> tuple[dict[str, int], dict[str, str]]:
    """``(tokens, lane)`` of every train pack of a ``pools.json``, the rows of one name added up; an eval shard may have
    a train pack's name."""
    pool, lane_of = Counter(), {}
    for row in json.loads(Path(pools_path).read_text(encoding="utf-8"))["shards"]:
        if row["split"] != "train":
            continue
        pool[row["name"]] += row["tokens"]
        if lane_of.setdefault(row["name"], row["lane"]) != row["lane"]:
            raise ValueError(f"{pools_path}: pack {row['name']} has shards in two lanes")
    return dict(pool), lane_of


def _rows(pool: dict[str, int], before: dict[str, float], draws: dict[str, float], margin: float,
          max_epochs: int) -> list[dict]:
    rows = []
    for pack, size in pool.items():
        drawn = before[pack] + draws[pack]
        required = required_pool_tokens(drawn / max_epochs, margin)
        rows.append({"pack": pack, "pool_tokens": size, "drawn_before": before[pack], "draw": draws[pack],
                     "fill": drawn / size, "required_tokens": required, "wraps": drawn > max_epochs * size,
                     "short": size < required})
    return sorted(rows, key=lambda row: (-row["fill"], row["pack"]))


def capacity_report(mix_path: Path, pools_path: Path, *, tokens: int, parent: tuple[Path, int] | None = None,
                    margin: float = SUPPLY_MARGIN) -> list[dict]:
    """One row per train pack of ``pools_path`` for a run of ``tokens`` of the mix, the fullest first. ``parent`` is
    ``(mix, steps)`` of the run it is branched from, whose draws the pack has served already (``drawn_before``).
    ``fill`` is all that is drawn over the pool; ``wraps``, ``short`` and ``required_tokens`` (at ``margin``) are those
    of the module, with the ``max_epochs`` of ``mix_path``."""
    from bda.proxy.train import STEP_TOKENS

    pool, lane_of = _train_packs(pools_path)
    before = dict.fromkeys(pool, 0.0)
    if parent is not None:
        before = pack_draws(load_mix(parent[0]), pool, lane_of, parent[1] * STEP_TOKENS)
    mix = load_mix(mix_path)
    return _rows(pool, before, pack_draws(mix, pool, lane_of, tokens), margin, mix.max_epochs)


def _listed(report: list[dict], key: str) -> str:
    return "; ".join(f"{row['pack']}: pool {row['pool_tokens']:,}, needs {row['drawn_before'] + row['draw']:,.0f} "
                     f"(a pool of at least {row['required_tokens']:,})" for row in report if row[key])


def refuse_wrapping(report: list[dict]) -> None:
    """Raise ``ValueError`` naming every pack of ``report`` that would wrap: what training refuses."""
    if found := _listed(report, "wraps"):
        raise ValueError(f"these packs would wrap: {found}")


def refuse_short(report: list[dict]) -> None:
    """Raise ``ValueError`` naming every pack of ``report`` under the supply margin: what pool building and planning
    require."""
    if found := _listed(report, "short"):
        raise ValueError(f"these pools are under the supply margin: {found}")


def served_tokens(stream: PackStream) -> int:
    """The tokens a sampler's pack has handed out up to its cursor: its earlier epochs whole, and this one's documents up
    to its position."""
    lengths = np.concatenate([np.diff(offsets) for offsets in stream.idx])
    lengths = np.where(lengths >= 2, lengths, 0)  # next_doc skips shorter ones
    return int(stream.epoch * lengths.sum() + lengths[stream.perm[:stream.pos]].sum())


def check_run(sampler: MixtureSampler, tokens: int) -> list[dict]:
    """The guard of a run of ``tokens`` from where the packs of ``sampler`` stand: at their start, or at the cursors its
    parent left. Raises ``ValueError`` if a pack it draws from would wrap (go past the mix's ``max_epochs``); returns the
    rows of those that are only short, for the run to record. A run that passes keeps within ``max_epochs`` on every
    pack with a token to spare; a pack filled to within that last token may start one document more (the bound of the
    module). Reads the sampler, changes nothing."""
    pool = {name: stream.token_count for name, stream in sampler.packs.items()}
    lane_of = {name: stream.shards[0].lane for name, stream in sampler.packs.items()}
    before = {name: served_tokens(stream) for name, stream in sampler.packs.items()}
    report = _rows(pool, before, pack_draws(sampler.mix, pool, lane_of, tokens), SUPPLY_MARGIN, sampler.mix.max_epochs)
    drawn = [row for row in report if row["draw"] > 0]
    refuse_wrapping(drawn)
    return [{key: value for key, value in row.items() if key not in ("wraps", "short")} for row in drawn if row["short"]]


def _file(path: Path) -> dict:
    return {"path": str(path), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def _lanes(report: list[dict], lane_of: dict[str, str], margin: float, max_epochs: int) -> dict[str, dict]:
    """The rows of ``report`` added up by lane, the pool and the size the supply rule asks of it."""
    out = {}
    for lane in sorted(set(lane_of.values())):
        rows = [row for row in report if lane_of[row["pack"]] == lane]
        before, draw = (math.fsum(row[key] for row in rows) for key in ("drawn_before", "draw"))
        out[lane] = {"pool_tokens": sum(row["pool_tokens"] for row in rows), "drawn_before": before, "draw": draw,
                     "required_tokens": required_pool_tokens((before + draw) / max_epochs, margin)}
    return out


def main(argv: list[str] | None = None) -> int:
    from bda.proxy.train import STEP_TOKENS

    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(prog="python -m bda.proxy.capacity", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mix", required=True, help="mix yaml of the run")
    p.add_argument("--pools", required=True, help="pools.json of its train shards")
    p.add_argument("--tokens", type=int, required=True, help="training tokens of the run (of a branch: after it)")
    p.add_argument("--parent-mix", help="of a branch: the mix of its parent")
    p.add_argument("--parent-steps", type=int, help=f"of a branch: the step it starts from ({STEP_TOKENS:,} tokens each)")
    p.add_argument("--margin", type=float, default=SUPPLY_MARGIN,
                   help=f"a pool holds at least this many times what is drawn from it (default {SUPPLY_MARGIN})")
    p.add_argument("--out", help="write the report as JSON")
    a = p.parse_args(argv)
    if (a.parent_mix is None) != (a.parent_steps is None):
        p.error("--parent-mix and --parent-steps go together")
    parent = None if a.parent_mix is None else (Path(a.parent_mix), a.parent_steps)
    report = capacity_report(a.mix, a.pools, tokens=a.tokens, parent=parent, margin=a.margin)
    for row in report:
        flag = ", WRAPS" if row["wraps"] else ", SHORT of the supply margin" if row["short"] else ""
        print(f"{row['pack']}: pool {row['pool_tokens']:,}, drawn before {row['drawn_before']:,.0f}, draws "
              f"{row['draw']:,.0f}, fill {row['fill']:.3f}{flag}")
    if a.out:
        pools = json.loads(Path(a.pools).read_text(encoding="utf-8"))
        setup = {"what": "expected tokens each train pack serves, against its pool; no run", "data": _file(a.pools),
                 "tokenizer_sha256": pools.get("setup", {}).get("tokenizer_sha256"), "mix": _file(a.mix),
                 "tokens": a.tokens,
                 "parent": None if parent is None else {**_file(a.parent_mix), "steps": a.parent_steps,
                                                        "step_tokens": STEP_TOKENS},
                 "margin": a.margin, "date": datetime.now(UTC).date().isoformat()}
        record = {"tag": "estimate", "command": f"python -m bda.proxy.capacity {shlex.join(argv)}", "setup": setup,
                  "lanes": _lanes(report, _train_packs(a.pools)[1], a.margin, load_mix(a.mix).max_epochs),
                  "packs": report}
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    try:
        refuse_short(report)
    except ValueError as error:
        print(error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
