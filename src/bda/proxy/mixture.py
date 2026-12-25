# Vendored from ERA V5 lab repo teams/01-data-a/mix/proxy/mixture.py (PR #1046, author Sourav Dhar; co-work Kunal Sinha, Vijay Patil).
# Adapted: lanes, exact lane and pack weights from the mix file; bda-shard-v1 reader; exact quotas; pack cursors and saved state; no doc weights or split csv.
"""The proxy's data sampler: batches whose TOKEN shares per lane follow a mix file, deterministic given the seed.

The mix file (``load_mix``)::

    name: B0
    lanes: {english: 0.55, code: 0.15, math_stem: 0.15, indic: 0.15}   # >= 0, sum 1
    exact_lane: indic                   # optional: this lane holds its share in EVERY batch
    packs:                              # optional: pack weights inside a lane (relative); else by token count
      math_stem: {finemath: 0.5, pes2o: 0.5}
    max_epochs: 1                       # optional: how often a run may go through a pack (``bda.proxy.capacity``)

How a batch is made (rows x seq_len target tokens, e.g. 16 x 1,024 = 16,384):

1. **Pieces.** Every document (its tokens + EOS, as stored) is split into pieces at fixed offsets from its start:
   tokens [0, L), [L, 2L), ... with L = seq_len. The offsets depend only on the document, never on the mix. The first
   piece of a document is preceded by BOS, a later one by the document's previous token. Documents of fewer than 2
   tokens are skipped.
2. **Lanes by quota debt** (all but the exact lane). After step t a lane's cumulative target is share x batch tokens x
   t. The lane takes WHOLE pieces while the tokens it has taken are below that target; the overshoot (less than one
   piece) counts against the next step. So a lane's training context length does not depend on its weight.
3. **The exact lane** gets floor(share x batch x t) - floor(share x batch x (t-1)) tokens of batch t: whole documents
   as segments, the one that does not fit cut at the quota, its tail opening the next batch's quota.
4. **Packs inside a lane** by deficit scheduling: the next document comes from the pack furthest below its share of the
   lane's drawn tokens. Each pack walks its documents in a permutation seeded by (seed, pack, epoch) only, so two mixes
   with one seed see each pack's documents in the same order.
5. **Batch.** The other lanes fill the rest from their taken pieces: repeatedly the lane with the largest delivery debt
   gives its next piece; the picks are shuffled and cut at the size (the cut tail and later picks go back). All pieces,
   the exact lane's too, are put in a seeded random order and laid end to end in rows. Nothing is padded.
6. Inputs are the targets shifted right inside a segment; ``seg`` numbers the segments, and attention is allowed only
   inside one (and causal), so nothing crosses a document boundary.

**Bounds** at every step, with k >= 2 piece lanes (all but the exact one) and pieces of at most L tokens: a lane's
tokens TAKEN are in [target, target + L), and its tokens DELIVERED in (target - (k-1) L, target + L). Proof: rule 2
and delivered <= taken give the upper side; the piece lanes together deliver at least the sum of their targets (rule 3
rounds the exact lane down) and each other lane is less than L over, so no lane is (k-1) L or more under.

**Running out of a pool.** A pack that has handed out every document starts its next epoch, in a new order; the first
time, it warns. ``summary()["pack_epochs"]`` and ``Batch.pack_epochs`` say where each pack is.

**Cursors and state.** A pack cursor is (epoch, position): the next document the pack hands out. ``start_cursors`` lets
a run of another mix (a branch) go on from where a parent run stopped. Documents already drawn but not yet in a batch
are not handed out again (``pending_tokens``). Every ``Batch`` carries ``state``, the sampler's state right after it:
save the state of the last batch that was TRAINED ON (not ``state_dict()``, which runs ahead when batches are
prefetched), and ``load_state_dict`` replays a new sampler to it.
"""
import hashlib
import math
import warnings
import zlib
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
import yaml

from bda.proxy.shards import ShardInfo, open_shard, shard_set_sha256

_MIX_KEYS = {"name", "lanes", "exact_lane", "packs", "max_epochs"}
_STATE_OF_THE_RUN = ("seed", "rows", "seq_len", "mix_sha256", "shard_set_sha256")

Cursors = dict[str, tuple[int, int]]  # pack -> (epoch, position)


# --------------------------------------------------------------------------------------------------- the mix file
@dataclass(frozen=True)
class MixWeights:
    name: str
    lanes: dict[str, float]
    exact_lane: str | None
    packs: dict[str, dict[str, float]]  # lane -> {pack: relative weight}; a lane not here goes by token count
    sha256: str
    path: str
    max_epochs: int = 1  # above 1 the run means to repeat data; the sampler itself does not read it


def _is_weight(value) -> bool:
    return isinstance(value, int | float) and math.isfinite(value) and value >= 0


def load_mix(path: Path) -> MixWeights:
    """Read and check a mix file. Lane weights are >= 0 and sum to 1 within 1e-9; unknown keys are refused."""
    path = Path(path)
    raw = path.read_bytes()
    data = yaml.safe_load(raw.decode("utf-8"))
    if unknown := sorted(set(data) - _MIX_KEYS):
        raise ValueError(f"{path}: unknown key(s) {unknown}")
    lanes = {str(lane): weight for lane, weight in data["lanes"].items()}
    if not all(map(_is_weight, lanes.values())):
        raise ValueError(f"{path}: a lane weight is negative or not a number: {lanes}")
    if abs(math.fsum(lanes.values()) - 1.0) > 1e-9:
        raise ValueError(f"{path}: lane weights sum to {math.fsum(lanes.values())!r}, not 1")
    exact_lane = data.get("exact_lane")
    if exact_lane is not None and exact_lane not in lanes:
        raise ValueError(f"{path}: exact_lane {exact_lane!r} is not one of the lanes")
    packs = {}
    for lane, weights in (data.get("packs") or {}).items():
        weights = weights or {}
        if (lane not in lanes or not all(map(_is_weight, weights.values()))
                or (weights and math.fsum(weights.values()) <= 0)):
            raise ValueError(f"{path}: packs.{lane} must be a lane of this mix, with weights >= 0 and not all 0")
        packs[lane] = {str(pack): float(weight) for pack, weight in weights.items()}
    max_epochs = data.get("max_epochs", 1)
    if type(max_epochs) is not int or max_epochs < 1:  # not isinstance: True is an int
        raise ValueError(f"{path}: max_epochs {max_epochs!r} is not a whole number of 1 or more")
    return MixWeights(data.get("name", path.stem), {lane: float(w) for lane, w in lanes.items()}, exact_lane, packs,
                      hashlib.sha256(raw).hexdigest(), str(path), max_epochs)


# ------------------------------------------------------------------------------------------------------ one pack
class PackStream:
    """The documents of one pack (all its shards), walked in seeded permutations, one epoch after another."""

    def __init__(self, pack_id: str, shards: Sequence[ShardInfo], seed: int, eos_id: int):
        self.pack_id, self.seed, self.eos = pack_id, seed, int(eos_id)
        self.shards = sorted(shards, key=lambda s: s.stem.name)
        opened = [open_shard(s) for s in self.shards]
        self.tokens = [tokens for tokens, _ in opened]
        self.idx = [offsets for _, offsets in opened]
        self.cum = np.concatenate([[0], np.cumsum([s.doc_count for s in self.shards], dtype=np.int64)])
        self.n_docs = int(self.cum[-1])
        self.token_count = sum(s.token_count for s in self.shards)
        if not any((np.diff(offsets) >= 2).any() for offsets in self.idx):
            raise ValueError(f"pack {pack_id}: no document of 2 or more tokens")
        self.tokens_served = 0
        self._warned = False  # of its first wrap
        self.seek(0, 0)

    def seek(self, epoch: int, pos: int) -> None:
        """Go to position ``pos`` of the permutation of epoch ``epoch``."""
        if epoch < 0 or not 0 <= pos <= self.n_docs:
            raise ValueError(f"pack {self.pack_id}: no cursor ({epoch}, {pos}) in {self.n_docs} documents")
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, zlib.crc32(self.pack_id.encode()), epoch]))
        self.epoch, self.pos, self.perm = epoch, pos, rng.permutation(self.n_docs)

    def cursor(self) -> tuple[int, int]:
        return self.epoch, self.pos

    def next_doc(self) -> np.ndarray:
        """Tokens (a uint16 view, EOS last) of the next document of at least 2 tokens."""
        while True:
            if self.pos >= self.n_docs:
                self.seek(self.epoch + 1, 0)
                if not self._warned:
                    self._warned = True
                    warnings.warn(f"pack {self.pack_id}: all {self.n_docs} documents handed out; starting epoch "
                                  f"{self.epoch}, so documents repeat", RuntimeWarning, stacklevel=2)
            g = int(self.perm[self.pos])
            self.pos += 1
            s = int(np.searchsorted(self.cum, g, side="right")) - 1
            j = g - int(self.cum[s])
            a, b = int(self.idx[s][j]), int(self.idx[s][j + 1])
            if b - a >= 2:
                doc = self.tokens[s][a:b]
                if doc[-1] != self.eos:
                    raise ValueError(f"pack {self.pack_id}: a document ends with id {doc[-1]}, not eos {self.eos}")
                self.tokens_served += b - a
                return doc


@dataclass
class Piece:
    """One piece of a document: ``tokens`` are targets, ``prev`` is the first input token (BOS for a document's first
    piece, else the document's previous token)."""
    tokens: np.ndarray
    prev: int
    pack: str
    lane: str


def split_into_pieces(doc: np.ndarray, piece_len: int, bos_id: int, pack: str, lane: str) -> list[Piece]:
    """Cut a document at fixed offsets 0, L, 2L, ... from its start. Depends on the document only."""
    return [Piece(doc[a:a + piece_len], bos_id if a == 0 else int(doc[a - 1]), pack, lane)
            for a in range(0, len(doc), piece_len)]


class LaneStream:
    """Draws whole pieces from the packs of one lane: packs by deficit scheduling (pack token shares follow
    ``targets``), pieces by quota debt (``take_until``)."""

    def __init__(self, lane: str, packs: Mapping[str, PackStream], targets: Mapping[str, float], bos_id: int,
                 piece_len: int):
        self.lane, self.packs, self.bos, self.piece_len = lane, packs, bos_id, piece_len
        self.names = sorted(packs)
        total = sum(targets[k] for k in self.names)
        self.target = np.array([targets[k] / total for k in self.names])
        self.drawn = np.zeros(len(self.names))  # tokens of the documents drawn, per pack
        self.queue: deque[Piece] = deque()  # the remaining pieces of the document being served
        self.ready: deque[Piece] = deque()  # pieces taken by the quota rule and not delivered to a batch yet
        self.taken = 0  # cumulative tokens taken as pieces (the quota debt rule counts these)
        self.delivered = 0  # cumulative tokens delivered to batches

    def _draw_doc(self) -> tuple[np.ndarray, str]:
        deficit = self.target * (self.drawn.sum() + 1.0) - self.drawn
        j = int(np.argmax(deficit))  # ties -> lowest index (names are sorted): deterministic
        doc = self.packs[self.names[j]].next_doc()
        self.drawn[j] += len(doc)
        return doc, self.names[j]

    def _next_piece(self) -> Piece:
        if not self.queue:
            doc, pack = self._draw_doc()
            self.queue.extend(split_into_pieces(doc, self.piece_len, self.bos, pack, self.lane))
        piece = self.queue.popleft()
        self.taken += len(piece.tokens)
        return piece

    def take_until(self, cumulative_target: int) -> None:
        """Quota debt rule: take WHOLE pieces (into ``ready``) while the cumulative tokens taken are below the
        cumulative target. The overshoot, less than one piece, stays taken and counts against the next step."""
        while self.taken < cumulative_target:
            self.ready.append(self._next_piece())

    def pending_tokens(self) -> int:
        """Tokens of documents already drawn that are in no batch yet."""
        return sum(len(p.tokens) for p in (*self.queue, *self.ready))


class ExactLaneStream(LaneStream):
    """The lane with an exact per-batch quota. ``take(n)`` returns whole documents as segments until n tokens; a
    document that does not fit is cut at the quota and its tail opens the lane's next quota, with one token of context.
    """

    def __init__(self, *args):
        super().__init__(*args)
        self.carry: Piece | None = None

    def take(self, n: int) -> list[Piece]:
        out, need = [], n
        while need > 0:
            if self.carry is not None:
                seg, self.carry = self.carry, None
            else:
                doc, pack = self._draw_doc()
                seg = Piece(doc, self.bos, pack, self.lane)
            if len(seg.tokens) > need:
                self.carry = Piece(seg.tokens[need:], int(seg.tokens[need - 1]), seg.pack, self.lane)
                seg = Piece(seg.tokens[:need], seg.prev, seg.pack, self.lane)
            out.append(seg)
            need -= len(seg.tokens)
            self.taken += len(seg.tokens)
        return out

    def pending_tokens(self) -> int:
        return len(self.carry.tokens) if self.carry is not None else 0


# ------------------------------------------------------------------------------------------------------- batches
@dataclass
class Batch:
    inputs: np.ndarray  # int64 [rows, seq]
    targets: np.ndarray  # int64 [rows, seq]
    seg: np.ndarray  # int64 [rows, seq] segment number (attention only inside equal numbers)
    lane_tokens: dict[str, int]
    pack_tokens: dict[str, int]
    state: dict = field(default_factory=dict)  # MixtureSampler.state_dict() right after this batch
    docs_started: int = 0
    pack_epochs: dict = field(default_factory=dict)
    lane_segments: dict = field(default_factory=dict)  # segments per lane after the row cuts
    lane_seg_mean_len: dict = field(default_factory=dict)  # mean segment length (tokens) per lane
    lane_mean_ctx: dict = field(default_factory=dict)  # mean positions a target token attends to, itself included
    ready_tokens: int = 0  # tokens taken by the lanes' quota rule and not delivered yet


class MixtureSampler:
    def __init__(self, shards: list[ShardInfo], mix: MixWeights, *, seed: int, rows: int, seq_len: int, bos_id: int,
                 eos_id: int, start_cursors: Cursors | None = None):
        if rows < 1 or seq_len < 1:
            raise ValueError(f"rows {rows} and seq_len {seq_len} must be positive")
        if not_train := sorted(s.stem.name for s in shards if s.split != "train"):
            raise ValueError(f"the sampler reads train shards only, not {not_train}")
        self.mix, self.seed, self.rows, self.seq, self.bos = mix, seed, rows, seq_len, bos_id
        self.n = rows * seq_len
        by_pack, lane_of = {}, {}
        for s in shards:
            by_pack.setdefault(s.pack_id, []).append(s)
            if lane_of.setdefault(s.pack_id, s.lane) != s.lane:
                raise ValueError(f"pack {s.pack_id} has shards in two lanes")
        self.shard_set_sha256 = shard_set_sha256(shards)
        # every pack, drawn from or not, so that its cursor is kept
        self.packs = {k: PackStream(k, v, seed, eos_id) for k, v in sorted(by_pack.items())}
        self.start_cursors: Cursors = {}
        self._seek(start_cursors or {})

        # shares as exact fractions of the decimals in the file, made to sum to exactly 1
        shares = {lane: Fraction(repr(w)) for lane, w in sorted(mix.lanes.items())}
        total = sum(shares.values())
        self.share = {lane: share / total for lane, share in shares.items()}
        self.lanes: dict[str, LaneStream] = {}  # the lanes that take pieces
        self.exact: ExactLaneStream | None = None
        for lane, share in self.share.items():
            if share == 0:
                continue
            names = [k for k in self.packs if lane_of[k] == lane]
            if not names:
                raise ValueError(f"lane {lane} has weight {mix.lanes[lane]} but no train shards")
            targets = mix.packs.get(lane)
            if targets:
                missing, unlisted = sorted(set(targets) - set(names)), sorted(set(names) - set(targets))
                if missing or unlisted:
                    raise ValueError(f"packs.{lane} of the mix and the shards differ: not in the shards {missing}, "
                                     f"not in the mix {unlisted} (give a pack weight 0 to leave it out)")
                names = [k for k in names if targets[k] > 0]
            else:
                targets = {k: float(self.packs[k].token_count) for k in names}
            cls = ExactLaneStream if lane == mix.exact_lane else LaneStream
            stream = cls(lane, {k: self.packs[k] for k in names}, targets, bos_id, seq_len)
            if lane == mix.exact_lane:
                self.exact = stream
            else:
                self.lanes[lane] = stream
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5EED]))
        self.step = 0

    def _seek(self, cursors: Mapping[str, Sequence[int]]) -> None:
        self.start_cursors = {pack: (int(epoch), int(pos)) for pack, (epoch, pos) in cursors.items()}
        for pack, cursor in self.start_cursors.items():
            if pack in self.packs:
                self.packs[pack].seek(*cursor)

    def _select(self, n_lanes: int) -> list[Piece]:
        """Pieces of the piece lanes for this batch: ``n_lanes`` tokens from their ready pieces.

        Repeatedly the lane with the largest delivery debt (its cumulative target minus the tokens delivered so far,
        picks of this batch included) gives its next whole piece, until the picks hold at least ``n_lanes`` tokens.
        The picks are put in a seeded random order and the first ``n_lanes`` tokens are the batch: the piece that
        straddles the end is cut there (its tail goes back to the front of its lane with the previous token as
        context) and the picks after it go back whole. So the cut does not favour a lane."""
        picks, here, total = [], dict.fromkeys(self.lanes, 0), 0
        target = {lane: float(self.share[lane] * self.n * self.step) for lane in self.lanes}
        while total < n_lanes:
            best, best_debt = None, None
            for lane, ls in self.lanes.items():
                if not ls.ready:
                    continue
                debt = target[lane] - ls.delivered - here[lane]
                if best is None or debt > best_debt:
                    best, best_debt = lane, debt
            if best is None:  # cannot happen: the lanes have taken at least their share of n x step tokens in all
                raise RuntimeError("no lane has a piece ready")
            p = self.lanes[best].ready.popleft()
            picks.append(p)
            here[best] += len(p.tokens)
            total += len(p.tokens)
        picks = [picks[i] for i in self.rng.permutation(len(picks))]
        kept, used, giveback = [], 0, []
        for i, p in enumerate(picks):
            if used + len(p.tokens) <= n_lanes:
                kept.append(p)
                used += len(p.tokens)
                continue
            cut = n_lanes - used
            if cut > 0:
                kept.append(Piece(p.tokens[:cut], p.prev, p.pack, p.lane))
                giveback.append(Piece(p.tokens[cut:], int(p.tokens[cut - 1]), p.pack, p.lane))
            else:
                giveback.append(p)
            giveback += picks[i + 1:]
            break
        for p in reversed(giveback):
            self.lanes[p.lane].ready.appendleft(p)
        for p in kept:
            self.lanes[p.lane].delivered += len(p.tokens)
        return kept

    def next_batch(self) -> Batch:
        self.step += 1
        q, pieces = 0, []
        if self.exact:
            share = self.share[self.exact.lane] * self.n
            q = math.floor(share * self.step) - math.floor(share * (self.step - 1))
            pieces = self.exact.take(q)
        for lane, ls in self.lanes.items():
            ls.take_until(math.ceil(self.share[lane] * self.n * self.step))
        pieces = pieces + self._select(self.n - q)
        pieces = [pieces[i] for i in self.rng.permutation(len(pieces))]
        tgt = np.concatenate([p.tokens for p in pieces]).astype(np.int64)
        assert len(tgt) == self.n
        lens = np.array([len(p.tokens) for p in pieces])
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
        prev = {int(a): int(p.prev) for a, p in zip(starts, pieces, strict=True)}
        for r in range(1, self.rows):  # a row boundary inside a piece continues it with one token of context
            pos = r * self.seq
            if pos not in prev:
                prev[pos] = int(tgt[pos - 1])
        pos = np.array(sorted(prev), dtype=np.int64)
        inp = np.empty_like(tgt)
        inp[1:] = tgt[:-1]
        inp[pos] = np.array([prev[int(a)] for a in pos], dtype=np.int64)
        flag = np.zeros(self.n, dtype=np.int64)
        flag[pos] = 1
        seg = np.cumsum(flag) - 1
        # per-lane composition and context of this batch
        names = list(self.share)
        lane_idx = np.repeat(np.array([names.index(p.lane) for p in pieces]), lens)
        ctx = np.arange(self.n) - pos[seg] + 1  # positions the token attends: its segment so far, itself included
        lane_tokens, lane_segments, lane_len, lane_ctx = {}, {}, {}, {}
        seg_lane = lane_idx[pos]
        for k, lane in enumerate(names):
            m = lane_idx == k
            nt, ns = int(m.sum()), int((seg_lane == k).sum())
            lane_tokens[lane], lane_segments[lane] = nt, ns
            lane_len[lane] = nt / ns if ns else None
            lane_ctx[lane] = float(ctx[m].mean()) if nt else None
        pack_tokens = Counter()
        for p in pieces:
            pack_tokens[p.pack] += len(p.tokens)
        ready = sum(len(p.tokens) for ls in self.lanes.values() for p in ls.ready)
        shape = (self.rows, self.seq)
        return Batch(inp.reshape(shape), tgt.reshape(shape), seg.reshape(shape), lane_tokens, dict(pack_tokens),
                     state=self.state_dict(), docs_started=sum(1 for p in pieces if p.prev == self.bos),
                     pack_epochs={k: p.epoch for k, p in self.packs.items()}, lane_segments=lane_segments,
                     lane_seg_mean_len=lane_len, lane_mean_ctx=lane_ctx,
                     ready_tokens=ready + (self.exact.pending_tokens() if self.exact else 0))

    # ------------------------------------------------------------------------------------------- cursors and state
    def pack_cursors(self) -> Cursors:
        """Where each pack is, plus the start cursors of packs these shards do not have. Runs ahead of training when
        batches are prefetched: then use ``batch.state["pack_cursors"]``."""
        return {**self.start_cursors, **{k: p.cursor() for k, p in self.packs.items()}}

    def _streams(self) -> list[LaneStream]:
        return [*self.lanes.values(), *([self.exact] if self.exact else [])]

    def state_dict(self) -> dict:
        """The sampler's state as JSON types. ``load_state_dict`` of a new sampler replays to it."""
        return {"step": self.step, "seed": self.seed, "rows": self.rows, "seq_len": self.seq,
                "mix_sha256": self.mix.sha256, "shard_set_sha256": self.shard_set_sha256,
                "start_cursors": {k: list(v) for k, v in self.start_cursors.items()},
                "pack_cursors": {k: list(v) for k, v in self.pack_cursors().items()},
                "pending_tokens": sum(ls.pending_tokens() for ls in self._streams())}

    def load_state_dict(self, state: Mapping) -> None:
        """Bring a new sampler to a saved state by replaying its steps, so that the next batch is the one that followed
        it. Refuses a state of another seed, batch shape, mix file or shard set, and a replay that ends elsewhere."""
        if self.step:
            raise ValueError(f"this sampler is already at step {self.step}; load a state into a new one")
        mine = self.state_dict()
        for key in _STATE_OF_THE_RUN:
            if state[key] != mine[key]:
                raise ValueError(f"the saved state is of another run: {key} is {state[key]!r} there, {mine[key]!r} here")
        start = {pack: tuple(cursor) for pack, cursor in state["start_cursors"].items()}
        if self.start_cursors and self.start_cursors != start:
            raise ValueError("the saved state started from other cursors than this sampler")
        self._seek(start)
        fast_forward(self, state["step"])
        here = self.state_dict()
        for key in ("pack_cursors", "pending_tokens"):
            if here[key] != state[key]:
                raise ValueError(f"the replay of {state['step']} steps does not end at the saved state's {key}")

    def summary(self) -> dict:
        return {"packs": {k: {"lane": p.shards[0].lane, "train_tokens": p.token_count, "docs": p.n_docs,
                              "epoch": p.epoch, "docs_into_epoch": p.pos, "tokens_served": p.tokens_served}
                          for k, p in self.packs.items()},
                "pack_epochs": {k: p.epoch for k, p in self.packs.items()},
                "lane_target": dict(self.mix.lanes),
                "lane_tokens_taken": {lane: ls.taken for lane, ls in self.lanes.items()},
                "lane_tokens_delivered": {lane: ls.delivered for lane, ls in self.lanes.items()},
                "exact_lane": {"lane": self.mix.exact_lane, "tokens": self.exact.taken if self.exact else 0},
                "piece_len": self.seq, "steps": self.step,
                "pending_tokens": sum(ls.pending_tokens() for ls in self._streams()),
                "lane_pack_targets": {ls.lane: dict(zip(ls.names, ls.target.tolist(), strict=True))
                                      for ls in self._streams()}}


def fast_forward(sampler: MixtureSampler, steps: int) -> None:
    """Build and drop ``steps`` batches."""
    for _ in range(steps):
        sampler.next_batch()
