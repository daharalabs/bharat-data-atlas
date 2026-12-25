# Vendored from ERA V5 lab repo teams/01-data-a/mix/proxy/eval_proxy.py (PR #1046, author Sourav Dhar; co-work Kunal Sinha, Vijay Patil).
# Adapted: scores our bda-shard-v1 eval slices (bytes from n_bytes) instead of heldout_v1 and the H2 packs; CLI with --step 0.
"""Score a proxy model on the eval slices, in bits per byte.

    python -m bda.proxy.eval_bpb --run data/runs/B0/s1234 --eval-shards data/B0/shards --device cuda
    python -m bda.proxy.eval_bpb --step 0 --seed 1234 --eval-shards data/B0/shards --device mps \\
        --out data/runs/B0/s1234/eval_step0

    bpb = sum over scored tokens of -ln p(token | context)  /  (ln 2 x UTF-8 bytes of the documents, NFC)

Scores are pooled: summed bits over summed bytes, never a mean of per-document ratios. Only ``indic_mean`` is a mean,
of the Indic slices' bpb, unweighted.

**Windows.** Every text token of every document is scored exactly once and the EOS is not; nothing crosses a document
and nothing is cut off. Windows are as long as the training context, L = ``seq_len``, and start every S = L/2 tokens
(the stride). The first window of a document scores all its targets; every later window scores only the targets no
earlier window reached, its last S (fewer in the last window of a document). So every token past a document's first L
is predicted from at least L - S tokens of left context (512 at L = 1,024); the tokens of the first window from all
that precede them in the document. A window's input is its targets moved right by one: the first window starts from
BOS, a later one from the one token before it. ``eval.json`` records ``window``, ``stride`` and ``min_left_context``,
and only runs scored with the same ones are paired.

``--run`` scores ``<run>/model.pt`` of a finished run into ``<run>/eval``; ``--step 0`` scores the untrained model that
``bda.proxy.train`` starts from with the same ``--seed`` and model size. Written to ``--out``: ``docs.csv.gz``
(``slice, doc_id, bits, bytes, tokens``), ``slices.csv`` (``slice, bpb, docs, tokens, bytes``, then ``indic_mean`` and
``pooled``) and, last, ``eval.json`` (what was scored, with what).

**Curve points.** ``--run`` with ``--curve-steps 4272,5188`` scores the run's checkpoints of those steps on the first
``--curve-docs`` (100) documents of each eval shard, in shard order, into ``<run>/eval_curve/step_<step>/`` (``--out``
replaces ``<run>/eval_curve``; the run folder is only read then). Their ``eval.json`` names the run (arm, seed,
replica, the sha256 of its final model), the checkpoint and the sha256 of the document ids; ``model_sha256`` is null,
since these are not the scores of ``model.pt``.
"""
import argparse
import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from bda.proxy import train
from bda.proxy.model import ModelConfig, ProxyLM
from bda.proxy.shards import ShardInfo, open_shard, shard_set_sha256

LN2 = math.log(2)
INDIC_PREFIX = "indic."
MAX_BATCH_TOKENS = 16_384
CURVE_DOCS = 100  # documents of each eval shard at a curve point


# ---------------------------------------------------------------------------------------------------- windows
def default_stride(seq_len: int) -> int:
    return max(1, seq_len // 2)


def doc_windows(ids: np.ndarray, seq_len: int, bos_id: int,
                stride: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(inputs, targets)`` of each window of one document as a shard stores it: its text tokens, then EOS (the proxy
    tokenizer's BOS). A target an earlier window scored is -100; the other targets of all windows, in order, are
    exactly the text tokens. ``stride`` is L/2 unless given."""
    stride = default_stride(seq_len) if stride is None else stride
    if not 1 <= stride <= seq_len:
        raise ValueError(f"stride {stride} is not between 1 and the window length {seq_len}")
    ids = np.asarray(ids, dtype=np.int64)
    if not len(ids) or ids[-1] != bos_id:
        raise ValueError(f"a document does not end in <|endoftext|> (id {bos_id})")
    text = ids[:-1]
    windows, start, done = [], 0, 0  # done: the text tokens scored so far
    while done < len(text):
        targets = text[start:start + seq_len].copy()
        first = bos_id if start == 0 else text[start - 1]
        inputs = np.concatenate([[first], targets[:-1]])
        end = start + len(targets)
        targets[:done - start] = -100
        windows.append((inputs, targets))
        start, done = start + stride, end
    return windows


@torch.no_grad()
def score_windows(model, windows, device: str, precision: str, max_batch_tokens: int = MAX_BATCH_TOKENS):
    """The summed NLL in nats (float64) of every window, in the input order."""
    model.eval()
    order = sorted(range(len(windows)), key=lambda i: len(windows[i][1]))
    nats = np.zeros(len(windows), dtype=np.float64)
    batch = []

    def flush():
        if not batch:
            return
        width = max(len(windows[i][1]) for i in batch)
        x = torch.zeros(len(batch), width, dtype=torch.long)  # right padding: causal attention never reaches back to it
        y = torch.full((len(batch), width), -100, dtype=torch.long)
        for r, i in enumerate(batch):
            x[r, :len(windows[i][0])] = torch.from_numpy(windows[i][0])
            y[r, :len(windows[i][1])] = torch.from_numpy(windows[i][1])
        x, y = x.to(device), y.to(device)
        with train.autocast_for(device, precision):
            nll = model.token_nll(x, y)
        if not torch.isfinite(nll).all():
            raise ValueError("non-finite NLL in evaluation")
        nats[batch] = nll.cpu().double().sum(1).numpy()  # fp32 values, summed in float64 on the CPU (mps has none)
        batch.clear()

    for i in order:
        width = len(windows[i][1])
        if batch and (len(batch) + 1) * width > max_batch_tokens:
            flush()
        batch.append(i)
    flush()
    return nats


# ------------------------------------------------------------------------------------------------------ slices
def eval_shards(root: Path, tokenizer_sha256: str) -> list[ShardInfo]:
    """The eval shards under ``root``, each read whole and checked against its manifest."""
    return train._shards(str(root), "eval", tokenizer_sha256)


def slice_groups(slices) -> list[tuple[str, list[str], str]]:
    """``(name, member slices, "pooled" or "mean")``: every slice, ``indic_mean`` and ``pooled``."""
    names = sorted(set(slices))
    groups = [(name, [name], "pooled") for name in names]
    if indic := [name for name in names if name.startswith(INDIC_PREFIX)]:
        groups.append(("indic_mean", indic, "mean"))
    return [*groups, ("pooled", names, "pooled")]


def group_value(docs: pd.DataFrame, names: list[str], agg: str) -> float:
    """bpb of the documents in the slices ``names``: pooled bits over bytes, or the mean of each slice's bpb."""
    part = docs[docs["slice"].isin(names)]
    if agg == "pooled":
        return float(part["bits"].sum() / part["bytes"].sum())
    sums = part.groupby("slice")[["bits", "bytes"]].sum()
    return float((sums["bits"] / sums["bytes"]).mean())


def slice_table(docs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, members, agg in slice_groups(docs["slice"]):
        part = docs[docs["slice"].isin(members)]
        rows.append({"slice": name, "bpb": group_value(docs, members, agg), "docs": len(part),
                     "tokens": int(part["tokens"].sum()), "bytes": int(part["bytes"].sum())})
    return pd.DataFrame(rows)


def _shard_docs(shard: ShardInfo, seq_len: int, bos_id: int, limit: int | None = None):
    """``(rows, windows, owner)`` of one shard: a row (without bits) per document, and each window's document. With
    ``limit``, of its first ``limit`` documents only."""
    tokens, offsets = open_shard(shard)
    meta = pq.read_table(f"{shard.stem}.docs.parquet", columns=["doc_id", "n_tokens", "n_bytes"]).to_pandas()
    if not np.array_equal(meta["n_tokens"].to_numpy(), np.diff(offsets)):
        raise ValueError(f"{shard.stem}: docs.parquet does not match idx.npy")
    name = shard.slice or shard.stem.name
    rows, windows, owner = [], [], []
    taken = meta if limit is None else meta.head(limit)
    for j, (doc_id, n_bytes) in enumerate(zip(taken["doc_id"], taken["n_bytes"], strict=True)):
        document = np.asarray(tokens[offsets[j]:offsets[j + 1]], dtype=np.int64)
        found = doc_windows(document, seq_len, bos_id)
        scored = sum(int((targets != -100).sum()) for _, targets in found)
        if scored != len(document) - 1:
            raise ValueError(f"{shard.stem}: document {doc_id}: {scored} of {len(document) - 1} tokens in windows")
        rows.append({"slice": name, "doc_id": str(doc_id), "bytes": int(n_bytes), "tokens": scored})
        windows += found
        owner += [j] * len(found)
    return rows, windows, np.array(owner, dtype=np.int64)


def score_slices(model, eval_shards: list[ShardInfo], *, seq_len: int, bos_id: int, device: str, precision: str,
                 out_dir: Path, step: int | None = None, model_sha256: str | None = None,
                 docs_per_slice: int | None = None, extra: dict | None = None) -> pd.DataFrame:
    """Score every document of ``eval_shards``, write the three files into ``out_dir`` and return the document rows.

    ``step`` and ``model_sha256`` say which model this is; they go into ``eval.json`` (``score_run`` gives both), as
    does ``extra``. With ``docs_per_slice`` only the first documents of each shard are scored, and ``eval.json`` records
    the number and the sha256 of the lines ``slice<TAB>doc_id`` of those scored."""
    if not eval_shards:
        raise ValueError("no eval shards to score")
    if len(tokenizers := {s.tokenizer_sha256 for s in eval_shards}) > 1:
        raise ValueError(f"eval shards of {len(tokenizers)} tokenizers: {sorted(tokenizers)}")
    out = Path(out_dir).expanduser().resolve()
    train._check_out(out)
    precision = train.resolve_precision(device, precision)
    model.to(device)
    stride = default_stride(seq_len)
    rows = []
    for shard in sorted(eval_shards, key=lambda s: s.stem.name):
        docs, windows, owner = _shard_docs(shard, seq_len, bos_id, docs_per_slice)
        # an id past the embedding is not an error on every device
        if windows and (top := max(int(max(x.max(), y.max())) for x, y in windows)) >= model.c.vocab_size:
            raise ValueError(f"{shard.stem}: token id {top} is outside the model's vocabulary of {model.c.vocab_size}")
        bits = np.zeros(len(docs))
        np.add.at(bits, owner, score_windows(model, windows, device, precision))
        rows += [{**doc, "bits": nats / LN2} for doc, nats in zip(docs, bits, strict=True)]
    frame = pd.DataFrame(rows, columns=["slice", "doc_id", "bits", "bytes", "tokens"])

    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").unlink(missing_ok=True)  # the scores are whole only once it is back
    record = {
        "step": step, "model_sha256": model_sha256, "window": seq_len, "stride": stride,
        "min_left_context": seq_len - stride, "bos_id": bos_id, "device": device,
        "device_name": torch.cuda.get_device_name() if device == "cuda" else device, "precision": precision,
        "torch": str(torch.__version__), "tokenizer_sha256": eval_shards[0].tokenizer_sha256,
        "eval_shard_set_sha256": shard_set_sha256(eval_shards), "docs": len(frame),
        "tokens": int(frame["tokens"].sum()), "bytes": int(frame["bytes"].sum()), "git": train.git_info(),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if docs_per_slice is not None:
        listed = "".join(f"{name}\t{doc_id}\n" for name, doc_id in zip(frame["slice"], frame["doc_id"], strict=True))
        record |= {"docs_per_slice": docs_per_slice, "doc_ids_sha256": hashlib.sha256(listed.encode()).hexdigest()}
    record |= extra or {}
    train._write_atomically(out / "docs.csv.gz", lambda tmp: frame.to_csv(
        tmp, index=False, compression={"method": "gzip", "mtime": 0}))
    train._write_atomically(out / "slices.csv", lambda tmp: slice_table(frame).to_csv(tmp, index=False))
    train._write_atomically(out / "eval.json",
                            lambda tmp: tmp.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8"))
    return frame


# ------------------------------------------------------------------------------------------------------ models
def _finished_manifest(run_dir: Path) -> dict:
    if not (run_dir / "run_manifest.json").is_file():
        raise SystemExit(f"{run_dir}: not a finished run (no run_manifest.json)")
    return json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))


def _run_shards(manifest: dict, shards_root: Path) -> list[ShardInfo]:
    """The eval shards under ``shards_root``, which must be those the run of ``manifest`` recorded."""
    shards = eval_shards(shards_root, manifest["tokenizer_sha256"])
    recorded = manifest["eval_shard_set_sha256"]
    if recorded is not None and recorded != shard_set_sha256(shards):
        raise SystemExit(f"{shards_root}: not the eval shards the run recorded ({recorded})")
    return shards


def _run_precision(manifest: dict, device: str, precision: str | None) -> str:
    """The precision asked for, else the run's own on its own kind of device, else ``auto``."""
    return precision or (manifest["precision"] if device == manifest["device"] else "auto")


def score_run(run_dir: Path, shards_root: Path, *, device: str, precision: str | None = None,
              out_dir: Path | None = None) -> pd.DataFrame:
    """Score the final model of the finished run in ``run_dir`` into ``out_dir`` (``<run>/eval``), with the run's
    context length and, on its own kind of device, its precision."""
    run_dir = Path(run_dir).expanduser().resolve()
    manifest = _finished_manifest(run_dir)
    model_sha256 = train._sha256(run_dir / "model.pt")
    if model_sha256 != manifest["model_sha256"]:
        raise SystemExit(f"{run_dir}: model.pt is not the one the manifest names")
    shards = _run_shards(manifest, shards_root)
    saved = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    model = ProxyLM(ModelConfig(**saved["config"]))
    model.load_state_dict(saved["state_dict"])
    return score_slices(model, shards, seq_len=manifest["args"]["seq_len"], bos_id=manifest["bos_id"], device=device,
                        precision=_run_precision(manifest, device, precision), out_dir=out_dir or run_dir / "eval",
                        step=manifest["steps"], model_sha256=model_sha256)


def curve_dir(run_dir: Path, step: int) -> Path:
    """Where the scores of a run's checkpoint of ``step`` go."""
    return Path(run_dir) / "eval_curve" / f"step_{step}"


def score_checkpoint(run_dir: Path, step: int, shards_root: Path, *, device: str, docs_per_slice: int = CURVE_DOCS,
                     out_dir: Path | None = None, precision: str | None = None) -> pd.DataFrame:
    """Score the model of ``ckpt_<step>.pt`` of the finished run in ``run_dir`` on the first ``docs_per_slice``
    documents of each eval shard, into ``out_dir`` (``<run>/eval_curve/step_<step>``; give one for a run folder that
    cannot be written)."""
    if docs_per_slice < 1:
        raise ValueError(f"docs_per_slice {docs_per_slice} is not 1 or more")
    run_dir = Path(run_dir).expanduser().resolve()
    manifest = _finished_manifest(run_dir)
    path = run_dir / f"ckpt_{step}.pt"
    if not path.is_file():
        raise SystemExit(f"{run_dir}: no checkpoint of step {step} (pruned, or not a step the run kept)")
    shards = _run_shards(manifest, shards_root)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != train.CKPT_FORMAT:
        raise SystemExit(f"{path}: not a {train.CKPT_FORMAT} checkpoint")
    if saved["step"] != step:
        raise SystemExit(f"{path}: is of step {saved['step']}")
    for key, value, recorded in (("seed", saved["seed"], manifest["seed"]),
                                 ("mix", saved["mix_sha256"], manifest["weights_sha256"]),
                                 ("tokenizer", saved["tokenizer_sha256"], manifest["tokenizer_sha256"])):
        if value != recorded:
            raise SystemExit(f"{path}: its {key} is {value!r}, not the run's ({recorded!r})")
    model = ProxyLM(ModelConfig(**saved["model_config"]))
    model.load_state_dict(saved["model"])
    extra = {"arm": manifest["arm"], "seed": manifest["seed"], "replica": manifest.get("replica"),
             "run_model_sha256": manifest["model_sha256"], "checkpoint_sha256": train._sha256(path)}
    return score_slices(model, shards, seq_len=manifest["args"]["seq_len"], bos_id=manifest["bos_id"], device=device,
                        precision=_run_precision(manifest, device, precision),
                        out_dir=out_dir or curve_dir(run_dir, step), step=step, docs_per_slice=docs_per_slice,
                        extra=extra)


def steps_list(text: str) -> tuple[int, ...]:
    """``4272,5188`` as a tuple of steps (an argparse type)."""
    try:
        steps = tuple(int(item) for item in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a list of steps such as 4272,5188") from None
    if any(step < 1 for step in steps) or len(set(steps)) != len(steps):
        raise argparse.ArgumentTypeError(f"{text!r}: each step is 1 or more, and listed once")
    return steps


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m bda.proxy.eval_bpb", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--run", help="folder of a finished run: score its model.pt")
    what.add_argument("--step", type=int, choices=[0], help="0: score the untrained model of --seed")
    p.add_argument("--eval-shards", required=True, help="folder holding the eval shards (searched recursively)")
    p.add_argument("--out", help="folder of the scores (with --run: <run>/eval, or <run>/eval_curve)")
    p.add_argument("--curve-steps", type=steps_list, help="with --run: score these checkpoints instead of model.pt")
    p.add_argument("--curve-docs", type=int, default=CURVE_DOCS,
                   help=f"with --curve-steps: documents of each eval shard (default {CURVE_DOCS})")
    p.add_argument("--device", choices=["mps", "cuda", "cpu"], required=True)
    p.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], help="default: the run's, else auto")
    p.add_argument("--seed", type=int, help="with --step 0: the training seed")
    p.add_argument("--tokenizer", help="with --step 0: tokenizer.json (default: the proxy tokenizer on record)")
    p.add_argument("--seq-len", type=int, help=f"with --step 0: context length (default {train.SEQ_LEN})")
    for name, default in [("n-layer", 8), ("d-model", 512), ("n-head", 8), ("ffn-hidden", 1344)]:
        p.add_argument(f"--{name}", type=int, default=default, help="with --step 0: model size (change for tests only)")
    a = p.parse_args(argv)
    if a.step == 0 and (a.seed is None or a.out is None):
        p.error("--step 0 needs --seed and --out")
    if a.run and (a.seed is not None or a.tokenizer or a.seq_len):
        p.error("--seed, --tokenizer and --seq-len come from the run's manifest with --run")
    if a.curve_steps and not a.run:
        p.error("--curve-steps needs --run")
    if a.curve_docs < 1:
        p.error("--curve-docs is 1 or more")
    return a


def main(argv=None) -> pd.DataFrame:
    a = parse_args(argv)
    if a.curve_steps:
        for step in a.curve_steps:
            out = Path(a.out) / f"step_{step}" if a.out else curve_dir(a.run, step)
            docs = score_checkpoint(a.run, step, a.eval_shards, device=a.device, precision=a.precision,
                                    docs_per_slice=a.curve_docs, out_dir=out)
            print(f"step {step}: {len(docs):,} documents, wrote {out}", flush=True)
        return docs
    if a.run:
        out = Path(a.out) if a.out else Path(a.run) / "eval"
        docs = score_run(a.run, a.eval_shards, device=a.device, precision=a.precision, out_dir=out)
    else:
        out = Path(a.out)
        tokenizer_sha256, vocab, eos = train._load_tokenizer(a.tokenizer)
        shards = eval_shards(a.eval_shards, tokenizer_sha256)
        torch.manual_seed(a.seed)
        model = ProxyLM(ModelConfig(vocab_size=vocab, n_layer=a.n_layer, d_model=a.d_model, n_head=a.n_head,
                                    ffn_hidden=a.ffn_hidden))  # as train: initialised on the CPU
        docs = score_slices(model, shards, seq_len=a.seq_len or train.SEQ_LEN, bos_id=eos, device=a.device,
                            precision=a.precision or "auto", out_dir=out, step=0)
    print(slice_table(docs).to_string(index=False))
    print(f"wrote {out}", flush=True)
    return docs


if __name__ == "__main__":
    main()
