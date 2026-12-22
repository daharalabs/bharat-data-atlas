"""Read the code files of the E4 corpus on Modal, near the Hub, and bring back only the files that are kept.

The reading is about 19 GB; what comes back is about 150 MB. It runs ``bda.tokenizer.corpus.gather_code``, the same
code and filters as a local run, on a CPU container (free credit). The dataset is public, so no token is sent. The
result is left on a Modal volume, so a lost connection does not lose it.

    python -m bda.tokenizer.corpus --code-request data/E4/code_request.json
    modal run --detach experiments/E4/gather_code_modal.py --request data/E4/code_request.json
    modal volume get bda-e4-code code_candidates.parquet data/E4/
    modal volume get bda-e4-code code_candidates.json data/E4/
    experiments/E4/run.sh
"""

import json
from pathlib import Path

import modal

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("huggingface_hub", "datasets", "fsspec", "pyarrow", "pyyaml", "pygments", "regex", "numpy",
                      "pandas", "tiktoken", "tokenizers>=0.21,<1", "matplotlib", "datasketch")
         .add_local_dir(Path(__file__).parents[2] / "src" / "bda" if modal.is_local() else "/root/bda", "/root/bda",
                        ignore=["**/__pycache__/**"]))
app = modal.App("bda-e4-code", image=image)
volume = modal.Volume.from_name("bda-e4-code", create_if_missing=True)


@app.function(cpu=4, memory=8192, timeout=3 * 3600, volumes={"/out": volume})
def gather(request: dict) -> str:
    from bda.tokenizer.corpus import gather_request, save_candidates

    pools, record = gather_request(request, exclude=set(), workers=16)  # E3's texts are left out by the local run
    path = Path("/out/code_candidates.parquet")
    save_candidates(path, pools, {**record, "read_on": "modal"})
    volume.commit()
    chars = {name: sum(len(row["code"]) for row in pool) for name, pool in pools.items()}
    return f"{len(record['files'])} row groups, {path.stat().st_size:,} bytes, characters {chars}"


@app.local_entrypoint()
def main(request: str):
    print(gather.remote(json.loads(Path(request).read_text(encoding="utf-8"))))
