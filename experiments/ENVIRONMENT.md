# Environment

There is no lockfile. These are the exact versions in the development virtual environment, read on 23 Dec 2026
(Python 3.12.16, macOS, arm64, Apple M6). Each experiment's notes state what its own run used.

| Package | Version |
|---|---|
| torch | 2.16.0 |
| tokenizers | 0.23.3 |
| tiktoken | 0.14.0 |
| pygments | 2.21.0 |
| datasets | 5.2.0 |
| huggingface_hub | 2.8.0 |
| pyarrow | 27.0.0 |
| regex | 2026.12.19 |
| datasketch | 2.1.0 |
| numpy | 2.5.5 |
| matplotlib | 3.11.2 |

Install the same ones with:

```bash
uv pip install -e '.[dev]' torch==2.16.0 tokenizers==0.23.3 tiktoken==0.14.0 pygments==2.21.0 datasets==5.2.0 \
  huggingface_hub==2.8.0 pyarrow==27.0.0 regex==2026.12.19 datasketch==2.1.0 numpy==2.5.5 matplotlib==3.11.2
```
