"""FineWeb-Edu's educational-quality classifier, as published (E5).

``HuggingFaceFW/fineweb-edu-classifier`` (Apache-2.0) is a BERT regression head on ``Snowflake/snowflake-arctic-embed-m``
that returns a score on the 0-5 scale of FineWeb-Edu's annotation prompt. The keep rule and the rounding are the ones in
the repository's ``src/run_edu_bert.py``: ``int(round(max(0, min(score, 5))))`` and keep at 3 or more. That code runs in
bfloat16 on CUDA; here the model runs in float32.

It reads at most 512 tokens (``max_length``), so only the start of a long document is scored. Its tokenizer is an
uncased English BERT WordPiece vocabulary that lower-cases and strips accents; ``input_shares`` measures what that does
to a set of texts (unknown tokens, truncation), so that E5 reports it instead of assuming it.

Needs the ``filters`` extra (transformers). The model (about 440 MB) is downloaded from the Hub on first use.
"""

from collections.abc import Sequence

import numpy as np

EDU_ID = "HuggingFaceFW/fineweb-edu-classifier"
EDU_REVISION = "284663cbb2dabf9bda30d8f8cc49601251ee1631"
KEEP_INT_SCORE = 3  # the default keep rule: int_score >= 3


def int_score(score: float) -> int:
    """The 0-5 integer FineWeb-Edu filters on: clamp, then Python's round (half to even)."""
    return round(max(0.0, min(float(score), 5.0)))


class EduClassifier:
    def __init__(self, device: str = "mps", batch: int = 32, max_length: int = 512):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device, self.batch, self.max_length = device, batch, max_length
        self.tokenizer = AutoTokenizer.from_pretrained(EDU_ID, revision=EDU_REVISION)
        model = AutoModelForSequenceClassification.from_pretrained(EDU_ID, revision=EDU_REVISION, dtype=torch.float32)
        self.model = model.to(device).eval()

    def scores(self, texts: Sequence[str]) -> np.ndarray:
        """One float32 regression score per text, in order. Texts are batched by length to save padding."""
        import torch

        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        scores = np.zeros(len(texts), dtype=np.float32)
        for start in range(0, len(order), self.batch):
            chosen = order[start : start + self.batch]
            inputs = self.tokenizer(
                [texts[i] for i in chosen],
                padding="longest",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                logits = self.model(**inputs).logits.squeeze(-1)
            scores[chosen] = logits.float().cpu().numpy()
        return scores

    def input_shares(self, texts: Sequence[str]) -> dict[str, float]:
        """Of what the model would read of ``texts``: the share of tokens that are [UNK], and the share of texts cut."""
        unknown = read = truncated = 0
        special = 2  # [CLS] and [SEP]
        for text in texts:
            ids = self.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
            truncated += len(ids) > self.max_length - special
            ids = ids[: self.max_length - special]
            read += len(ids)
            unknown += ids.count(self.tokenizer.unk_token_id)
        return {
            "unk_token_share": unknown / read if read else 0.0,
            "docs_truncated_share": truncated / len(texts) if texts else 0.0,
        }
