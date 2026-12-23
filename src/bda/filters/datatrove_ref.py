"""E5's "English original": datatrove's own Gopher and C4 filters with their default arguments, as people run them.

Needs the ``filters`` extra (``uv pip install -e '.[filters]'``). No model or corpus data is downloaded.

For the default language, "eng", datatrove 0.11.0 tokenises with a blank spaCy English pipeline and its rule-based
sentencizer (``utils/word_tokenizers.py``, ``assets/tokenizer_assignment.csv``). Those word tokens feed Gopher
quality's word count, mean length, ratios and stop words and Gopher repetition's n-grams; the sentences are C4's
count. C4's line rules (terminal punctuation, 3 words, 1,000-character words) do not use them. Terminal punctuation is
``. ? ! " '`` only, so a line ending in the danda or the Urdu full stop is dropped before any sentence is counted.
"""

from collections.abc import Iterable
from importlib.metadata import version

from datatrove.data import Document
from datatrove.pipeline.filters.c4_filters import C4QualityFilter
from datatrove.pipeline.filters.gopher_quality_filter import GopherQualityFilter
from datatrove.pipeline.filters.gopher_repetition_filter import GopherRepetitionFilter
from datatrove.utils.word_tokenizers import WordTokenizer

from bda.filters.heuristics import Verdict

DATATROVE_VERSION = version("datatrove")
_CLASSES = {
    "gopher_quality": GopherQualityFilter,
    "gopher_repetition": GopherRepetitionFilter,
    "c4_quality": C4QualityFilter,
}
FILTERS = tuple(_CLASSES)


def datatrove_verdicts(texts: Iterable[str], language: str | WordTokenizer = "eng") -> list[dict[str, Verdict]]:
    """For each text, each filter's verdict; ``failed`` holds datatrove's reason, which is its first failing rule.

    ``language`` is datatrove's own argument: a language code, or a ``WordTokenizer`` to use instead.
    """
    filters = {name: cls(language=language) for name, cls in _CLASSES.items()}
    verdicts = []
    for text in texts:
        row = {}
        for name, step in filters.items():
            # a new Document each time: the C4 filter overwrites its text with the lines it kept
            result = step.filter(Document(text=text, id="0"))
            row[name] = Verdict(True, ()) if result is True else Verdict(False, (result[1],))
        verdicts.append(row)
    return verdicts
