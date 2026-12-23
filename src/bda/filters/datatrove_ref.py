"""E5's "English original": datatrove's own Gopher and C4 filters with their default arguments.

datatrove 0.11.0's C4QualityFilter with default arguments removes every line not ending in ``. ? ! " '`` — so lines
ending in ।, ۔ or ؟; a document is dropped only if fewer than 5 sentences remain (or if a line that survives that far
holds "lorem ipsum" or "{"). Arguments matter: datatrove's own FineWeb example turns the punctuation rule off
(``examples/fineweb.py`` lines 56-59 at commit 9c0691e8a4f7f394046075fcb287875725cd6580,
``filter_no_terminal_punct=False``). E5 runs C4 both ways: ``c4_config`` is "c4-default" or "fineweb"
(``heuristics.C4_CONFIGS``). The Gopher filters have default arguments under both.

Needs the ``filters`` extra (``uv pip install -e '.[filters]'``). No model or corpus data is downloaded.

For the default language, "eng", datatrove 0.11.0 tokenises with a blank spaCy English pipeline and its rule-based
sentencizer (``utils/word_tokenizers.py``, ``assets/tokenizer_assignment.csv``). Those word tokens feed Gopher
quality's word count, mean length, ratios and stop words and Gopher repetition's n-grams; the sentences are C4's
count. C4's line rules (terminal punctuation, 3 words, 1,000-character words) do not use them.
"""

from collections.abc import Iterable
from importlib.metadata import version

from datatrove.data import Document
from datatrove.pipeline.filters.c4_filters import C4QualityFilter
from datatrove.pipeline.filters.gopher_quality_filter import GopherQualityFilter
from datatrove.pipeline.filters.gopher_repetition_filter import GopherRepetitionFilter
from datatrove.utils.word_tokenizers import WordTokenizer

from bda.filters.heuristics import Verdict, c4_args

DATATROVE_VERSION = version("datatrove")
_CLASSES = {
    "gopher_quality": GopherQualityFilter,
    "gopher_repetition": GopherRepetitionFilter,
    "c4_quality": C4QualityFilter,
}
FILTERS = tuple(_CLASSES)


def datatrove_verdicts(
    texts: Iterable[str],
    language: str | WordTokenizer = "eng",
    c4_config: str = "c4-default",
    filters: Iterable[str] = FILTERS,
) -> list[dict[str, Verdict]]:
    """For each text, each filter's verdict; ``failed`` holds datatrove's reason, which is its first failing rule.

    A kept document's C4 verdict has ``kept_text``, the text datatrove's C4 leaves of it: stripped lines, citation marks
    removed, joined by newlines. The other two filters rewrite nothing.

    Every verdict records ``c4_config``, the preset of the run; it changes C4 only.

    ``language`` is datatrove's own argument: a language code, or a ``WordTokenizer`` to use instead. ``filters``
    names the filters to run (all of ``FILTERS`` by default).
    """
    extra = {"c4_quality": c4_args(c4_config)}
    steps = {name: _CLASSES[name](language=language, **extra.get(name, {})) for name in filters}
    verdicts = []
    for text in texts:
        row = {}
        for name, step in steps.items():
            # a new Document each time: the C4 filter overwrites its text with the lines it kept
            document = Document(text=text, id="0")
            result = step.filter(document)
            if result is True:
                row[name] = Verdict(True, (), document.text if name == "c4_quality" else None, c4_config)
            else:
                row[name] = Verdict(False, (result[1],), c4_config=c4_config)
        verdicts.append(row)
    return verdicts
