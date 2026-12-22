"""FLORES-200 dev+devtest: download, verify and read.

The text is CC-BY-SA-4.0 (NLLB Team, "No Language Left Behind", 2022). It stays under ``data/`` and is never
committed.
"""
import hashlib
import tarfile
import urllib.request
from pathlib import Path

URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
SHA256 = "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"
TARBALL = "flores200_dataset.tar.gz"
SPLITS = ("dev", "devtest")
# FLORES code -> short code: the plan's language set
LANGS = {
    "eng_Latn": "en", "hin_Deva": "hi", "ben_Beng": "bn", "mar_Deva": "mr", "tel_Telu": "te", "tam_Taml": "ta",
    "guj_Gujr": "gu", "urd_Arab": "ur", "kan_Knda": "kn", "ory_Orya": "or", "mal_Mlym": "ml", "pan_Guru": "pa",
    "asm_Beng": "as",
}


def fetch_flores(root: Path) -> int:
    """Download the tarball into ``root`` if needed, check its sha256, unpack it. Returns the number of files."""
    root.mkdir(parents=True, exist_ok=True)
    tarball = root / TARBALL
    if not tarball.exists():
        part = root / f"{TARBALL}.part"
        urllib.request.urlretrieve(URL, part)
        part.replace(tarball)
    digest = hashlib.sha256(tarball.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"{tarball}: sha256 is {digest}, expected {SHA256}; delete the file and run again")
    with tarfile.open(tarball) as tar:
        tar.extractall(root, filter="data")
        return sum(member.isfile() for member in tar.getmembers())


def load_flores(root: Path, langs: list[str]) -> dict[str, list[str]]:
    """Sentences per FLORES code, dev then devtest. Sentence i is the same sentence in every language."""
    texts = {}
    for code in langs:
        lines = []
        for split in SPLITS:
            path = root / "flores200_dataset" / split / f"{code}.{split}"
            lines += path.read_text(encoding="utf-8").splitlines()
        if not all(line.strip() for line in lines):
            raise ValueError(f"{code}: blank sentence in FLORES, so the languages are not parallel")
        texts[code] = lines
    counts = {code: len(lines) for code, lines in texts.items()}
    if len(set(counts.values())) > 1:
        raise ValueError(f"FLORES sentence counts differ, so the languages are not parallel: {counts}")
    return texts
