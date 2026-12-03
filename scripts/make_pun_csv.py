"""Build data/labeled/semeval2017_last_word_puns.csv: the first N puns in SemEval-2017 Task 7 whose
pun word is the joke's last word, split into the text before the pun word and the pun word itself.

Sources:
- The original SemEval-2017 Task 7 release, https://alt.qcri.org/semeval2017/task7/
  (semeval2017_task7.tar.xz): the joke tokens (subtask 2 XML) and each pun word's location (subtask 2
  gold). Its puns, ids and order are the same as the label-1 rows of the Hugging Face copy,
  https://huggingface.co/datasets/CreativeLang/pun_detection_semeval2017_task7, which has no pun
  locations (checked 2026-12-02).
- Miller, Hempelmann & Gurevych (2017), "SemEval-2017 Task 7: Detection and Interpretation of English
  Puns". The compilation is CC BY 4.0 (Ubiquitous Knowledge Processing Lab, TU Darmstadt); some
  homographic puns carry other licences (see LICENCE.md in the release).

The release is downloaded to data/raw/ (gitignored). Standard library only.

Usage: python scripts/make_pun_csv.py [--count 200]
"""

from __future__ import annotations

import argparse
import csv
import string
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_DIR / "data" / "raw"
OUT_FILE = REPO_DIR / "data" / "labeled" / "semeval2017_last_word_puns.csv"
SEMEVAL_URL = "https://alt.qcri.org/semeval2017/task7/data/uploads/semeval2017_task7.tar.xz"
RELEASE_DIR = RAW_DIR / "semeval2017_task7" / "data" / "test"

PUNCT = string.punctuation + "“”‘’…–—"
CLOSING = {",", ".", "?", "!", ";", ":", ")", "]", "...", "…"}
CONTRACTIONS = {"s", "t", "m", "d", "ll", "re", "ve"}  # don ' t -> don't, Tom ' s -> Tom's
# A spaced "-" before one of these is a dash ("dog - an ounce"); otherwise a hyphen ("t-shirts").
DASH_BEFORE = {
    "a",
    "an",
    "the",
    "and",
    "but",
    "or",
    "so",
    "it",
    "it's",
    "is",
    "was",
    "he",
    "she",
    "they",
    "they're",
    "we",
    "we'd",
    "you",
    "i",
    "i'm",
    "as",
    "with",
    "there",
    "then",
    "just",
    "if",
    "be",
}


def load_puns() -> list[tuple[str, list[str], int]]:
    """Each pun as (id, tokens, index of the pun word), in dataset order."""
    if not RELEASE_DIR.exists():
        archive = RAW_DIR / "semeval2017_task7.tar.xz"
        if not archive.exists():
            print(f"Downloading {SEMEVAL_URL}")
            RAW_DIR.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(SEMEVAL_URL, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(RAW_DIR, filter="data")
    puns = []
    for kind in ("heterographic", "homographic"):
        root = ET.parse(RELEASE_DIR / f"subtask2-{kind}-test.xml").getroot()
        texts = {
            t.get("id"): [(w.get("id"), w.text or "") for w in t.iter("word")]
            for t in root.iter("text")
        }
        for line in (RELEASE_DIR / f"subtask2-{kind}-test.gold").read_text().splitlines():
            text_id, word_id = line.split()
            words = texts[text_id]
            puns.append((text_id, [w for _, w in words], [i for i, _ in words].index(word_id)))
    return puns


def is_word(token: str) -> bool:
    return bool(token.strip(PUNCT))


def merge_tokens(tokens: list[str]) -> list[str]:
    """Rejoin what the release split apart: '' -> ", contractions, hyphens, 3.14, U.K."""
    out: list[str] = []
    single_open = False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        prev = out[-1] if out else ""
        if tok == "'" and nxt == "'" and not single_open:
            out.append('"')
            i += 2
            continue
        if tok == "'" and nxt == "'":  # inside 'single quotes': closes one, opens the next
            out += ["'", "'"]
            i += 2
            continue
        if tok == "'" and nxt in CONTRACTIONS and is_word(prev):
            out[-1] = prev + "'" + nxt
            i += 2
            continue
        if tok == "-" and nxt == "-":
            out.append("--")
            i += 2
            continue
        if (
            tok == "-"
            and is_word(prev)
            and is_word(nxt)
            and nxt.lower() not in DASH_BEFORE
            and not (nxt.endswith("ly") and len(nxt) > 4)
        ):
            out[-1] = prev + "-" + nxt
            i += 2
            continue
        if tok == "." and prev.isdigit() and nxt.isdigit():  # 3 . 14159265
            out[-1] = prev + "." + nxt
            i += 2
            continue
        if (
            len(tok) == 1
            and tok.isupper()
            and len(out) >= 2
            and out[-1] == "."
            and len(out[-2].rstrip(".")) == 1
            and out[-2][0].isupper()
        ):  # U . K . -> U.K.
            out[-2:] = [out[-2] + "." + tok]
            i += 1
            continue
        if tok == "'":
            single_open = not single_open
        out.append(tok)
        i += 1
    return out


def detokenize(tokens: list[str]) -> str:
    """Join tokens with natural spacing: 'mountain , " Tom' -> 'mountain," Tom'."""
    text = ""
    open_quotes: dict[str, bool] = {'"': False, "'": False}
    for tok in merge_tokens(tokens):
        if tok in open_quotes:
            # Opening quotes attach to the next word, closing quotes to the previous one.
            opening = not open_quotes[tok]
            text += (" " + tok) if opening and text and not text.endswith(("(", "[")) else tok
            open_quotes[tok] = opening
            continue
        glue = (
            not text
            or tok in CLOSING
            or text.endswith(("(", "["))
            or any(open_ and text.endswith(q) for q, open_ in open_quotes.items())
        )
        text += tok if glue else " " + tok
    return text


def last_word_puns():
    """Yield (id, text before the pun word, pun word, whole joke) for each pun whose pun word is
    the last word, in dataset order: het_1 ... het_1780, then hom_1 ... hom_2250."""
    for text_id, tokens, pun in load_puns():
        if any(is_word(t) for t in tokens[pun + 1 :]):
            continue  # the pun word isn't the last word
        yield text_id, detokenize(tokens[:pun]), tokens[pun], detokenize(tokens)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()

    rows = []
    for text_id, text, punchline, _ in last_word_puns():
        rows.append((text, punchline, text_id))
        if len(rows) == args.count:
            break

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "punchline", "id"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} puns to {OUT_FILE.relative_to(REPO_DIR)}")


if __name__ == "__main__":
    main()
