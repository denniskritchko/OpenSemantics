"""Score how strongly each language model predicts each pun's punchline, with a plain forward pass
(no circuit-tracer), and add the results to data/labeled/semeval2017_last_word_puns.csv.

For each model and each version of the prompt it adds three columns, <model>_<version>_<value>:
  prob  probability of the whole punchline word as the next word, in percent (the product of its
        tokens' probabilities when the model splits it into several tokens)
  rank  the punchline's rank among all possible next tokens (1 = the model's top guess); for a
        multi-token word, the rank of its first token
  top   the model's most likely next word (greedy, up to the end of the word)
Versions:
  plain  the text before the punchline on its own
  pun    the same text after three example puns (data/labeled/pun_prompt.txt shows the exact prompt)

The example puns are chosen by rule, not by hand: the first three last-word puns in the dataset
that aren't in the CSV and aren't "Tom Swifties" ('..., said Tom punctually').

Run it with circuit-tracer's Python, which has PyTorch and transformers (see README.md):
    ~/circuit-tracer/.venv/bin/python scripts/score_puns.py [--models gemma2 qwen3 gemma3 llama]

Model sources (Hugging Face): https://huggingface.co/google/gemma-2-2b,
https://huggingface.co/Qwen/Qwen3-1.7B, https://huggingface.co/google/gemma-3-1b-pt,
https://huggingface.co/meta-llama/Llama-3.2-1B. Gemma and Llama are gated: accept each license on
its page first.
"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import re
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_pun_csv import OUT_FILE as CSV_FILE
from make_pun_csv import REPO_DIR, last_word_puns

MODELS = {
    "gemma2": "google/gemma-2-2b",
    "qwen3": "Qwen/Qwen3-1.7B",
    "gemma3": "google/gemma-3-1b-pt",
    "llama": "meta-llama/Llama-3.2-1B",
}
DEFAULT_MODELS = list(MODELS)
PROMPT_FILE = REPO_DIR / "data" / "labeled" / "pun_prompt.txt"
N_EXAMPLES = 3
SWIFTY = re.compile(r"\bTom\b|\bsaid\b")

# A known answer to check the setup against: the earlier circuit-tracer run of this joke on
# Gemma-2-2B gave " field" a probability of 91.9%.
CHECK = ("Why did the scarecrow win an award? Because he was outstanding in his", "field", 91.9)


def load_env(path: Path) -> None:
    """Read HF_TOKEN (and any other KEY=value lines) from the repo's .env, if there is one."""
    if path.exists():
        for line in path.read_text().splitlines():
            m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)", line)
            if m:
                os.environ.setdefault(m[1], m[2].strip().strip("\"'"))


def pun_prompt(exclude: set[str]) -> str:
    """The 'pun' prompt template, with {text} where the joke goes."""
    examples = []
    for text_id, _, _, full in last_word_puns():
        if text_id not in exclude and not SWIFTY.search(full):
            examples.append(full)
            if len(examples) == N_EXAMPLES:
                break
    lines = [f"{i}. {joke}" for i, joke in enumerate(examples, 1)]
    return "Here are some puns:\n\n" + "\n".join(lines) + f"\n{N_EXAMPLES + 1}. {{text}}"


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Scorer:
    def __init__(self, repo: str, device: str, dtype: torch.dtype):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype).to(device).eval()

    @torch.no_grad()
    def next_logits(self, ids: list[int]) -> torch.Tensor:
        return self.model(torch.tensor([ids], device=self.device)).logits[0].float()

    def score(self, prompt: str, word: str) -> tuple[float, int, str]:
        """(probability in %, rank of the first token, top guess) for ' word' after prompt."""
        prompt_ids = self.tok(prompt).input_ids  # includes <bos> for models that use one
        word_ids = self.tok(" " + word, add_special_tokens=False).input_ids
        logits = self.next_logits(prompt_ids + word_ids)[len(prompt_ids) - 1 : -1]
        logp = logits.log_softmax(-1)
        prob = logp[torch.arange(len(word_ids)), torch.tensor(word_ids)].sum().exp().item()
        first = logits[0]
        rank = int((first > first[word_ids[0]]).sum()) + 1
        return prob * 100, rank, self.top_word(prompt_ids, int(first.argmax()))

    def top_word(self, prompt_ids: list[int], first: int, max_tokens: int = 4) -> str:
        """Extend the top next token greedily until the word ends, e.g. ' off' + 'ice'."""
        ids = [first]
        while len(ids) < max_tokens and self.tok.decode(ids).strip()[-1:].isalnum():
            nxt = int(self.next_logits(prompt_ids + ids)[-1].argmax())
            added = self.tok.decode(ids + [nxt])[len(self.tok.decode(ids)) :]
            if not added[:1].isalnum():
                break
            ids.append(nxt)
        word = self.tok.decode(ids)
        return word.strip() or repr(word)

    def close(self) -> None:
        del self.model
        gc.collect()
        if self.device == "mps":
            torch.mps.empty_cache()
        elif self.device == "cuda":
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="+", choices=sorted(MODELS), default=DEFAULT_MODELS)
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    args = parser.parse_args()
    load_env(REPO_DIR / ".env")

    with CSV_FILE.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields, rows = list(reader.fieldnames or []), list(reader)
    if not rows:
        sys.exit(f"No puns in {CSV_FILE}; run scripts/make_pun_csv.py first.")

    # Fail early, before any model loads, if a gated model's license hasn't been accepted.
    for key in args.models:
        try:
            hf_hub_download(MODELS[key], "config.json")
        except OSError as e:  # GatedRepoError, no network (both are OSErrors)
            sys.exit(
                f"Can't access {MODELS[key]} ({type(e).__name__}). If it's gated, accept "
                f"its license at https://huggingface.co/{MODELS[key]} and check HF_TOKEN."
            )

    template = pun_prompt({row["id"] for row in rows})
    PROMPT_FILE.write_text(template + "\n", encoding="utf-8")
    prompts = {"plain": "{text}", "pun": template}
    print(f"Scoring {len(rows)} puns on {', '.join(args.models)} ({args.device}, {args.dtype}).")
    print(f"The 'pun' prompt is saved in {PROMPT_FILE.relative_to(REPO_DIR)}.")

    for key in args.models:
        start = time.time()
        scorer = Scorer(MODELS[key], args.device, getattr(torch, args.dtype))
        print(f"\n{MODELS[key]}: loaded in {time.time() - start:.0f} s")
        if key == "gemma2":
            prob, rank, top = scorer.score(CHECK[0], CHECK[1])
            ok = "OK" if abs(prob - CHECK[2]) < 1 else "MISMATCH"
            print(
                f"  check: scarecrow -> {CHECK[1]!r} {prob:.1f}% (circuit-tracer: {CHECK[2]}%) {ok}"
            )
        for version, prompt in prompts.items():
            start = time.time()
            for row in rows:
                prob, rank, top = scorer.score(
                    prompt.replace("{text}", row["text"]), row["punchline"]
                )
                row[f"{key}_{version}_prob"] = f"{prob:.4g}"
                row[f"{key}_{version}_rank"] = str(rank)
                row[f"{key}_{version}_top"] = top
            print(f"  {version}: {len(rows)} puns in {time.time() - start:.0f} s")
        scorer.close()
        # Model columns go after the others, always in MODELS order.
        model_cols = [
            f"{k}_{v}_{x}" for k in MODELS for v in prompts for x in ("prob", "rank", "top")
        ]
        fields = [c for c in fields if c not in model_cols] + [
            c for c in model_cols if c in rows[0]
        ]
        # Save after each model, so a later failure keeps the finished ones.
        with CSV_FILE.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print(f"\nSaved to {CSV_FILE.relative_to(REPO_DIR)}")


if __name__ == "__main__":
    main()
