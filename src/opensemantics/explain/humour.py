"""Explain a joke and its attribution graph in plain language, by asking Claude (Anthropic's API).

Given a joke and, optionally, the circuit-tracer graph of it, Claude says what the pun is and why
it's funny, and describes in plain language what the graph suggests about how the model reached
the punchline. The graph summary sent is compact (about 40 nodes) and the answer is a few
sentences, so each explanation costs about a cent.

Caveat, shown in the UI too: the graph is an approximation of the model (a replacement model with
error terms), and Claude's reading of it is an interpretation; neither is guaranteed to reflect the
model's actual internal computation.

Credentials: ANTHROPIC_API_KEY in the environment or in the repo's .env file, or an `ant auth login`
profile. Source for the request shape (structured outputs, effort, server-side refusal fallbacks):
Anthropic's Claude API documentation, https://platform.claude.com/docs.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

import anthropic

from opensemantics.explain import circuits

MODEL = "claude-opus-5-5"
# A brief explanation doesn't need deep reasoning; "low" keeps it quick and cheap.
EFFORT = "low"
REPO_DIR = Path(__file__).resolve().parents[3]
GRAPH_NODES = 40  # how much of the graph to summarize for Claude

SYSTEM = """You explain jokes for a research tool that visualizes how a small language model
(Gemma-2-2B) processes puns, for readers who don't know how language models work.

Identify the word or phrase the pun hinges on and the meanings (or sound-alike words) it plays on,
and say briefly why it's funny. If the text isn't a pun, say what it is instead of inventing one.

When an attribution graph summary is given, also describe what it suggests about how the model
arrived at the punchline: which input words matter most, and whether the influence runs through
early, middle or late layers. Feature meanings aren't available, so don't guess what a feature
represents; refer to features by layer and by the word they sit on. Use only the numbers given,
and say "the graph suggests", not "the model does": the graph is an approximation.

Be brief: one or two short sentences per field, plain words, no jargon beyond "layer" and
"feature", no preamble. Don't quote feature IDs, weights or other raw numbers; describe strength in
words ("strongly", "slightly"). Percentages for the model's guesses are fine."""

# The fields the widget shows; structured outputs guarantee the reply matches this schema.
SCHEMA = {
    "type": "object",
    "properties": {
        "pun_word": {
            "type": "string",
            "description": "The word or phrase the pun hinges on, as written; empty if none.",
        },
        "kind": {
            "type": "string",
            "enum": ["sound-alike", "double meaning", "other wordplay", "not a pun"],
            "description": "sound-alike: a word standing in for a similar-sounding one "
            "(orifice/office). double meaning: one word with two senses (field).",
        },
        "meanings": {
            "type": "array",
            "items": {"type": "string"},
            "description": "The readings the pun plays on, one short phrase each.",
        },
        "explanation": {"type": "string", "description": "Why it's funny, 1-2 sentences."},
        "network": {
            "type": "string",
            "description": "What the graph suggests about how the model reached the punchline, "
            "2-3 sentences; empty if no graph was given.",
        },
    },
    "required": ["pun_word", "kind", "meanings", "explanation", "network"],
    "additionalProperties": False,
}


class ExplainError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


NO_CREDENTIALS = (
    "No Claude API credentials. Add ANTHROPIC_API_KEY=... to the .env file, or run "
    "`ant auth login`, then try again."
)


def _load_env() -> None:
    """Read ANTHROPIC_* settings from the repo's .env, which uvicorn doesn't load by itself."""
    env = REPO_DIR / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            m = re.match(r"\s*(ANTHROPIC_[A-Z_]+)\s*=\s*(.*)", line)
            if m:
                os.environ.setdefault(m[1], m[2].strip().strip("\"'"))


def _client() -> anthropic.Anthropic:
    # Built per request (cheap), so a key added to .env works without restarting the API.
    _load_env()
    return anthropic.Anthropic()


def _layer_band(layer: int | None) -> str:
    if layer is None:
        return ""
    return "early" if layer < 9 else "middle" if layer < 18 else "late"  # Gemma-2-2B: 26 layers


def graph_summary(slug: str) -> str:
    """A compact plain-text summary of a circuit-tracer graph for Claude to read."""
    g = circuits.load_graph(slug, max_nodes=GRAPH_NODES, max_links=GRAPH_NODES * 5)
    nodes = {n["id"]: n for n in g["nodes"]}

    def name(n: dict) -> str:
        if n["kind"] == "token":
            return f"input word {n['label'].strip()!r}"
        if n["kind"] == "feature":
            word = n["token"].strip()
            return f"feature {n['label']} ({_layer_band(n['layer'])} layer, on {word!r})"
        if n["kind"] == "error":
            return f"unexplained error node (layer {n['layer']}, on {n['token'].strip()!r})"
        return f"output {n['label'].strip()!r}"

    lines = [f"Prompt tokens: {' | '.join(t for t in g['prompt_tokens'] if t != '<bos>')}"]
    outputs = [n for n in g["nodes"] if n["kind"] == "logit"]
    target = next((n for n in outputs if g["target"] and n["label"] == g["target"]), None)
    if target:
        lines.append(f"Graph explains the punchline {target['label'].strip()!r} "
                     f"(probability {target['prob']:.1%}).")
    else:
        lines.append("Graph explains the model's top guesses.")
    preds = g.get("predictions") or [{"token": n["label"], "prob": n["prob"]} for n in outputs]
    lines.append("Model's top next-word guesses: " + ", ".join(
        f"{p['token'].strip()!r} {p['prob']:.1%}" for p in preds[:5]))

    # circuit-tracer's cumulative influence: lower means more important.
    ranked = sorted((n for n in g["nodes"] if n["influence"] is not None), key=lambda n: n["influence"])
    words = [n for n in ranked if n["kind"] == "token" and n["label"] != "<bos>"][:5]
    lines.append("Most influential input words: " + ", ".join(repr(n["label"].strip()) for n in words))
    feats = [n for n in ranked if n["kind"] == "feature"][:8]
    lines.append("Most influential features:")
    lines += [f"- {name(n)}, activation {n['activation']:.1f}" for n in feats]
    last = max(n["ctx"] for n in g["nodes"] if n["kind"] == "token")
    earlier = [n for n in ranked if n["kind"] == "feature" and n["ctx"] < last][:4]
    if earlier:
        lines.append("Most influential features on earlier words:")
        lines += [f"- {name(n)}, activation {n['activation']:.1f}" for n in earlier]
    errors = sum(n["kind"] == "error" for n in g["nodes"])
    lines.append(f"Unexplained error nodes among the {len(g['nodes'])} nodes shown: {errors}.")

    if target:
        into = sorted((lk for lk in g["links"] if lk["target"] == target["id"]),
                      key=lambda lk: -abs(lk["weight"]))[:6]
        if into:
            lines.append(f"Strongest direct effects on {target['label'].strip()!r} "
                         "(positive pushes toward it, negative away):")
            lines += [f"- {name(nodes[lk['source']])}: {lk['weight']:+.1f}"
                      for lk in into if lk["source"] in nodes]
    return "\n".join(lines)


def explain(joke: str, slug: str | None = None) -> dict:
    """{"pun_word", "kind", "meanings", "explanation", "network", "model", "used_graph"} for
    `joke`, reading the graph `slug` if given. Repeats are cached."""
    return dict(_explain(" ".join(joke.split()), slug))


@lru_cache(maxsize=256)
def _explain(joke: str, slug: str | None) -> tuple:
    content = f"Joke:\n{joke}"
    if slug:
        content += f"\n\nAttribution graph summary:\n{graph_summary(slug)}"
    try:
        response = _client().beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
            # If a safety classifier declines, retry on Anthropic's recommended fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.CredentialsError as e:  # a configured profile that can't be read
        raise ExplainError(503, NO_CREDENTIALS) from e
    except TypeError as e:  # the SDK raises this when it finds no credentials at all
        if "authentication" in str(e):
            raise ExplainError(503, NO_CREDENTIALS) from e
        raise
    except anthropic.AuthenticationError as e:
        raise ExplainError(503, "The Claude API rejected the API key in .env.") from e
    except anthropic.RateLimitError as e:
        raise ExplainError(429, "Claude's rate limit was hit. Try again in a minute.") from e
    except anthropic.APIStatusError as e:
        raise ExplainError(502, f"The Claude API returned an error: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise ExplainError(503, "Couldn't reach the Claude API. Check the connection.") from e

    if response.stop_reason == "refusal":
        raise ExplainError(422, "Claude declined to explain this text.")
    text = next((b.text for b in response.content if b.type == "text"), None)
    if response.stop_reason == "max_tokens" or text is None:
        raise ExplainError(502, "Claude's answer was cut off. Try again.")
    result = json.loads(text)
    result["model"] = response.model
    result["used_graph"] = slug
    # A tuple of pairs so lru_cache hands out an immutable copy.
    return tuple(result.items())
