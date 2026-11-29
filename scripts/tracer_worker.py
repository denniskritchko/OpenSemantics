"""Keep a circuit-tracer model loaded and build attribution graphs on request over local HTTP.

Runs under circuit-tracer's own venv (see scripts/tracer_worker.sh), not OpenSemantics' venv. The
OpenSemantics API calls it; it writes graph files into data/processed/graphs/, where the API reads them.

Mirrors the `circuit-tracer attribute` CLI (circuit_tracer/__main__.py in
https://github.com/safety-research/circuit-tracer), but loads the model once instead of per prompt.

  GET  /health -> {"ready", "busy", "model", "transcoder_set"}
  POST /trace  {"prompt", "slug", "target"?} -> {"slug", "seconds", "target"}
       With "target" (a punchline word), the graph explains only that token. Pruning weights each
       output by its probability (circuit_tracer/graph.py, prune_graph), so tracing an unlikely
       punchline alongside the model's top guesses would prune its circuit away.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.utils.create_graph_files import create_graph_files
from circuit_tracer.utils.hf_utils import load_transcoder_from_hub

SLUG_RE = re.compile(r"^[A-Za-z0-9_-]+$")
TOP_K = 10

log = logging.getLogger("tracer_worker")


class Tracer:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.graph_dir = Path(args.graph_dir).resolve()
        self.graph_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(args.device)
        self.dtype = getattr(torch, args.dtype)
        self.lock = threading.Lock()
        self.model = None
        self.model_name = None

    def load(self) -> None:
        start = time.time()
        transcoder, config = load_transcoder_from_hub(
            self.args.transcoder_set, device=self.device, dtype=self.dtype, lazy_decoder=True
        )
        self.model_name = config.get("model_name")
        self.model = ReplacementModel.from_pretrained_and_transcoders(
            self.model_name, transcoder, device=self.device, dtype=self.dtype
        )
        log.info("Loaded %s in %.0fs; ready on port %d", self.model_name, time.time() - start, self.args.port)

    def trace(self, prompt: str, slug: str, target: str | None) -> dict:
        start = time.time()
        with self.lock:
            model = self.model
            input_ids = model.ensure_tokenized(prompt)
            with torch.no_grad():
                logits = model(input_ids.unsqueeze(0))[0, -1].float()
            probs = torch.softmax(logits, dim=-1)
            top = torch.topk(probs, TOP_K)
            predictions = [
                {"token": model.tokenizer.decode([i]), "prob": round(p, 5)}
                for p, i in zip(top.values.tolist(), top.indices.tolist())
            ]

            targets = None
            target_token = None
            if target:
                # A punchline word follows a space, and Gemma's tokens carry that leading space.
                target_token = " " + target.strip()
                ids = model.tokenizer.encode(target_token, add_special_tokens=False)
                if len(ids) != 1:
                    pieces = [model.tokenizer.decode([i]) for i in ids]
                    raise ValueError(
                        f"{target.strip()!r} is {len(ids)} tokens for this model ({pieces}); "
                        "use a single-token word, or its first piece."
                    )
                targets = torch.tensor(ids)

            graph = attribute(
                prompt=prompt,
                model=model,
                attribution_targets=targets,
                max_n_logits=TOP_K,
                desired_logit_prob=0.95,
                batch_size=self.args.batch_size,
                offload=self.args.offload,
                max_feature_nodes=self.args.max_feature_nodes,
                verbose=True,
            )
            create_graph_files(
                graph_or_path=graph,
                slug=slug,
                output_path=str(self.graph_dir),
                node_threshold=0.8,
                edge_threshold=0.98,
                device=self.device,
            )
            self._annotate_index(slug, target_token, predictions)
            # The model stays loaded between requests, so hand back attribution's scratch memory.
            del graph
            gc.collect()
            if self.device.type == "mps":
                torch.mps.empty_cache()
            elif self.device.type == "cuda":
                torch.cuda.empty_cache()
        seconds = round(time.time() - start, 1)
        log.info("Traced %s in %.1fs", slug, seconds)
        return {"slug": slug, "seconds": seconds, "target": target_token}

    def _annotate_index(self, slug: str, target: str | None, predictions: list[dict]) -> None:
        """Record the punchline target and the model's own top guesses next to circuit-tracer's entry."""
        index_path = self.graph_dir / "graph-metadata.json"
        index = json.loads(index_path.read_text())
        for entry in index["graphs"]:
            if entry["slug"] == slug:
                entry["target"] = target
                entry["predictions"] = predictions
        index_path.write_text(json.dumps(index, indent=2))


def make_handler(tracer: Tracer):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/health":
                return self._send(404, {"error": "not found"})
            self._send(
                200,
                {
                    "ready": tracer.model is not None,
                    "busy": tracer.lock.locked(),
                    "model": tracer.model_name,
                    "transcoder_set": tracer.args.transcoder_set,
                },
            )

        def do_POST(self):
            if self.path != "/trace":
                return self._send(404, {"error": "not found"})
            if tracer.model is None:
                return self._send(503, {"error": "model is still loading"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                prompt, slug, target = body["prompt"], body["slug"], body.get("target")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("prompt must be a non-empty string")
                if not isinstance(slug, str) or not SLUG_RE.match(slug):
                    raise ValueError("slug may only contain letters, digits, '-' and '_'")
                result = tracer.trace(prompt, slug, target or None)
            except (KeyError, ValueError, json.JSONDecodeError) as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:  # surface model errors (e.g. out of memory) to the API
                log.exception("trace failed")
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            self._send(200, result)

        def log_message(self, fmt, *args):
            log.debug(fmt, *args)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--graph-dir", required=True)
    parser.add_argument("--port", type=int, default=8042)
    parser.add_argument("--transcoder-set", default="gemma")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--offload", default="cpu", choices=["cpu", "disk", "none"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-feature-nodes", type=int, default=7500)
    args = parser.parse_args()
    if args.offload == "none":
        args.offload = None

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tracer = Tracer(args)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(tracer))
    # Serve /health while the model loads so the web app can show "loading".
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log.info("Loading %s on %s (%s)...", args.transcoder_set, args.device, args.dtype)
    tracer.load()
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
