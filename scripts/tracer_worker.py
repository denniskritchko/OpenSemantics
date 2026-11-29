"""Keep a circuit-tracer model loaded and build attribution graphs on request over local HTTP.

Runs under circuit-tracer's own venv (see scripts/tracer_worker.sh), not OpenSemantics' venv. The
OpenSemantics API calls it; it writes graph files into data/processed/graphs/, where the API reads them.

Mirrors the `circuit-tracer attribute` CLI (circuit_tracer/__main__.py in
https://github.com/safety-research/circuit-tracer), but loads the model once instead of per prompt.

  GET  /health -> {"ready", "busy", "model", "transcoder_set", "typical_seconds", "job"}
       "job" (while tracing) has the current stage, feature progress, and an estimated time left.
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
import os
import re
import statistics
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.utils.create_graph_files import create_graph_files
from circuit_tracer.utils.hf_utils import load_transcoder_from_hub

REPO_DIR = Path(__file__).resolve().parents[1]
SLUG_RE = re.compile(r"^[A-Za-z0-9_-]+$")
TOP_K = 10
# Used for time estimates until this machine has finished a trace of its own.
DEFAULT_TIMING = {"total": 120.0, "post": 30.0}

log = logging.getLogger("tracer_worker")


def default_device() -> str:
    """The GPU if there is one: CUDA (NVIDIA), then MPS (Apple silicon); otherwise the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_env_file(path: Path) -> None:
    """Read KEY=value lines (e.g. HF_TOKEN) from the repo's .env; variables already set win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and not key.lstrip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class Tracer:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.graph_dir = Path(args.graph_dir).resolve()
        self.graph_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.graph_dir / "graph-metadata.json"
        self.device = torch.device(args.device)
        self.dtype = getattr(torch, args.dtype)
        self.lock = threading.Lock()
        self.model = None
        self.model_name = None
        # The running trace: stage ("model" -> "features" -> "saving") and feature progress.
        self.job: dict | None = None
        # Past traces' {"total", "post"} seconds; "post" is everything after feature attribution.
        self.timings = [e["timing"] for e in self._read_index() if "timing" in e]
        self._watch_attribution()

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
        with self.lock:
            start = time.time()
            self.job = {"started_at": start, "stage": "model", "stage_started_at": start, "done": 0, "total": 0}
            try:
                target_token, predictions = self._trace(prompt, slug, target)
            finally:
                job, self.job = self.job, None
            end = time.time()
            post = end - job["stage_started_at"] if job["stage"] == "saving" else DEFAULT_TIMING["post"]
            timing = {"total": round(end - start, 1), "post": round(post, 1)}
            self.timings.append(timing)
            self._annotate_index(slug, target=target_token, predictions=predictions, timing=timing)
        log.info("Traced %s in %.1fs", slug, timing["total"])
        return {"slug": slug, "seconds": timing["total"], "target": target_token}

    def _trace(self, prompt: str, slug: str, target: str | None) -> tuple[str | None, list[dict]]:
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
            verbose=True,  # phase timings in the worker log
        )
        create_graph_files(
            graph_or_path=graph,
            slug=slug,
            output_path=str(self.graph_dir),
            node_threshold=0.8,
            edge_threshold=0.98,
            device=self.device,
        )
        # The model stays loaded between requests, so hand back attribution's scratch memory.
        del graph
        gc.collect()
        if self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cuda":
            torch.cuda.empty_cache()
        return target_token, predictions

    def status(self) -> dict:
        typical = self._typical()
        status = {
            "ready": self.model is not None,
            "busy": self.lock.locked(),
            "model": self.model_name,
            "transcoder_set": self.args.transcoder_set,
            "typical_seconds": round(typical["total"]),
            "job": None,
        }
        job = dict(self.job) if self.job else None
        if job:
            now = time.time()
            status["job"] = {
                "stage": job["stage"],
                "done": job["done"],
                "total": job["total"],
                "elapsed": round(now - job["started_at"], 1),
                "eta_seconds": round(self._eta(job, typical, now), 1),
            }
        return status

    def _typical(self) -> dict:
        """Median timings of the last few traces (attribution time barely depends on the prompt)."""
        recent = self.timings[-5:]
        if not recent:
            return dict(DEFAULT_TIMING)
        return {k: statistics.median(t[k] for t in recent) for k in ("total", "post")}

    @staticmethod
    def _eta(job: dict, typical: dict, now: float) -> float:
        stage_elapsed = now - job["stage_started_at"]
        if job["stage"] == "features" and job["total"] and job["done"] >= 0.05 * job["total"]:
            # Feature attribution runs in equal-sized batches, so extrapolate its own pace.
            left = stage_elapsed * (job["total"] - job["done"]) / job["done"]
            return left + typical["post"]
        if job["stage"] == "saving":
            return max(0.0, typical["post"] - stage_elapsed)
        return max(0.0, typical["total"] - (now - job["started_at"]))

    def _set_stage(self, stage: str) -> None:
        if self.job:
            self.job.update(stage=stage, stage_started_at=time.time())

    def _watch_attribution(self) -> None:
        """Follow circuit-tracer's slow step, Phase 4 (feature attribution), through its tqdm bar.

        The bar (circuit_tracer/attribution/attribute_transformerlens.py, "Feature influence
        computation") is created when Phase 4 starts, counts feature nodes, and is closed when it
        ends, so the module's `tqdm` is swapped for a subclass that reports all three here. (Adding a
        handler to circuit-tracer's "attribution" logger instead would switch its logging off: it
        only logs phases when that logger has no handlers.) Tested with circuit-tracer 61bb62f; if a
        later version moves the bar, tracing still works and the web app falls back to estimates.
        """
        try:
            import circuit_tracer.attribution.attribute_transformerlens as attribute_tl

            base_tqdm = attribute_tl.tqdm
        except (ImportError, AttributeError):
            log.warning("Can't follow this circuit-tracer version's progress; showing time estimates only.")
            return
        tracer = self

        class CountingTqdm(base_tqdm):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                tracer._set_stage("features")
                if tracer.job:
                    tracer.job.update(done=0, total=kwargs.get("total") or 0)

            def update(self, n=1):
                if tracer.job:
                    tracer.job["done"] += n
                return super().update(n)

            def close(self):
                # tqdm also calls close() on garbage collection; only the first one ends Phase 4.
                if tracer.job and tracer.job["stage"] == "features":
                    tracer._set_stage("saving")
                return super().close()

        attribute_tl.tqdm = CountingTqdm

    def _read_index(self) -> list[dict]:
        if not self.index_path.exists():
            return []
        return json.loads(self.index_path.read_text())["graphs"]

    def _annotate_index(self, slug: str, **fields) -> None:
        """Record our extras (punchline target, top guesses, timing) on circuit-tracer's entry."""
        graphs = self._read_index()
        for entry in graphs:
            if entry["slug"] == slug:
                entry.update(fields)
        self.index_path.write_text(json.dumps({"graphs": graphs}, indent=2))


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
            self._send(200, tracer.status())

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
    parser.add_argument("--graph-dir", default=str(REPO_DIR / "data" / "processed" / "graphs"))
    parser.add_argument("--port", type=int, default=8042)
    parser.add_argument("--transcoder-set", default="gemma")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--offload", default="cpu", choices=["cpu", "disk", "none"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-feature-nodes", type=int, default=7500)
    args = parser.parse_args()
    if args.offload == "none":
        args.offload = None

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    load_env_file(REPO_DIR / ".env")
    if not os.environ.get("HF_TOKEN"):
        log.warning(
            "HF_TOKEN isn't set in %s or the environment. Unless you've run `hf auth login`, "
            "downloading the gated Gemma weights will fail with a 401.",
            REPO_DIR / ".env",
        )
    tracer = Tracer(args)
    log.info("Graphs are saved to %s", tracer.graph_dir)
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
