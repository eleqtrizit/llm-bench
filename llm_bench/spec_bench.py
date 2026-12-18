#!/usr/bin/env python3
"""llm-bench: benchmark tok/s on any OpenAI-compatible server.

Benchmarks generation throughput (tok/s) at prompt/context lengths of
2, 8, 32, 64, 128 and 200 kilotokens (or override with ``--ctx``). Runs
use 1, 2, 4, 8, or 16 threads per run (``--parallel``); every run prints
one row, and multithreaded rows report batch-level wall-clock rates.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import random
import sys
import termios
import time
import tty
import urllib.error
import urllib.request
from typing import Dict, List

DEFAULT_CTX_OPTIONS = [2, 8, 32, 64, 128, 200]

# The smallest measurable context size, in kilotokens. Runs below this floor
# only exercise the decode path with no real prefill work.
MIN_CTX_K = 2

# Threads per run accepted by --parallel. Level 1 is a single request;
# higher levels run that many streaming requests at once for every
# context/task combination and report batch wall-clock rates in one row.
PARALLEL_OPTIONS = (1, 2, 4, 8, 16)

# Prometheus metrics used for server-reported throughput numbers. The
# bench snapshots /metrics before and after each single-request run and reads
# the deltas, so every number comes from the server's own accounting. SGLang
# and vLLM expose the same histogram shapes under different prefixes, so
# metric names are built per detected engine.
METRIC_BASES = (
    "prompt_tokens_total",
    "generation_tokens_total",
    "time_to_first_token_seconds_sum",
    "time_to_first_token_seconds_count",
    "e2e_request_latency_seconds_sum",
    "e2e_request_latency_seconds_count",
)
METRIC_ROLES = (
    "prompt_tokens",
    "gen_tokens",
    "ttft_sum",
    "ttft_count",
    "e2e_sum",
    "e2e_count",
)
METRIC_BASE_BY_ROLE = dict(zip(METRIC_ROLES, METRIC_BASES))

# Engines that expose /metrics and the Prometheus family prefix each uses.
ENGINE_METRIC_PREFIXES = {"sglang": "sglang:", "vllm": "vllm:"}
DEFAULT_ENGINE = "sglang"

# SGLang metric names, kept for the default path and existing callers.
METRIC_PROMPT_TOKENS = "sglang:prompt_tokens_total"
METRIC_GEN_TOKENS = "sglang:generation_tokens_total"
METRIC_TTFT_SUM = "sglang:time_to_first_token_seconds_sum"
METRIC_TTFT_COUNT = "sglang:time_to_first_token_seconds_count"
METRIC_E2E_SUM = "sglang:e2e_request_latency_seconds_sum"
METRIC_E2E_COUNT = "sglang:e2e_request_latency_seconds_count"
REQUIRED_METRICS = (
    METRIC_PROMPT_TOKENS,
    METRIC_GEN_TOKENS,
    METRIC_TTFT_SUM,
    METRIC_TTFT_COUNT,
    METRIC_E2E_SUM,
    METRIC_E2E_COUNT,
)
METRICS_POLL_INTERVAL_S = 0.5
METRICS_POLL_DEADLINE_S = 10.0
METRICS_SNAPSHOT_RETRIES = 5

# TensorFold serves no /metrics endpoint; it attaches an engine telemetry
# block to every completion response instead. The block is named after the
# engine ("tensorfold") and carries its own prefill/decode accounting.
TENSORFOLD_ENGINE = "tensorfold"

# Flare serves Prometheus counters under the ``flare_`` family prefix but no
# TTFT/E2E latency histograms, and attaches llama.cpp-style ``timings``
# (including ``draft_n`` and ``draft_n_accepted``) to each streaming response.
FLARE_ENGINE = "flare"
FLARE_METRIC_PREFIX = "flare_"


def metric_prefix(engine: str = DEFAULT_ENGINE) -> str:
    """Return the Prometheus family prefix for a detected engine.

    Args:
        engine: Engine name from :func:`detect_engine`; an empty string
            means the engine is unknown and the SGLang prefix is used.

    Returns:
        The metric-name prefix, for example ``"vllm:"``; engines with an
        unknown prefix fall back to SGLang.
    """
    return ENGINE_METRIC_PREFIXES.get(engine or DEFAULT_ENGINE, "sglang:")


def metric_full_names(engine: str = DEFAULT_ENGINE) -> Dict[str, str]:
    """Map metric roles to fully qualified Prometheus names for an engine.

    Args:
        engine: Engine name from :func:`detect_engine`.

    Returns:
        A mapping from role (for example ``"ttft_sum"``) to the metric name
        the engine serves, for example ``"vllm:time_to_first_token_seconds_sum"``.
    """
    prefix = metric_prefix(engine)
    return {role: prefix + base for role, base in METRIC_BASE_BY_ROLE.items()}


TASKS: Dict[str, str] = {
    "code": "Write a Python Snake game.",
    "prose": "Write me a poem about Agents and LLMs.",
}
DEFAULT_GEN_TOKENS = 256
DEFAULT_TIMEOUT = 600

# Approximate words per BPE token for FILLER_WORDS, calibrated across
# modern 128k+ vocabularies so ctx_k * 1024 lands close to the target length.
WORDS_PER_TOKEN = 0.715

# Curated vocabulary for context padding. Drawing independently from ~800
# distinct words keeps n-gram diversity high so disk-backed embedding caches
# (such as Engram tables) are exercised realistically rather than staying hot
# on a tiny repeating phrase.
FILLER_WORDS: tuple[str, ...] = (
    "amber", "anchor", "apple", "apron", "arbor", "arch", "arctic", "arena",
    "arrow", "aspen", "atlas", "atoll", "autumn", "avalanche", "avenue", "azure",
    "badger", "bale", "bamboo", "banjo", "banner", "banyan", "barley", "barn",
    "barrel", "basalt", "basin", "basket", "bayou", "beacon", "beaker", "beaver",
    "beech", "beetle", "belfry", "bellows", "bench", "berry", "berth", "birch",
    "bison", "blade", "blizzard", "blossom", "bluff", "board", "boat", "bobcat",
    "boiler", "boulder", "bounty", "bramble", "branch", "brass", "breeze", "brick",
    "bridge", "bridle", "brine", "brook", "brush", "bucket", "buckle", "budget",
    "buffer", "bugle", "builder", "bundle", "buoy", "burrow", "bushel", "button",
    "cabin", "cable", "cactus", "cairn", "calico", "camel", "camera", "campus",
    "canal", "canary", "candle", "canopy", "canyon", "canvas", "caper", "capsule",
    "caravan", "carbon", "cargo", "carpet", "carriage", "carrot", "carton", "carving",
    "cascade", "cashew", "castle", "catalog", "cavern", "cedar", "cellar", "cement",
    "census", "ceramic", "chalet", "chalk", "chamber", "channel", "chapel", "chapter",
    "charcoal", "chariot", "charter", "chasm", "chassis", "cherry", "chestnut", "chimney",
    "chisel", "chorus", "cider", "cinder", "cinema", "cipher", "circle", "circuit",
    "cistern", "citadel", "citrus", "clasp", "clause", "clay", "clearing", "cliff",
    "climate", "clipper", "cloak", "clock", "cloister", "cloud", "clover", "cluster",
    "coach", "coal", "coast", "cobalt", "cobble", "cockpit", "cocoa", "coconut",
    "codex", "coffee", "coffer", "coil", "collar", "column", "comet", "compass",
    "conduit", "conifer", "console", "convoy", "copper", "coral", "cord", "cornet",
    "corridor", "corsair", "cottage", "cotton", "cougar", "council", "counter", "county",
    "courier", "course", "court", "cove", "cradle", "craft", "crane", "crater",
    "crayon", "creek", "crest", "cricket", "crimson", "crocus", "crop", "crossbow",
    "crown", "crucible", "cruiser", "crystal", "cubicle", "culvert", "cupola", "curfew",
    "current", "curtain", "cushion", "custom", "cutlass", "cyclone", "cylinder", "cypress",
    "adapter", "address", "algebra", "algorithm", "allocator", "amplifier", "analog", "analyst",
    "antenna", "aperture", "archive", "array", "artifact", "assembler", "atomic", "auditor",
    "azimuth", "backend", "backup", "balance", "ballast", "bandwidth", "barcode", "barrier",
    "battery", "bearing", "benchmark", "binary", "binding", "biopsy", "bitmap", "blender",
    "block", "blueprint", "boolean", "bootstrap", "bracket", "breaker", "broadcast", "browser",
    "busbar", "bytecode", "cabinet", "cache", "cadence", "caliper", "calliper", "capacitor",
    "capture", "carrier", "cartridge", "catalyst", "cathode", "celestial", "centrifuge", "checksum",
    "chipset", "chrome", "chronicle", "circuitry", "clamp", "client", "closure", "coaxial",
    "codec", "collector", "collimator", "command", "commit", "compact", "compiler", "component",
    "composite", "compound", "compressor", "compute", "concave", "condenser", "conductor", "config",
    "connector", "constant", "container", "context", "contour", "contract", "control", "converter",
    "coolant", "coordinate", "copier", "coupler", "coverage", "crank", "crawler", "cursor",
    "daemon", "dashboard", "database", "datagram", "datum", "debugger", "decimal", "decoder",
    "default", "deferred", "deflector", "delegate", "delta", "density", "deploy", "derived",
    "detector", "device", "diagram", "dial", "diaphragm", "diffract", "digest", "digital",
    "diode", "dipole", "directory", "dispatch", "display", "distance", "divider", "docker",
    "document", "domain", "doppler", "dosage", "draft", "drain", "driver", "droplet",
    "duplex", "duration", "dynamo", "eclipse", "editor", "element", "elevator", "ellipse",
    "emitter", "encoder", "endpoint", "engine", "enigma", "entropy", "envelope", "epoch",
    "equator", "equinox", "erosion", "escape", "ethernet", "evaporate", "event", "excerpt",
    "executor", "exhaust", "exponent", "exporter", "extract", "fabric", "facade", "factor",
    "factory", "fallback", "fathom", "feature", "feedback", "ferrite", "fiber", "field",
    "filament", "filter", "firmware", "fission", "fixture", "flange", "flash", "flight",
    "flipflop", "floater", "flow", "fluid", "flux", "flywheel", "focus", "folder",
    "foliage", "footprint", "force", "forecast", "forge", "format", "formula", "forward",
    "fossil", "foundry", "fractal", "fraction", "fragment", "frame", "freezer", "freight",
    "frequency", "friction", "frigate", "frontier", "fulcrum", "function", "furnace", "fusion",
    "gadget", "galaxy", "gallery", "galley", "gambit", "gantry", "garage", "garden",
    "garland", "garment", "garnet", "garrison", "gasket", "gateway", "gauge", "gazebo",
    "gazelle", "gearbox", "gecko", "geyser", "gibbon", "gimbal", "ginger", "girder",
    "glacier", "glade", "glider", "glimmer", "globe", "glossary", "glove", "goblet",
    "gondola", "gopher", "gorge", "gossamer", "governor", "gradient", "grain", "granary",
    "granite", "grapple", "gravel", "gravity", "grease", "grid", "griddle", "griffin",
    "grinder", "gripper", "grotto", "ground", "grove", "grumble", "guardian", "guild",
    "guitar", "gulch", "gully", "gunwale", "gusset", "gutter", "habitat", "hacksaw",
    "halcyon", "halibut", "hallway", "halyard", "hamlet", "hammer", "hammock", "hamper",
    "handbook", "handle", "hangar", "harbor", "hardware", "harmony", "harness", "harpoon",
    "harvest", "hatch", "hatchet", "haven", "hawthorn", "hazard", "hazel", "header",
    "headland", "hearth", "heather", "hedgerow", "helipad", "helium", "helix", "helmet",
    "hemlock", "herald", "herbal", "heritage", "hermit", "heron", "hexagon", "hickory",
    "highway", "hillside", "hinge", "hinterland", "history", "hobnail", "hoist", "holster",
    "homestead", "honeycomb", "horizon", "hornet", "hostel", "hourglass", "housing", "hover",
    "huddle", "hull", "hummock", "hundred", "hurdle", "hurricane", "husk", "hydrant",
    "hydrate", "hydrofoil", "hyena", "hymnal", "hyphen", "iceberg", "icicle", "iguana",
    "image", "impala", "impeller", "implant", "import", "impulse", "incense", "incline",
    "income", "index", "indigo", "inertia", "infantry", "infix", "inflow", "ingot",
    "inland", "inlet", "inning", "input", "inquiry", "insect", "insert", "insight",
    "insole", "inspector", "install", "instant", "intake", "integer", "intent", "interim",
    "interval", "invoice", "iodine", "ionizer", "iridium", "ironwork", "island", "isobar",
    "isomer", "isotope", "isthmus", "ivory", "jackal", "jacket", "jackpot", "jaguar",
    "jalopy", "jamboree", "janitor", "jasmine", "jasper", "javelin", "jersey", "jester",
    "jetliner", "jetsam", "jetty", "jewel", "jigsaw", "jockey", "joiner", "joint",
    "journal", "journey", "jubilee", "jugular", "jumper", "junction", "juniper", "juror",
    "justice", "kale", "kayak", "keel", "kennel", "kernel", "kerosene", "kestrel",
    "kettle", "keyboard", "keyhole", "keystone", "kiln", "kilobyte", "kimono", "kindling",
    "kinetic", "kingdom", "kiosk", "kipper", "kitchen", "kite", "kitten", "knapsack",
    "kneecap", "knight", "knoll", "knot", "knuckle", "koala", "krill", "krypton",
    "label", "labyrinth", "lacquer", "ladder", "ladle", "lagoon", "lair", "lake",
    "laminate", "lamp", "lamppost", "lance", "lancet", "lander", "landfall", "landfill",
    "landmark", "landscape", "lane", "lantern", "lanyard", "lapel", "laptop", "larch",
    "larder", "lariat", "lark", "larva", "laser", "lasso", "latch", "latency",
    "lateral", "latex", "lath", "lathe", "latitude", "lattice", "launch", "laundry",
    "laurel", "lava", "lavender", "lawn", "lawsuit", "lawyer", "layer", "layout",
    "leach", "leader", "leaflet", "league", "leakage", "leather", "leaven", "lectern",
    "lecture", "ledge", "ledger", "leeward", "legacy", "legend", "legion", "legume",
    "leisure", "lemming", "lemon", "lemur", "length", "lens", "lentil", "leopard",
    "leotard", "lessee", "lesson", "letter", "lettuce", "levee", "level", "lever",
    "lexicon", "liable", "liaison", "liberty", "library", "license", "lichen", "lifeline",
    "lifter", "ligament", "light", "lignite", "lilac", "limbo", "lime", "limestone",
    "limit", "limpet", "linden", "lineage", "linen", "liner", "linger", "lingo",
    "lining", "linkage", "linnet", "linseed", "lintel", "lion", "lipid", "liquid",
    "liquor", "lizard", "llama", "loader", "loaf", "loam", "lobby", "lobe",
    "lobster", "locale", "locket", "lockout", "lockup", "locust", "lodge", "lodging",
    "loft", "logbook", "logger", "logic", "login", "logo", "loiter", "longbow",
    "longing", "lookout", "loom", "loop", "loophole", "loot", "loping", "loris",
    "lotion", "lottery", "lotus", "lounge", "louver", "lowland", "lozenge", "lubricant",
    "lucerne", "luggage", "lugger", "lullaby", "lumber", "lumen", "luminary", "lunar",
    "lunch", "lupine", "lurch", "lure", "luster", "lute", "luxury", "lynx",
)


def build_prompt(
    ctx_k: int, task_prompt: str = "", rng: random.Random | None = None
) -> str:
    """Build a prompt with roughly ``ctx_k`` kilotokens of filler context.

    Words are drawn independently from ``FILLER_WORDS`` on every call so no
    two measured prompts share token-block prefixes (preventing KV-cache
    reuse) and repeated n-grams do not stay artificially hot in disk-backed
    embedding caches.

    Args:
        ctx_k: Context size in kilotokens; 0 produces just the task prompt.
        task_prompt: The generation instruction appended after the filler.
        rng: Optional seeded random source for deterministic prompts in tests.

    Returns:
        The prompt text, padded with random filler words when ``ctx_k > 0``.
    """
    task_prompt = task_prompt or "Write a Python Snake game."
    if ctx_k <= 0:
        return task_prompt
    rng = rng if rng is not None else random.Random()
    n_words = max(1, int(ctx_k * 1024 * WORDS_PER_TOKEN))
    filler = " ".join(rng.choices(FILLER_WORDS, k=n_words))
    return (
        f"Read the following text carefully:\n\n{filler}\n\n"
        f"Now, ignoring the text above entirely, {task_prompt}"
    )


@dataclass(frozen=True)
class RunResult:
    """Measured outcome of one streaming chat completion.

    Attributes:
        prefill_tok_s: Server-reported prefill throughput when available,
            otherwise the TTFT-based estimate; 0.0 when unknowable.
        gen_tok_s: Generation throughput, first token to last.
        prompt_tok: Prompt tokens reported by the server, else 0.
        gen_tok: Generated tokens, server count when available.
        ttft_s: Client-measured time to first payload token.
        source: Which mechanism produced the phase rates: ``timings`` for
            llama.cpp-style server counters, ``usage`` for the TTFT-based
            fallback, ``estimated`` when token counts were chunk-counted,
            ``sglang`` when the rates came from SGLang /metrics deltas, and
            ``tensorfold`` when the rates came from the TensorFold telemetry
            block attached to the completion response.
        draft_acceptance: Fraction of drafted speculative tokens the engine
            accepted, from the TensorFold telemetry block; 0.0 when absent.
        t_start: Client ``perf_counter`` timestamp when the request was sent.
        t_first: Client ``perf_counter`` timestamp of the first payload token.
        t_last: Client ``perf_counter`` timestamp of the last payload token.
            The three timestamps share one clock across threads, so a
            concurrent batch can be measured over its real wall-clock
            windows; all are 0.0 when unknown.
        token_times: Client ``perf_counter`` timestamps for every payload
            token chunk received on this stream, in arrival order. Used by
            :func:`aggregate_batch_rates` to partition concurrent batch wall
            time between prefill and decode without double-counting pauses
            or multi-wave queuing.
    """

    prefill_tok_s: float
    gen_tok_s: float
    prompt_tok: int
    gen_tok: int
    ttft_s: float
    source: str
    draft_acceptance: float = 0.0
    t_start: float = 0.0
    t_first: float = 0.0
    t_last: float = 0.0
    token_times: tuple[float, ...] = ()


def run_completion(
    base_url: str,
    model: str,
    prompt: str,
    gen_tokens: int,
    timeout: int,
    ignore_server_timings: bool = False,
) -> RunResult:
    """Run a single streaming chat completion and time its phases.

    The request streams server-sent events. TTFT is the time to the first
    payload token of any kind, including reasoning deltas from thinking
    models. When the final chunk carries llama.cpp-style ``timings``, those
    server-computed counters are used directly; otherwise prefill tok/s is
    ``prompt_tokens / TTFT``. Token counts prefer the server's ``usage`` and
    fall back to content-chunk counting, which is approximate because chunks
    may carry several tokens.

    Args:
        base_url: Server root, for example ``http://127.0.0.1:8080``.
        model: Model name as served by the endpoint.
        prompt: The user prompt text.
        gen_tokens: Maximum tokens to generate.
        timeout: Request timeout in seconds.
        ignore_server_timings: When True, always compute prefill and decode
            from client-side timing and skip server-reported counters
            (TensorFold, llama.cpp timings).

    Returns:
        A :class:`RunResult` with both phase rates and their provenance.

    Raises:
        RuntimeError: If the server responds but generates no tokens.
        urllib.error.URLError: If the server is unreachable or times out.
    """
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": gen_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()

    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    n_chunk_tokens = 0
    usage: Dict[str, int] | None = None
    timings: Dict[str, float] | None = None
    engine_stats: Dict[str, float] | None = None
    spec_stats: Dict[str, float] = {}
    ttft = 0.0
    t_last = 0.0
    token_times: List[float] = []
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.strip()
            if not line.startswith(b"data:"):
                continue
            prefix = b"data:"
            data = line[len(prefix):].strip()
            if data in (b"", b"[DONE]"):
                continue
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
            if isinstance(chunk.get("tensorfold"), dict):
                engine_stats = chunk["tensorfold"]
            # Draft/accept counters moved to a sibling "speculative" block;
            # older builds carry them inside the tensorfold block itself.
            if isinstance(chunk.get("speculative"), dict):
                spec_stats = chunk["speculative"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                # Reasoning deltas stream before content on thinking models;
                # both signal that prefill finished and generation began.
                # TensorFold names the field reasoning_content, llama.cpp
                # squeezing-style servers use reasoning.
                if (
                    delta.get("content")
                    or delta.get("reasoning")
                    or delta.get("reasoning_content")
                ):
                    n_chunk_tokens += 1
                    t_last = time.perf_counter()
                    token_times.append(t_last)
                    if ttft == 0.0:
                        ttft = t_last - t0
    # Decode ends at the last token, not after the trailing usage/[DONE]
    # chunks, so the decode window covers only token generation.
    total = (t_last - t0) if t_last else (time.perf_counter() - t0)

    n_prompt_server = (usage or {}).get("prompt_tokens", 0)
    n_gen_server = (usage or {}).get("completion_tokens", 0)

    n_gen = n_gen_server or n_chunk_tokens
    n_prompt = n_prompt_server
    source = "usage"
    draft_acceptance = 0.0
    prefill_tok_s = 0.0
    gen_tok_s = 0.0
    if (
        not ignore_server_timings
        and engine_stats
        and (engine_stats.get("prefill_seconds") or engine_stats.get("prefill_s"))
        and (engine_stats.get("seconds") or engine_stats.get("decode_s"))
    ):
        # TensorFold reports its own prefill and decode wall time per request,
        # so both rates come from the server's accounting, not client timing.
        prefill_s = float(engine_stats.get("prefill_seconds") or engine_stats.get("prefill_s") or 0)
        decode_s = float(engine_stats.get("seconds") or engine_stats.get("decode_s") or 0)
        draft_source = spec_stats or engine_stats
        drafted = float(draft_source.get("drafted") or 0)
        accepted = float(draft_source.get("accepted") or 0)
        prefill_tok_s = n_prompt / prefill_s if (n_prompt and prefill_s > 0) else 0.0
        gen_tok_s = n_gen / decode_s if decode_s > 0 else 0.0
        source = "tensorfold"
        draft_acceptance = accepted / drafted if drafted > 0 else 0.0
    elif timings and not ignore_server_timings and timings.get("prompt_n") and timings.get("prompt_ms"):
        prompt_ms = float(timings["prompt_ms"])
        prefill_tok_s = timings["prompt_n"] / (prompt_ms / 1000.0)
        n_prompt = int(timings["prompt_n"])
        if timings.get("predicted_n") and timings.get("predicted_ms"):
            n_gen = int(timings["predicted_n"])
            predicted_per_second = float(timings.get("predicted_per_second") or 0)
            if predicted_per_second > 0:
                gen_tok_s = predicted_per_second
            else:
                gen_tok_s = decode_rate(n_gen, float(timings["predicted_ms"]) / 1000.0)
        else:
            gen_tok_s = decode_rate(n_gen, total - ttft)
        draft_n = float(timings.get("draft_n") or 0)
        draft_accepted = float(timings.get("draft_n_accepted") or 0)
        draft_acceptance = draft_accepted / draft_n if draft_n > 0 else 0.0
        source = "timings"
    else:
        gen_tok_s = decode_rate(n_gen, total - ttft)
        prefill_tok_s = n_prompt / ttft if (n_prompt and ttft > 0) else 0.0
        source = "usage" if n_gen_server else "estimated"

    if n_gen <= 0:
        raise RuntimeError("no tokens generated in streaming response")
    return RunResult(
        prefill_tok_s=prefill_tok_s,
        gen_tok_s=gen_tok_s,
        prompt_tok=n_prompt,
        gen_tok=n_gen,
        ttft_s=ttft,
        source=source,
        draft_acceptance=draft_acceptance,
        t_start=t0,
        t_first=t0 + ttft if ttft else 0.0,
        t_last=t_last,
        token_times=tuple(token_times),
    )


def decode_rate(n_gen: float, decode_seconds: float) -> float:
    """Compute decode tok/s over the window that starts at the first token.

    The first token arrives at TTFT, the moment the decode window opens, so
    it belongs to prefill. A window from first token to last token spans
    ``n_gen - 1`` decode steps.

    Args:
        n_gen: Generated tokens, including the first one.
        decode_seconds: Seconds from the first token to the last.

    Returns:
        The decode throughput, or 0.0 when fewer than two tokens were
        generated or the window is empty.
    """
    if n_gen < 2 or decode_seconds <= 0:
        return 0.0
    return (n_gen - 1) / decode_seconds


MIN_STEP_GAP_S = 1e-3
MIN_STALL_THRESHOLD_S = 0.05
STALL_P95_MULTIPLIER = 3.0
STALL_MEDIAN_MULTIPLIER = 5.0
MIN_PURE_STEP_SAMPLES = 5
MIN_ALL_GAPS_PER_REQUEST = 10
MIXED_RATE_RATIO_THRESHOLD = 0.7
MIN_PURE_DECODE_S = 0.2
MIN_PURE_DECODE_TOKENS = 20.0


@dataclass(frozen=True)
class BatchRates:
    """Aggregate throughput of one concurrent batch, from wall-clock phases.

    Attributes:
        prefill_tok_s: Total prompt tokens divided by the wall-clock time the
            batch spent in prefill.
        gen_tok_s: Total decode tokens (each request's tokens after its
            first) divided by the wall-clock time the batch spent in decode.
    """

    prefill_tok_s: float
    gen_tok_s: float


def _percentile(sorted_values: List[float], fraction: float) -> float:
    """Return the element at ``fraction`` of a non-empty sorted list."""
    index = min(len(sorted_values) - 1, int(fraction * len(sorted_values)))
    return sorted_values[index]


def _estimate_stall_threshold(
    results: List[RunResult], max_first: float
) -> float:
    """Estimate the silence gap above which an overlap pause counts as prefill.

    Inter-token gaps below ``MIN_STEP_GAP_S`` are skipped so speculative or
    buffered multi-token bursts do not shrink the decode step estimate. When
    enough total gaps exist, the 85th percentile across all requests is also
    considered so an earlier high-concurrency wave with longer step latency
    is not misclassified against a smaller trailing wave.
    """
    after_gaps: List[float] = []
    all_gaps: List[float] = []
    for result in results:
        times = result.token_times
        for idx in range(1, len(times)):
            gap = times[idx] - times[idx - 1]
            if gap > MIN_STEP_GAP_S:
                all_gaps.append(gap)
                if times[idx - 1] >= max_first:
                    after_gaps.append(gap)
    after_gaps.sort()
    all_gaps.sort()

    ref_p95 = (
        _percentile(after_gaps, 0.95)
        if len(after_gaps) >= MIN_PURE_STEP_SAMPLES
        else 0.0
    )
    ref_med = (
        _percentile(after_gaps, 0.50)
        if len(after_gaps) >= MIN_PURE_STEP_SAMPLES
        else 0.0
    )
    if len(all_gaps) >= MIN_ALL_GAPS_PER_REQUEST * len(results):
        ref_p95 = max(ref_p95, _percentile(all_gaps, 0.85))
        ref_med = max(ref_med, _percentile(all_gaps, 0.50))
    elif not ref_med and all_gaps:
        ref_med = _percentile(all_gaps, 0.50)
        ref_p95 = _percentile(all_gaps, 0.75)

    if not ref_p95 and not ref_med:
        return float("inf")
    return max(
        STALL_P95_MULTIPLIER * ref_p95,
        STALL_MEDIAN_MULTIPLIER * ref_med,
        MIN_STALL_THRESHOLD_S,
    )


def _partition_batch_phases(results: List[RunResult]) -> tuple[float, float]:
    """Partition batch wall-clock duration into prefill and decode seconds.

    Merges all requests' ``token_times`` into a single sorted event timeline
    starting at ``min(r.t_start)``, so ``prefill_s + decode_s`` equals the
    batch wall clock without double-counting. Intervals with no active
    decoders count as prefill, and intervals after all prompts finish
    prefill count as decode. Overlap intervals where both phases are pending
    classify long server-wide pauses as prefill and split contiguous
    interleaved segments (chunked prefill) using the observed pure-decode
    rate when another request completes prefill mid-decode and throughput
    drops well below baseline.
    """
    min_start = min(r.t_start for r in results)
    max_first = max(r.token_times[0] for r in results)

    events: List[tuple[float, bool, bool, float]] = []
    for result in results:
        times = result.token_times
        count = len(times)
        decode_tokens = max(result.gen_tok - 1, 0)
        weight = decode_tokens / (count - 1) if count > 1 else 0.0
        for idx, timestamp in enumerate(times):
            events.append(
                (timestamp, idx == 0, idx == count - 1, 0.0 if idx == 0 else weight)
            )
    events.sort(key=lambda event: (event[0], 0 if event[1] else 1))

    stall_threshold = _estimate_stall_threshold(results, max_first)

    t_prev = min_start
    prefilling = len(results)
    decoding = 0
    prefill_s = 0.0
    decode_s = 0.0
    pure_decode_s = 0.0
    pure_decode_tok = 0.0
    segments: List[tuple[float, float, bool]] = []
    seg_s = 0.0
    seg_tok = 0.0
    seg_has_first = False

    for timestamp, is_first, is_last, weight in events:
        gap = max(0.0, timestamp - t_prev)
        if decoding == 0:
            if seg_s > 0:
                segments.append((seg_s, seg_tok, seg_has_first))
                seg_s = 0.0
                seg_tok = 0.0
                seg_has_first = False
            prefill_s += gap
        elif prefilling == 0:
            if seg_s > 0:
                segments.append((seg_s, seg_tok, seg_has_first))
                seg_s = 0.0
                seg_tok = 0.0
                seg_has_first = False
            decode_s += gap
            pure_decode_s += gap
            pure_decode_tok += weight
        elif gap > stall_threshold:
            if seg_s > 0:
                segments.append((seg_s, seg_tok, seg_has_first))
                seg_s = 0.0
                seg_tok = 0.0
                seg_has_first = False
            prefill_s += gap
        else:
            if is_first and seg_tok > 0:
                seg_has_first = True
            seg_s += gap
            seg_tok += weight
        t_prev = timestamp
        if is_first:
            prefilling -= 1
            if not is_last:
                decoding += 1
        elif is_last:
            decoding -= 1

    if seg_s > 0:
        segments.append((seg_s, seg_tok, seg_has_first))

    pure_rate = (
        pure_decode_tok / pure_decode_s
        if pure_decode_s > MIN_PURE_DECODE_S and pure_decode_tok >= MIN_PURE_DECODE_TOKENS
        else 0.0
    )
    for duration_s, tokens, has_first in segments:
        if (
            has_first
            and pure_rate > 0
            and (tokens / duration_s) < MIXED_RATE_RATIO_THRESHOLD * pure_rate
        ):
            estimated_decode = tokens / pure_rate
            decode_s += estimated_decode
            prefill_s += duration_s - estimated_decode
        else:
            decode_s += duration_s

    return prefill_s, decode_s


def aggregate_batch_rates(results: List[RunResult]) -> BatchRates:
    """Combine concurrent requests into batch-level prefill and decode rates.

    Summing per-request rates overstates throughput when prompts prefill one
    after another or requests execute in multiple waves. Using naive
    ``[min(t_start), max(t_first)]`` and ``[min(t_first), max(t_last)]``
    endpoints also double-counts overlap intervals whenever one thread emits
    its first token before other prompts finish prefill or when concurrency
    exceeds server batch slots. When per-token client timestamps are
    present, the shared wall-clock timeline is partitioned into prefill and
    decode durations without double-counting; callers supplying only coarse
    start/first/last timestamps fall back to those endpoint windows.

    Args:
        results: One result per concurrent request, with client timestamps.

    Returns:
        The batch :class:`BatchRates`; a rate is 0.0 when its window or
        token total is empty.
    """
    timed = [r for r in results if r.t_start and r.t_first]
    if not timed:
        return BatchRates(0.0, 0.0)
    prompt_tok = sum(r.prompt_tok for r in timed)
    decode_tok = sum(max(r.gen_tok - 1, 0) for r in timed)
    if all(r.token_times for r in timed):
        prefill_window, decode_window = _partition_batch_phases(timed)
    else:
        prefill_window = max(r.t_first for r in timed) - min(r.t_start for r in timed)
        decode_window = max(r.t_last for r in timed) - min(r.t_first for r in timed)
    prefill = prompt_tok / prefill_window if prompt_tok and prefill_window > 0 else 0.0
    decode = decode_tok / decode_window if decode_tok and decode_window > 0 else 0.0
    return BatchRates(prefill, decode)


def run_parallel_batch(
    base_url: str,
    model: str,
    prompts: List[str],
    gen_tokens: int,
    timeout: int,
    ignore_server_timings: bool = False,
) -> List[RunResult]:
    """Run one streaming completion per prompt, all in flight at once.

    The pool has one worker per prompt, so every request overlaps. Each
    prompt must be unique (see :func:`build_prompt`) so concurrent requests
    cannot hit a server-side prompt or KV cache and skew the rates. The
    server-metrics path only attributes its deltas to exactly one request,
    so parallel runs measure with :func:`run_completion` client timing.

    Args:
        base_url: Server root, for example ``http://127.0.0.1:8080``.
        model: Model name as served by the endpoint.
        prompts: One prompt per concurrent request; ``len(prompts)`` is the
            concurrency level.
        gen_tokens: Maximum tokens to generate per request.
        timeout: Request timeout in seconds.
        ignore_server_timings: When True, forward the flag to each
            :func:`run_completion` call so server-reported counters are
            skipped consistently.

    Returns:
        One :class:`RunResult` per prompt, in prompt order.

    Raises:
        RuntimeError: If a request generates no tokens; the first failure
            is re-raised after the remaining requests finish.
        urllib.error.URLError: If the server is unreachable or times out.
    """
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        return list(
            pool.map(
                lambda prompt: run_completion(
                    base_url,
                    model,
                    prompt,
                    gen_tokens,
                    timeout,
                    ignore_server_timings,
                ),
                prompts,
            )
        )


def parse_metrics_text(text: str, prefix: str = "sglang:") -> Dict[str, float]:
    """Parse a Prometheus exposition document into a metric-name sum map.

    Labeled series such as ``metric{a="b"} 1.0`` are aggregated by base metric
    name: counters, ``_sum`` and ``_count`` series add up, so streaming and
    non-streaming series of the same histogram collapse into one value. Bucket
    series are dropped because the deltas the bench needs never read them.

    Args:
        text: The raw ``/metrics`` response body.
        prefix: Metric-family prefix to keep, for example ``"vllm:"``;
            only series under this prefix are parsed.

    Returns:
        A mapping from base metric name (for example
        ``vllm:time_to_first_token_seconds_sum``) to the summed value.
    """
    values: Dict[str, float] = {}
    for line in text.splitlines():
        if not line.startswith(prefix) or line.startswith("#"):
            continue
        name, _, raw_value = line.rpartition(" ")
        key = name.split("{")[0]
        if key.endswith("_bucket"):
            continue
        try:
            values[key] = values.get(key, 0.0) + float(raw_value)
        except ValueError:
            continue
    return values


def snapshot_server_metrics(
    base_url: str,
    timeout: int,
    required: tuple[str, ...] = REQUIRED_METRICS,
    prefix: str = "sglang:",
) -> Dict[str, float]:
    """Fetch and parse ``/metrics``, retrying until every required name appears.

    SGLang can serve a truncated or partially flushed scrape while a busy
    scheduler updates its histograms, so a missing required name triggers a
    short retry instead of trusting a partial snapshot.

    Args:
        base_url: Server root, for example ``http://127.0.0.1:8080``.
        timeout: Per-request timeout in seconds.
        required: Metric names that must be present in the snapshot.
        prefix: Prometheus family prefix to parse, matched to the engine
            detected for the server.

    Returns:
        The parsed metric map.

    Raises:
        RuntimeError: If the endpoint never yields all required metrics.
        urllib.error.URLError: If the server is unreachable or times out.
    """
    last_error: Exception | None = None
    for _ in range(METRICS_SNAPSHOT_RETRIES):
        try:
            with urllib.request.urlopen(base_url + "/metrics", timeout=timeout) as resp:
                values = parse_metrics_text(resp.read().decode(), prefix)
            missing = [name for name in required if name not in values]
            if not missing:
                return values
            last_error = RuntimeError(f"/metrics is missing {', '.join(missing)}")
        except urllib.error.HTTPError as e:
            # Engines without a /metrics endpoint (for example TensorFold)
            # answer 404, which means "metrics unavailable", not unreachable.
            last_error = RuntimeError(f"/metrics returned HTTP {e.code}")
        except urllib.error.URLError:
            raise
        except Exception as e:  # noqa: BLE001 - retry transient scrape failures
            last_error = e
        time.sleep(METRICS_POLL_INTERVAL_S)
    raise RuntimeError(f"cannot read /metrics after retries: {last_error}")


def diff_metrics(
    before: Dict[str, float], after: Dict[str, float]
) -> Dict[str, float]:
    """Compute per-metric deltas between two snapshots.

    Args:
        before: The pre-run snapshot.
        after: The post-run snapshot.

    Returns:
        A mapping from metric name to ``after - before`` for every metric
        present in ``after``; names only in ``before`` are ignored.
    """
    return {k: v - before[k] for k, v in after.items() if k in before}


def metrics_to_rates(
    deltas: Dict[str, float],
    client_result: "RunResult",
    names: Dict[str, str] | None = None,
) -> "RunResult | None":
    """Turn single-request metric deltas into server-measured rates.

    The design assumes exactly one request ran between the snapshots, so each
    histogram ``_count`` must have advanced by exactly one. Anything else
    (concurrent traffic, missing deltas, non-positive timings) returns None so
    the caller can fall back to client-side estimates.

    Args:
        deltas: Metric deltas from :func:`diff_metrics`.
        client_result: The client-measured result, reused for token counts
            whenever a server delta is unavailable.
        names: Mapping from metric role to the full Prometheus name, from
            :func:`metric_full_names`; defaults to the SGLang names.

    Returns:
        A :class:`RunResult` with ``source == "sglang"``, or None when the
        deltas do not describe exactly one clean request.
    """
    if names is None:
        names = metric_full_names(DEFAULT_ENGINE)
    ttft_count = deltas.get(names["ttft_count"], 0.0)
    e2e_count = deltas.get(names["e2e_count"], 0.0)
    ttft = deltas.get(names["ttft_sum"], 0.0)
    e2e = deltas.get(names["e2e_sum"], 0.0)
    prompt_tok = deltas.get(names["prompt_tokens"], 0.0)
    gen_tok = deltas.get(names["gen_tokens"], 0.0)
    if ttft_count != 1 or e2e_count != 1 or ttft <= 0 or e2e <= ttft:
        return None
    decode_seconds = e2e - ttft
    return RunResult(
        prefill_tok_s=prompt_tok / ttft if prompt_tok > 0 else 0.0,
        gen_tok_s=decode_rate(gen_tok, decode_seconds),
        prompt_tok=int(prompt_tok or client_result.prompt_tok),
        gen_tok=int(gen_tok or client_result.gen_tok),
        ttft_s=client_result.ttft_s,
        source="sglang",
        t_start=client_result.t_start,
        t_first=client_result.t_first,
        t_last=client_result.t_last,
        token_times=client_result.token_times,
    )


def run_completion_measured(
    base_url: str,
    model: str,
    prompt: str,
    gen_tokens: int,
    timeout: int,
    engine: str = "",
    ignore_server_timings: bool = False,
) -> RunResult:
    """Run one completion and report throughput from SGLang server metrics.

    A ``/metrics`` snapshot is taken before and after the request. When the
    server exposes the SGLang counters and the deltas describe exactly one
    request, prefill and decode tok/s come from the server's own TTFT and
    end-to-end latency accounting. Otherwise the client-measured result from
    :func:`run_completion` is returned unchanged.

    Args:
        base_url: Server root, for example ``http://127.0.0.1:8080``.
        model: Model name as served by the endpoint.
        prompt: The user prompt text.
        gen_tokens: Maximum tokens to generate.
        timeout: Request timeout in seconds.
        engine: Engine name from :func:`detect_engine`; ``tensorfold`` and
            ``flare`` skip the /metrics snapshot because both attach per-request
            telemetry to each response instead, while ``sglang`` and ``vllm``
            select the matching Prometheus family prefix for the deltas.
        ignore_server_timings: When True, skip server metrics entirely and
            compute prefill and decode from client-side timing.

    Returns:
        A :class:`RunResult`; ``source`` is ``sglang`` when server metrics
        were used, otherwise the provenance recorded by the client fallback.

    Raises:
        RuntimeError: If the server generates no tokens.
        urllib.error.URLError: If the server is unreachable or times out.
    """
    if engine in (TENSORFOLD_ENGINE, FLARE_ENGINE):
        return run_completion(
            base_url, model, prompt, gen_tokens, timeout, ignore_server_timings
        )

    if ignore_server_timings:
        return run_completion(
            base_url, model, prompt, gen_tokens, timeout, ignore_server_timings=True
        )

    prefix = metric_prefix(engine)
    names = metric_full_names(engine)
    before: Dict[str, float] | None = None
    try:
        before = snapshot_server_metrics(
            base_url, timeout, required=tuple(names.values()), prefix=prefix
        )
    except RuntimeError:
        pass

    result = run_completion(
        base_url, model, prompt, gen_tokens, timeout, ignore_server_timings
    )
    if result.source == TENSORFOLD_ENGINE:
        return result
    if before is None:
        return result

    deadline = time.monotonic() + METRICS_POLL_DEADLINE_S
    while True:
        try:
            after = snapshot_server_metrics(
                base_url, timeout, required=tuple(names.values()), prefix=prefix
            )
        except RuntimeError:
            # Metrics disappeared mid-run; fall back to client timing quietly.
            return result
        rates = metrics_to_rates(diff_metrics(before, after), result, names)
        if rates is not None:
            return rates
        if time.monotonic() >= deadline:
            break
        time.sleep(METRICS_POLL_INTERVAL_S)
    return result


def query_models(base_url: str, timeout: int) -> List[str]:
    """Query the server's served model list.

    Args:
        base_url: Server root, for example ``http://127.0.0.1:8080``.
        timeout: Request timeout in seconds.

    Returns:
        The model identifiers from ``GET /v1/models``, in served order.

    Raises:
        urllib.error.URLError: If the server is unreachable or times out.
        RuntimeError: If the response has no models.
    """
    req = urllib.request.Request(base_url + "/v1/models", method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read())
    models = [m["id"] for m in body.get("data", []) if m.get("id")]
    if not models:
        raise RuntimeError(f"no models in /v1/models response: {body}")
    return models


def probe_tensorfold(base_url: str, model: str, timeout: int) -> bool:
    """Check whether completions for ``model`` carry a TensorFold telemetry block.

    Sends a one-token streaming request and scans the raw SSE body for the
    ``tensorfold`` key. Used when a proxy (for example llama-swap) masks the
    backend engine in ``/v1/models`` and ``/metrics``.

    Args:
        base_url: Server root, for example ``http://127.0.0.1:8080``.
        model: Model name as served by the endpoint.
        timeout: Request timeout in seconds.

    Returns:
        True when the response body contains a ``tensorfold`` block.
    """
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return b'"tensorfold"' in resp.read()


def detect_engine(base_url: str, timeout: int) -> str:
    """Identify the serving engine behind an OpenAI-compatible endpoint.

    TensorFold signs every model entry in ``/v1/models`` with
    ``owned_by: "tensorfold"``; SGLang and vLLM sign theirs with the engine
    name. When the model list does not identify the engine, ``/metrics`` is
    sniffed for the ``sglang:`` or ``vllm:`` family prefixes. When that also
    fails (a proxy such as llama-swap re-signs models and serves its own
    metrics), a tiny streaming request probes for the TensorFold telemetry
    block. Detection is best effort: any failure to reach or parse the
    endpoints yields an empty string and the bench falls back to client
    timing.

    Args:
        base_url: Server root, for example ``http://127.0.0.1:8080``.
        timeout: Request timeout in seconds.

    Returns:
        The engine name: ``"tensorfold"``, ``"flare"``, ``"sglang"``,
        ``"vllm"``, or ``""`` when detection failed.
    """
    first_model = ""
    try:
        req = urllib.request.Request(base_url + "/v1/models", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read())
        for entry in body.get("data", []):
            owned_by = entry.get("owned_by")
            if owned_by in (TENSORFOLD_ENGINE, FLARE_ENGINE) or owned_by in ENGINE_METRIC_PREFIXES:
                return owned_by
            if isinstance(entry.get("flare"), dict):
                return FLARE_ENGINE
            if not first_model and entry.get("id"):
                first_model = entry["id"]
    except Exception:  # noqa: BLE001 - detection is best effort
        pass

    try:
        with urllib.request.urlopen(base_url + "/metrics", timeout=timeout) as resp:
            text = resp.read().decode()
        for engine, prefix in ENGINE_METRIC_PREFIXES.items():
            if text.startswith(prefix) or f"\n{prefix}" in text:
                return engine
        if text.startswith(FLARE_METRIC_PREFIX) or f"\n{FLARE_METRIC_PREFIX}" in text:
            return FLARE_ENGINE
    except Exception:  # noqa: BLE001 - detection is best effort
        pass

    # Proxies mask the backend: ask a completion directly.
    if first_model:
        try:
            if probe_tensorfold(base_url, first_model, timeout):
                return TENSORFOLD_ENGINE
        except Exception:  # noqa: BLE001 - detection is best effort
            pass
    return ""


def choose_model(models: List[str]) -> int:
    """Render a numbered menu and read the user's model selection.

    Args:
        models: The model identifiers to choose from.

    Returns:
        The zero-based index of the chosen model, or -1 to quit.

    Raises:
        KeyboardInterrupt: If the user aborts with Ctrl-C.
    """
    print("\nAvailable models:")
    for i, model in enumerate(models):
        print(f"  [{i + 1}] {model}")
    while True:
        try:
            raw = input(f"Select a model [1-{len(models)}] (q to quit): ").strip()
        except EOFError:
            print("\nNo model selected.")
            return -1
        if raw.lower() in ("q", "quit", "exit"):
            return -1
        if raw.isdigit() and 1 <= int(raw) <= len(models):
            return int(raw) - 1
        print(f"Invalid selection: {raw!r}. Enter a number between 1 and {len(models)}.")


def read_key() -> str:
    """Read one keypress in raw mode and map it to a menu action.

    Returns:
        One of ``up``, ``down``, ``space``, ``enter``, ``quit`` or the raw
        lowercase character.

    Raises:
        KeyboardInterrupt: On Ctrl-C.
    """
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            seq = sys.stdin.read(2)
            return {"[A": "up", "[B": "down"}.get(seq, "")
        if ch in ("\r", "\n"):
            return "enter"
        if ch == " ":
            return "space"
        if ch in ("q", "\x03"):
            return "quit"
        return ch.lower()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def render_menu(labels: List[str], selected: set[int], cursor: int, first: bool, title: str) -> str:
    """Render a multi-select menu.

    Args:
        labels: The text shown for each option.
        selected: Indices of currently toggled-on options.
        cursor: Index of the option the cursor is on.
        first: When True, render the title line too.
        title: The menu's instruction line.

    Returns:
        The escape-sequence string to write to the terminal.
    """
    rows = []
    if first:
        rows.append("")  # blank line separating this menu from earlier output
    rows.append(title)
    for i, label in enumerate(labels):
        mark = "x" if i in selected else " "
        pointer = ">" if i == cursor else " "
        rows.append(f" {pointer} [{mark}] {label}")
    rows.append("")  # blank line separating the menu from what follows
    # Redraw the menu in place, erasing each line before rewriting it. The
    # title is rendered on every frame because the erase pass wipes it.
    return "\x1b[s" + "".join(f"\r\x1b[2K{row}\n" for row in rows) + f"\x1b[{len(rows)}A"


def menu_line_count(num_labels: int) -> int:
    """Count the terminal lines a redrawn menu occupies below its title.

    Args:
        num_labels: The number of option rows in the menu.

    Returns:
        The number of lines from the title line to the trailing separator
        line, which is also the distance to move the cursor down when the
        menu ends.
    """
    return num_labels + 2


def menu_multi_select(
    labels: List[str],
    title: str,
    allow_empty: bool,
    empty_hint: str = "",
    initially_selected: set[int] | None = None,
) -> set[int] | None:
    """Show an interactive multi-select menu and return the chosen indices.

    All options start selected unless :arg:`initially_selected` narrows the
    preselection. Space toggles the option under the cursor, ``a`` toggles
    all, enter confirms, and ``q`` aborts.

    Args:
        labels: The text shown for each option.
        title: The menu's instruction line.
        allow_empty: When False, an empty selection re-prompts instead of
            confirming.
        empty_hint: Message shown when confirming an empty selection is not
            allowed.
        initially_selected: Indices preselected at start; None selects all.

    Returns:
        The chosen option indices, or None when the user quits.

    Raises:
        ValueError: If not attached to a terminal.
        KeyboardInterrupt: If the user aborts with Ctrl-C.
    """
    if not sys.stdin.isatty():
        raise ValueError("no terminal attached; use the --ctx/--task flags instead")
    rows_len = menu_line_count(len(labels))
    selected: set[int] = (
        initially_selected
        if initially_selected is not None
        else set(range(len(labels)))
    )
    cursor = 0
    print(render_menu(labels, selected, cursor, True, title), end="", flush=True)
    while True:
        key = read_key()
        if key == "quit":
            print(f"\x1b[{rows_len}B")
            return None
        if key == "enter":
            if not selected and not allow_empty:
                print(f"\r\x1b[2K{empty_hint}", end="", flush=True)
                continue
            print(f"\x1b[{rows_len}B")
            return selected
        if key == "up":
            cursor = (cursor - 1) % len(labels)
        elif key == "down":
            cursor = (cursor + 1) % len(labels)
        elif key == "space":
            if cursor in selected:
                selected.remove(cursor)
            else:
                selected.add(cursor)
        elif key == "a":
            if len(selected) == len(labels):
                selected = set()
            else:
                selected = set(range(len(labels)))
        print(render_menu(labels, selected, cursor, False, title), end="", flush=True)


def menu_select_ctx(options: List[int]) -> List[int] | None:
    """Show the interactive context-length multi-select menu.

    Args:
        options: The selectable context sizes, in kilotokens.

    Returns:
        The chosen context sizes in kilotokens, or None when the user quits.
    """
    if not sys.stdin.isatty():
        raise ValueError("no terminal attached; pass --ctx 0,8,... instead")
    chosen = menu_multi_select(
        [f"{opt}k" if opt else "0" for opt in options],
        "Select context lengths (space: toggle, up/down: move,"
        " a: all/none, enter: start, q: quit)",
        allow_empty=False,
        empty_hint="Select at least one context size.",
    )
    if chosen is None:
        return None
    return [options[i] for i in sorted(chosen)]


def menu_select_tasks() -> List[str] | None:
    """Show the interactive generation-task multi-select menu.

    Returns:
        The chosen task names, or None when the user quits.
    """
    if not sys.stdin.isatty():
        raise ValueError("no terminal attached; pass --task code,prose")
    chosen = menu_multi_select(
        [f"{name} ({prompt.rstrip('.')})" for name, prompt in TASKS.items()],
        "Select generation tasks (space: toggle, up/down: move,"
        " a: all/none, enter: start, q: quit)",
        allow_empty=False,
        empty_hint="Select at least one task.",
    )
    if chosen is None:
        return None
    return [list(TASKS)[i] for i in sorted(chosen)]


def menu_select_parallel() -> List[int] | None:
    """Show the interactive threads-per-run multi-select menu.

    Only level 1 starts selected, so pressing enter alone runs the classic
    single-request benchmark.

    Returns:
        The chosen concurrency levels from :data:`PARALLEL_OPTIONS`, or
        None when the user quits.
    """
    if not sys.stdin.isatty():
        raise ValueError("no terminal attached; pass --parallel 1,2,4,8,16")
    chosen = menu_multi_select(
        [str(level) for level in PARALLEL_OPTIONS],
        "Select threads per run, in simultaneous requests"
        " (space: toggle, up/down: move, a: all/none, enter: start, q: quit)",
        allow_empty=False,
        empty_hint="Select at least one threads level.",
        initially_selected={0},
    )
    if chosen is None:
        return None
    return [PARALLEL_OPTIONS[i] for i in sorted(chosen)]


def parse_task(raw: str) -> List[str]:
    """Parse a comma-separated ``--task`` value list.

    Args:
        raw: Comma-separated task names, for example ``code,prose``.

    Returns:
        The parsed task names.

    Raises:
        argparse.ArgumentTypeError: If any name is not a known task.
    """
    names = [n.strip() for n in raw.split(",") if n.strip()]
    unknown = [n for n in names if n not in TASKS]
    if not names:
        raise argparse.ArgumentTypeError("select at least one task")
    if unknown:
        known = ", ".join(TASKS)
        raise argparse.ArgumentTypeError(
            f"unknown task(s): {', '.join(unknown)} (known: {known})"
        )
    return names


def parse_ctx(raw: str) -> List[int]:
    """Parse a comma-separated ``--ctx`` value list.

    Args:
        raw: Comma-separated context sizes in kilotokens, for example
            ``2,8,16``.

    Returns:
        The parsed context sizes, in kilotokens.

    Raises:
        argparse.ArgumentTypeError: If any value is not an integer of at
            least ``MIN_CTX_K`` kilotokens.
    """
    try:
        values = [int(v.strip()) for v in raw.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid --ctx value: {raw!r}") from None
    if any(v < MIN_CTX_K for v in values):
        raise argparse.ArgumentTypeError(
            f"--ctx values must be >= {MIN_CTX_K} (kilotokens): {raw!r}"
        )
    return values


def parse_parallel(raw: str) -> List[int]:
    """Parse a comma-separated ``--parallel`` value list.

    Args:
        raw: Comma-separated concurrency levels, for example ``2,4,8,16``.

    Returns:
        The parsed concurrency levels, in the order given.

    Raises:
        argparse.ArgumentTypeError: If any value is not one of
            :data:`PARALLEL_OPTIONS`.
    """
    try:
        values = [int(v.strip()) for v in raw.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid --parallel value: {raw!r}") from None
    unknown = [v for v in values if v not in PARALLEL_OPTIONS]
    if unknown:
        levels = ", ".join(str(v) for v in PARALLEL_OPTIONS)
        raise argparse.ArgumentTypeError(
            f"--parallel levels must be one of {levels}: {raw!r}"
        )
    return values


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        The parsed argparse namespace.
    """
    ap = argparse.ArgumentParser(
        prog="llm-bench",
        description="Benchmark tok/s on any OpenAI-compatible server.",
    )
    ap.add_argument(
        "base_url",
        metavar="BASE_URL",
        help=(
            "server base URL, for example http://127.0.0.1:8000; a trailing"
            " /v1 is accepted, and /v1 is also probed when the bare URL"
            " does not answer"
        ),
    )
    ap.add_argument(
        "--model",
        help="model name as served by the endpoint (omit to pick from /v1/models)",
    )
    ap.add_argument(
        "--api-key",
        help="API key sent as an Authorization: Bearer header on every request",
    )
    ap.add_argument(
        "--ctx",
        type=parse_ctx,
        help=(
            "comma-separated context sizes in kilotokens, minimum 2, for"
            " example 2,8,16"
            " (omit to pick from an interactive menu)"
        ),
    )
    ap.add_argument(
        "--task",
        type=parse_task,
        help=(
            "comma-separated generation tasks (code, prose); required"
            " if non-interactive, otherwise the menu opens"
        ),
    )
    ap.add_argument(
        "--parallel",
        type=parse_parallel,
        metavar="LEVELS",
        help=(
            "comma-separated threads per run, one of 1, 2, 4, 8, 16, for"
            " example 2,4,8,16; every level runs each context/task"
            " combination with that many simultaneous requests and reports"
            " one row with batch-level prefill and tok/s"
            " (omit to pick from an interactive menu when a terminal is"
            " attached; otherwise a single request)"
        ),
    )
    ap.add_argument(
        "--gen-tokens",
        type=int,
        default=DEFAULT_GEN_TOKENS,
        help=f"max tokens to generate per run (default {DEFAULT_GEN_TOKENS})",
    )
    ap.add_argument(
        "--timeout", type=int, default=DEFAULT_TIMEOUT, help="request timeout seconds"
    )
    ap.add_argument(
        "--ignore-server-timings",
        action="store_true",
        help=(
            "compute prefill and decode tok/s from client-side timing instead"
            " of the inferencing server's reported numbers"
        ),
    )
    return ap.parse_args(argv)


def resolve_base_url(url: str, timeout: int) -> str:
    """Normalize a user-supplied base URL to the server root without ``/v1``.

    All request helpers in this module append ``/v1/...`` paths themselves,
    so the internal base URL is the root. When the user already passed
    ``/v1``, it is stripped. Otherwise the bare root is probed first, and
    the URL with ``/v1`` appended second, in case the user forgot it.

    Args:
        url: User-supplied base URL, for example ``http://127.0.0.1:8000``.
        timeout: Per-request timeout in seconds for the probes.

    Returns:
        The server root, for example ``http://127.0.0.1:8000``.

    Raises:
        SystemExit: If neither the bare URL nor ``<url>/v1`` is reachable.
    """
    url = url.rstrip("/")
    if url.endswith("/v1"):
        return url[: -len("/v1")]
    try:
        query_models(url, timeout)
        return url
    except Exception as bare_error:
        try:
            query_models(url + "/v1", timeout)
        except Exception:
            raise SystemExit(f"error: cannot reach server at {url}: {bare_error}") from None
        return url + "/v1"


WARMUP_PROMPT = "Say hello and nothing else."
WARMUP_GEN_TOKENS = 16
WARMUP_PASSES = 2


def warm_up(base_url: str, model: str, timeout: int) -> None:
    """Run short warmup completions so the server has the model loaded.

    Two tiny zero-context requests prime any lazy model loading or cache
    setup before measured runs begin.

    Args:
        base_url: Server root, for example ``http://127.0.0.1:8080``.
        model: Model name as served by the endpoint.
        timeout: Request timeout in seconds.

    Raises:
        RuntimeError: If any warmup completion generates no tokens.
        urllib.error.URLError: If the server is unreachable or times out.
    """
    print("Starting warm-up passes...")
    for _ in range(WARMUP_PASSES):
        run_completion(base_url, model, WARMUP_PROMPT, WARMUP_GEN_TOKENS, timeout)
    print("Finished warm-ups.")


def format_header() -> str:
    """Build the aligned header row for the per-length results table.

    Returns:
        The fixed-width header line; its length matches the dash separator.
    """
    return (
        f"{'ctx':>8} {'task':<6} {'threads':>7} {'prompt_tok':>13} "
        f"{'gen_tok':>10} {'prefill tok/s':>16} {'tok/s':>12}"
    )


def format_row(
    ctx_k: int,
    task: str,
    prompt_tok: int,
    gen_tok: int,
    prefill_tok_s: float,
    tok_s: float,
    source: str = "usage",
    draft_acceptance: float = 0.0,
    threads: int = 1,
) -> str:
    """Build one aligned results-table row.

    Args:
        ctx_k: The context size of this row, in kilotokens.
        task: The generation task of this row.
        prompt_tok: Prompt tokens reported by the server for this run;
            for multithreaded runs, the combined total across threads.
        gen_tok: Completion tokens generated in this run; for
            multithreaded runs, the combined total across threads.
        prefill_tok_s: Estimated prefill throughput; 0.0 means unknown.
            For multithreaded runs, the batch rate from
            :func:`aggregate_batch_rates`.
        tok_s: Generation throughput of this run in tokens per second.
            For multithreaded runs, the batch rate from
            :func:`aggregate_batch_rates`.
        source: Provenance of the rates; ``estimated`` rows get an asterisk
            on the throughput columns.
        draft_acceptance: TensorFold speculative-draft acceptance rate; when
            above 0 a ``draft=NN%`` note is appended to the row.
        threads: Number of concurrent requests this row reports on.

    Returns:
        The formatted row, aligned with the header columns. Unknown prefill
        is rendered as ``-``.
    """
    ctx_str = f"{ctx_k}k" if ctx_k else "0"
    prefill_str = f"{prefill_tok_s:.2f}" if prefill_tok_s > 0 else "-"
    if source == "estimated":
        prefill_str += "*"
        tok_str = f"{tok_s:.2f}*"
    else:
        tok_str = f"{tok_s:.2f}"
    row = (
        f"{ctx_str:>8} {task:<6} {threads:>7} {prompt_tok:>13} {gen_tok:>10} "
        f"{prefill_str:>16} {tok_str:>12}"
    )
    if draft_acceptance > 0:
        row += f"  draft={draft_acceptance:.0%}"
    return row


def bench_lengths(
    base_url: str,
    model: str,
    lengths: List[int],
    tasks: List[str],
    gen_tokens: int,
    timeout: int,
    engine: str = "",
    ignore_server_timings: bool = False,
    parallel: List[int] | None = None,
) -> None:
    """Benchmark every selected task at each context size and print the rows.

    Every run prints one row with its thread count in the ``threads``
    column. Level 1 keeps the single-request server-metrics path; higher
    levels print one combined row per batch, with token counts totaled
    across threads and prefill and tok/s measured over the batch's
    wall-clock windows (see :func:`aggregate_batch_rates`). The
    single-request server-metrics
    path cannot attribute its per-request deltas to a batch, so
    concurrent runs always use client-side timing.

    Args:
        base_url: Server root, for example ``http://127.0.0.1:8080``.
        model: Model name as served by the endpoint.
        lengths: Context sizes to test, in kilotokens.
        tasks: Generation task names, in :data:`TASKS`.
        gen_tokens: Maximum tokens to generate per run.
        timeout: Request timeout in seconds.
        engine: Engine name from :func:`detect_engine`, for the measured path
            to select the server-metrics mechanism.
        parallel: Threads per run per :data:`PARALLEL_OPTIONS`; None or
            ``[1]`` runs a single request per combination.

    Returns:
        None. Each completed run is printed as one table row.
    """
    levels = parallel or [1]
    for ctx in lengths:
        for task in tasks:
            for par in levels:
                if par > 1:
                    _bench_parallel_run(
                        base_url,
                        model,
                        ctx,
                        task,
                        par,
                        gen_tokens,
                        timeout,
                        ignore_server_timings,
                    )
                    continue
                prompt = build_prompt(ctx, TASKS[task])
                try:
                    result = run_completion_measured(
                        base_url,
                        model,
                        prompt,
                        gen_tokens,
                        timeout,
                        engine,
                        ignore_server_timings,
                    )
                except Exception as e:  # noqa: BLE001 - report and continue
                    print(f"{ctx:>8} {task:<6} {1:>7}   FAILED: {e}")
                    continue
                print(
                    format_row(
                        ctx,
                        task,
                        result.prompt_tok,
                        result.gen_tok,
                        result.prefill_tok_s,
                        result.gen_tok_s,
                        result.source,
                        result.draft_acceptance,
                    )
                )


def _bench_parallel_run(
    base_url: str,
    model: str,
    ctx: int,
    task: str,
    parallel: int,
    gen_tokens: int,
    timeout: int,
    ignore_server_timings: bool = False,
) -> None:
    """Run one context/task combination at one concurrency level and print it.

    One row reports the whole batch: token counts are totaled across
    threads, prefill and tok/s come from :func:`aggregate_batch_rates`
    over the batch's wall-clock windows, and draft acceptance is averaged
    across threads that report one. The row is marked ``estimated`` when
    any thread chunk-counted its tokens. The
    single-request server-metrics path cannot attribute its per-request
    deltas to a batch, so concurrent runs always measure with
    :func:`run_completion` client timing. A failure in any request fails
    the whole batch and prints a ``FAILED`` row.

    Args:
        base_url: Server root, for example ``http://127.0.0.1:8080``.
        model: Model name as served by the endpoint.
        ctx: Context size of this run, in kilotokens.
        task: Generation task name, in :data:`TASKS`.
        parallel: Number of concurrent requests; must be above 1.
        gen_tokens: Maximum tokens to generate per request.
        timeout: Request timeout in seconds.
        ignore_server_timings: When True, forward the flag to
            :func:`run_parallel_batch` so server-reported counters are
            skipped.

    Returns:
        None. The combined row or a ``FAILED`` line is printed.
    """
    try:
        prompts = [build_prompt(ctx, TASKS[task]) for _ in range(parallel)]
        results = run_parallel_batch(
            base_url,
            model,
            prompts,
            gen_tokens,
            timeout,
            ignore_server_timings,
        )
    except Exception as e:  # noqa: BLE001 - report and continue
        print(f"{ctx:>8} {task:<6} {parallel:>7}   FAILED: {e}")
        return
    prompt_tok = sum(r.prompt_tok for r in results)
    gen_tok = sum(r.gen_tok for r in results)
    rates = aggregate_batch_rates(results)
    # Batch rates are always client wall-clock; flag the row when any
    # thread's token counts were chunk-counted rather than server-reported.
    source = (
        "estimated" if any(r.source == "estimated" for r in results) else "usage"
    )
    drafts = [r.draft_acceptance for r in results if r.draft_acceptance > 0]
    draft_acceptance = sum(drafts) / len(drafts) if drafts else 0.0
    print(
        format_row(
            ctx,
            task,
            prompt_tok,
            gen_tok,
            rates.prefill_tok_s,
            rates.gen_tok_s,
            source,
            draft_acceptance,
            threads=parallel,
        )
    )


class BearerAuthHandler(urllib.request.BaseHandler):
    """Request processor that stamps ``Authorization: Bearer`` on every request."""

    def __init__(self, api_key: str) -> None:
        urllib.request.BaseHandler.__init__(self)
        self.api_key = api_key

    def http_request(self, req: urllib.request.Request) -> urllib.request.Request:
        req.add_unredirected_header("Authorization", f"Bearer {self.api_key}")
        return req

    https_request = http_request


def install_api_key_handler(api_key: str) -> None:
    """Install a global urllib opener that sends ``Authorization: Bearer``.

    Args:
        api_key: Secret sent on every request made through urllib.
    """
    urllib.request.install_opener(
        urllib.request.build_opener(BearerAuthHandler(api_key))
    )


def main(argv: List[str] | None = None) -> None:
    """CLI entry point: run the benchmark against one OpenAI-compatible server.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Raises:
        SystemExit: If the server cannot be reached.
    """
    args = parse_args(argv)
    if args.api_key:
        install_api_key_handler(args.api_key)
    base_url = resolve_base_url(args.base_url, args.timeout)

    model = args.model
    if model is None:
        try:
            models = query_models(base_url, args.timeout)
        except Exception as e:
            raise SystemExit(f"error: cannot reach server at {base_url}: {e}") from e
        if len(models) == 1:
            model = models[0]
            print(f"Only one model served, using: {model}")
        else:
            chosen = choose_model(models)
            if chosen < 0:
                raise SystemExit("No model selected; exiting.")
            model = models[chosen]

    lengths = args.ctx
    if lengths is None:
        try:
            lengths = menu_select_ctx(DEFAULT_CTX_OPTIONS)
        except ValueError as e:
            raise SystemExit(f"error: {e}") from e
        except KeyboardInterrupt:
            raise SystemExit("cancelled.") from None
        if lengths is None:
            raise SystemExit("cancelled.")

    tasks = args.task
    if tasks is None:
        try:
            tasks = menu_select_tasks()
        except ValueError as e:
            raise SystemExit(f"error: {e}") from e
        except KeyboardInterrupt:
            raise SystemExit("cancelled.") from None
        if tasks is None:
            raise SystemExit("cancelled.")

    parallel = args.parallel
    if parallel is None and sys.stdin.isatty():
        try:
            parallel = menu_select_parallel()
        except KeyboardInterrupt:
            raise SystemExit("cancelled.") from None
        if parallel is None:
            raise SystemExit("cancelled.")
    parallel = parallel or [1]

    try:
        warm_up(base_url, model, args.timeout)
    except Exception as e:
        raise SystemExit(f"error: cannot reach server at {base_url}: {e}") from e

    engine = detect_engine(base_url, args.timeout)
    engine_note = f" engine={engine}" if engine else " engine=unknown"
    print(f"llm-bench: {base_url}  model={model}{engine_note}")
    runs_note = (
        "one run per context size"
        if parallel == [1]
        else f"threads {','.join(map(str, parallel))},"
        " prefill and tok/s over each batch's wall clock"
    )
    print(f"gen_tokens={args.gen_tokens}, {runs_note}")
    hdr = format_header()
    print("\n" + hdr)
    print("-" * len(hdr))

    bench_lengths(
        base_url,
        model,
        lengths,
        tasks,
        args.gen_tokens,
        args.timeout,
        engine,
        args.ignore_server_timings,
        parallel,
    )


if __name__ == "__main__":
    main()
