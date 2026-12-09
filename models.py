"""Unified LLM client for the clarification study.

Every backend implements::

    generate(messages, tools, temperature=0.0, n=1, seed=0) -> list[Generation]

`messages` use the OpenAI chat format (system/user/assistant/tool, with assistant
`tool_calls` whose `function.arguments` is a JSON string). `tools` use the OpenAI
function schema, which is what tau-bench's `env.tools_info` already provides.

Backends
--------
* ``AnthropicClient``: Claude via the official Anthropic SDK (Backend A).
* ``OpenModelClient``: an open model (default Qwen2.5-7B-Instruct). The prompt is
  rendered with the model's own chat template, then completed by a vLLM
  OpenAI-compatible server (``/v1/completions``) or, as a fallback, by HF
  Transformers in-process. Both engines see byte-identical prompts, and tool calls
  are parsed here (``parse_tool_calls``) rather than by the server, so failures are
  counted and logged instead of silently dropped.

Cross-cutting: a disk cache keyed on (model identity, messages, tools, temperature,
seed, n), retry with exponential backoff, and a JSONL log of token usage and cost
for every call (``logs/model_calls.jsonl``).
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import logging
import os
import random
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import yaml

log = logging.getLogger("models")

CONFIG_PATH = Path(__file__).with_name("configs") / "models.yaml"
CACHE_SCHEMA_VERSION = 1  # bump to invalidate every cached generation


# --------------------------------------------------------------------------- types
@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:12])


@dataclass
class Generation:
    """One parsed sample from a model."""

    content: str | None
    tool_calls: list[ToolCall]
    raw_text: str
    finish_reason: str | None = None
    parse_error: str | None = None  # set when tool-call markup was present but unusable

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Generation":
        return cls(
            content=d.get("content"),
            tool_calls=[ToolCall(**t) for t in d.get("tool_calls", [])],
            raw_text=d.get("raw_text", ""),
            finish_reason=d.get("finish_reason"),
            parse_error=d.get("parse_error"),
        )


@dataclass
class CallRecord:
    """One row of logs/model_calls.jsonl."""

    ts: float
    model_key: str
    model: str
    engine: str
    cache_key: str
    cached: bool
    n: int
    temperature_requested: float
    temperature_applied: bool
    seed: int
    seed_applied: bool
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    retries: int = 0
    parse_failures: int = 0
    tag: str | None = None  # free-form caller context, e.g. "T001/always_act"


class ModelCallError(RuntimeError):
    pass


# -------------------------------------------------------------------------- config
def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return yaml.safe_load(path.read_text())


def model_settings(key: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config()
    if key not in config["models"]:
        raise KeyError(f"Unknown model key {key!r}; known: {sorted(config['models'])}")
    settings = {**config.get("defaults", {}), **config["models"][key], "key": key}
    for field_name, env_var in (settings.pop("env_overrides", None) or {}).items():
        if os.environ.get(env_var):
            settings[field_name] = os.environ[env_var]
    return settings


# --------------------------------------------------------------------------- cache
def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def cache_key(identity: dict[str, Any], messages: list[dict], tools: list[dict] | None,
              temperature: float, seed: int, n: int) -> str:
    payload = {"v": CACHE_SCHEMA_VERSION, "identity": identity, "messages": messages,
               "tools": tools or [], "temperature": float(temperature), "seed": int(seed),
               "n": int(n)}
    return hashlib.sha256(_canonical(payload).encode()).hexdigest()


class DiskCache:
    """One JSON file per key, sharded by the first two hex characters."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            log.warning("Corrupt cache entry %s; ignoring", path)
            return None

    def set(self, key: str, value: dict[str, Any]) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Unique per write: worker threads share a pid and can write the same key at once.
        tmp = path.with_suffix(f".tmp{os.getpid()}-{uuid.uuid4().hex}")
        tmp.write_text(json.dumps(value, ensure_ascii=False))
        tmp.replace(path)  # atomic on POSIX: a crash never leaves a half-written entry


# ------------------------------------------------------------------- usage logging
class UsageTracker:
    """Accumulates per-call usage and appends every call to JSONL logs."""

    def __init__(self, log_dir: str | Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.calls_path = self.log_dir / "model_calls.jsonl"
        self.parse_path = self.log_dir / "parse_failures.jsonl"
        self._lock = threading.Lock()
        self.records: list[CallRecord] = []

    def record(self, rec: CallRecord) -> None:
        with self._lock:
            self.records.append(rec)
            with self.calls_path.open("a") as f:
                f.write(json.dumps(asdict(rec)) + "\n")

    def record_parse_failure(self, model: str, error: str, raw_text: str, tag: str | None) -> None:
        with self._lock, self.parse_path.open("a") as f:
            f.write(json.dumps({"ts": time.time(), "model": model, "error": error,
                                "raw_text": raw_text, "tag": tag}) + "\n")

    @property
    def total_cost(self) -> float:
        return sum(r.cost_usd for r in self.records)

    @property
    def parse_failures(self) -> int:
        return sum(r.parse_failures for r in self.records)

    def summary(self) -> dict[str, Any]:
        live = [r for r in self.records if not r.cached]
        return {
            "calls": len(self.records), "cache_hits": len(self.records) - len(live),
            "input_tokens": sum(r.input_tokens for r in live),
            "output_tokens": sum(r.output_tokens for r in live),
            "cost_usd": round(self.total_cost, 6), "parse_failures": self.parse_failures,
        }


# ------------------------------------------------------------------------- retries
def with_retries(fn: Callable[[], Any], *, retryable: tuple[type[BaseException], ...],
                 max_retries: int, base_delay: float, max_delay: float,
                 on_retry: Callable[[int, BaseException, float], None] | None = None) -> Any:
    """Call fn, retrying `retryable` errors with exponential backoff and full jitter."""
    attempt = 0
    while True:
        try:
            return fn()
        except retryable as exc:
            if attempt >= max_retries:
                raise
            delay = random.uniform(0, min(max_delay, base_delay * 2 ** attempt))
            if on_retry:
                on_retry(attempt + 1, exc, delay)
            time.sleep(delay)
            attempt += 1


# --------------------------------------------------------------- tool-call parsing
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
_FENCE_RE = re.compile(r"```(?:json|tool_call)?\s*(\{.*?\})\s*```", re.S)
_NAME_KEY_RE = re.compile(r"[\"']name[\"']\s*:")


def _loads_lenient(text: str) -> Any:
    """json.loads, then common repairs: trailing commas, Python literals, single quotes."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    repaired = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        pass
    try:  # handles single quotes and True/False/None
        return ast.literal_eval(repaired)
    except (ValueError, SyntaxError):
        pass
    # Truncated output: try closing open braces.
    opens = repaired.count("{") - repaired.count("}")
    if 0 < opens <= 3:
        return json.loads(repaired + "}" * opens)
    raise ValueError(f"unparseable JSON: {text[:200]!r}")


def _to_tool_call(obj: Any) -> ToolCall:
    if not isinstance(obj, dict):
        raise ValueError(f"tool call is not an object: {type(obj).__name__}")
    if isinstance(obj.get("function"), dict):  # OpenAI-style {"function": {...}}
        obj = obj["function"]
    name = obj.get("name") or obj.get("tool") or obj.get("tool_name")
    if not isinstance(name, str) or not name:
        raise ValueError("tool call has no name")
    args = obj.get("arguments", obj.get("parameters", obj.get("args", {})))
    if isinstance(args, str):
        args = _loads_lenient(args) if args.strip() else {}
    if not isinstance(args, dict):
        raise ValueError(f"arguments are not an object for {name}")
    return ToolCall(name=name, arguments=args)


def parse_tool_calls(text: str, tool_names: Iterable[str] | None = None) -> Generation:
    """Parse an open model's raw completion into content + tool calls.

    Recognises Hermes/Qwen ``<tool_call>{...}</tool_call>`` blocks (including an
    unterminated final block), fenced JSON, and a bare JSON object. A completion
    with no tool-call markup is a plain message, not a failure. Markup that cannot
    be turned into a valid call sets ``parse_error``.
    """
    names = set(tool_names) if tool_names is not None else None
    candidates: list[str] = []
    stripped = text
    if "<tool_call>" in text:
        candidates = _TOOL_CALL_RE.findall(text)
        stripped = _TOOL_CALL_RE.sub("", text)
    elif (fences := _FENCE_RE.findall(text)) and any(_NAME_KEY_RE.search(f) for f in fences):
        candidates = fences
        stripped = _FENCE_RE.sub("", text)
    elif text.strip().startswith("{") and _NAME_KEY_RE.search(text):
        candidates = [text.strip()]
        stripped = ""
    content = stripped.strip() or None
    if not candidates:
        return Generation(content=content, tool_calls=[], raw_text=text)

    calls, errors = [], []
    for raw in candidates:
        try:
            call = _to_tool_call(_loads_lenient(raw))
        except (ValueError, json.JSONDecodeError) as exc:
            errors.append(str(exc))
            continue
        if names is not None and call.name not in names:
            errors.append(f"unknown tool {call.name!r}")
            continue
        calls.append(call)
    error = "; ".join(errors) if errors else None
    return Generation(content=content, tool_calls=calls, raw_text=text, parse_error=error)


# --------------------------------------------------------------------- base client
class ModelClient:
    """Shared caching, retry and logging. Subclasses implement `_generate_uncached`."""

    engine: str = "base"
    retryable: tuple[type[BaseException], ...] = ()

    def __init__(self, settings: dict[str, Any], tracker: UsageTracker | None = None,
                 cache: DiskCache | None = None):
        self.settings = settings
        self.key = settings["key"]
        self.model = settings["model"]
        self.max_tokens = int(settings.get("max_tokens", 4096))
        self.supports_temperature = bool(settings.get("supports_temperature", True))
        self.supports_seed = bool(settings.get("supports_seed", True))
        self.pricing = settings.get("pricing", {})
        self.tracker = tracker or UsageTracker(settings.get("log_dir", "logs"))
        self.cache = cache or DiskCache(settings.get("cache_dir", ".cache/llm"))
        self.tag: str | None = None  # set by callers to annotate log rows

    @property
    def name(self) -> str:
        return self.key

    def identity(self) -> dict[str, Any]:
        """Everything besides the request that changes outputs; part of the cache key."""
        return {"model": self.model, "engine": self.engine, "max_tokens": self.max_tokens}

    def cost(self, usage: dict[str, int]) -> float:
        p = self.pricing
        return (usage.get("input_tokens", 0) * p.get("input", 0.0)
                + usage.get("output_tokens", 0) * p.get("output", 0.0)
                + usage.get("cache_read_tokens", 0) * p.get("cache_read", 0.0)
                + usage.get("cache_write_tokens", 0) * p.get("cache_write", 0.0)) / 1e6

    def generate(self, messages: list[dict], tools: list[dict] | None = None,
                 temperature: float = 0.0, n: int = 1, seed: int = 0) -> list[Generation]:
        if n < 1:
            raise ValueError("n must be >= 1")
        messages = copy.deepcopy(messages)
        key = cache_key(self.identity(), messages, tools, temperature, seed, n)
        rec = CallRecord(ts=time.time(), model_key=self.key, model=self.model, engine=self.engine,
                         cache_key=key, cached=False, n=n, temperature_requested=temperature,
                         temperature_applied=self.supports_temperature, seed=seed,
                         seed_applied=self.supports_seed, tag=self.tag)
        hit = self.cache.get(key)
        if hit is not None:
            gens = [Generation.from_dict(g) for g in hit["generations"]]
            rec.cached = True
            rec.parse_failures = sum(g.parse_error is not None for g in gens)
            self.tracker.record(rec)
            return gens

        def note_retry(attempt: int, exc: BaseException, delay: float) -> None:
            rec.retries = attempt
            log.warning("%s call failed (%s: %s); retry %d in %.1fs", self.key,
                        type(exc).__name__, exc, attempt, delay)

        start = time.time()
        gens, usage = with_retries(
            lambda: self._generate_uncached(messages, tools, temperature, n, seed),
            retryable=self.retryable, max_retries=int(self.settings.get("max_retries", 5)),
            base_delay=float(self.settings.get("retry_base_delay_s", 2.0)),
            max_delay=float(self.settings.get("retry_max_delay_s", 60.0)), on_retry=note_retry)
        rec.latency_s = round(time.time() - start, 3)
        rec.input_tokens = usage.get("input_tokens", 0)
        rec.output_tokens = usage.get("output_tokens", 0)
        rec.cache_read_tokens = usage.get("cache_read_tokens", 0)
        rec.cache_write_tokens = usage.get("cache_write_tokens", 0)
        rec.cost_usd = self.cost(usage)
        for g in gens:
            if g.parse_error is not None:
                rec.parse_failures += 1
                self.tracker.record_parse_failure(self.model, g.parse_error, g.raw_text, self.tag)
                log.warning("%s parse failure: %s", self.key, g.parse_error)
        self.cache.set(key, {"identity": self.identity(), "generations": [g.to_dict() for g in gens],
                             "usage": usage, "created": time.time()})
        self.tracker.record(rec)
        return gens

    def _generate_uncached(self, messages: list[dict], tools: list[dict] | None,
                           temperature: float, n: int, seed: int
                           ) -> tuple[list[Generation], dict[str, int]]:
        raise NotImplementedError


def _tool_args_dict(tool_call: dict[str, Any]) -> dict[str, Any]:
    args = tool_call["function"].get("arguments", {})
    return json.loads(args) if isinstance(args, str) else (args or {})


# ------------------------------------------------------------ Backend A: Anthropic
def to_anthropic(messages: list[dict]) -> tuple[str, list[dict]]:
    """Convert OpenAI-format messages to (system, Anthropic messages).

    Thinking blocks are never replayed: the policies may substitute or synthesize
    assistant turns, so prior turns are sent as text/tool_use only.
    """
    system_parts: list[str] = []
    out: list[dict] = []

    def push(role: str, blocks: list[dict]) -> None:
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})

    for m in messages:
        role = m["role"]
        if role == "system":
            system_parts.append(m["content"])
        elif role == "user":
            push("user", [{"type": "text", "text": m["content"] or "(empty)"}])
        elif role == "assistant":
            blocks: list[dict] = []
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            for tc in m.get("tool_calls") or []:
                blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"],
                               "input": _tool_args_dict(tc)})
            push("assistant", blocks or [{"type": "text", "text": "(no content)"}])
        elif role == "tool":
            push("user", [{"type": "tool_result", "tool_use_id": m["tool_call_id"],
                           "content": m["content"] or "(empty)"}])
        else:
            raise ValueError(f"unsupported role {role!r}")
    return "\n\n".join(system_parts), out


def to_anthropic_tools(tools: list[dict] | None) -> list[dict]:
    return [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
             "input_schema": t["function"].get("parameters", {"type": "object", "properties": {}})}
            for t in tools or []]


class AnthropicClient(ModelClient):
    engine = "anthropic"

    def __init__(self, settings: dict[str, Any], **kw: Any):
        super().__init__(settings, **kw)
        import anthropic

        # Our with_retries is the single retry layer, so it can log each retry.
        self._client = anthropic.Anthropic(max_retries=0)
        self.retryable = (anthropic.RateLimitError, anthropic.APIConnectionError,
                          anthropic.APITimeoutError, anthropic.InternalServerError)
        self.effort = settings.get("effort")
        self.prompt_caching = bool(settings.get("prompt_caching", True))

    def identity(self) -> dict[str, Any]:
        return {**super().identity(), "effort": self.effort}

    def _generate_uncached(self, messages, tools, temperature, n, seed):
        system, msgs = to_anthropic(messages)
        kwargs: dict[str, Any] = {"model": self.model, "max_tokens": self.max_tokens,
                                  "messages": msgs}
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = to_anthropic_tools(tools)
            kwargs["tool_choice"] = {"type": "auto"}  # forced tool_choice is rejected on 5.x
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        if self.prompt_caching:
            kwargs["cache_control"] = {"type": "ephemeral"}
        gens, usage = [], {"input_tokens": 0, "output_tokens": 0,
                           "cache_read_tokens": 0, "cache_write_tokens": 0}
        # No native n on the Messages API: draw n independent samples.
        for _ in range(n):
            resp = self._client.messages.create(**kwargs)
            u = resp.usage
            usage["input_tokens"] += u.input_tokens or 0
            usage["output_tokens"] += u.output_tokens or 0
            usage["cache_read_tokens"] += getattr(u, "cache_read_input_tokens", 0) or 0
            usage["cache_write_tokens"] += getattr(u, "cache_creation_input_tokens", 0) or 0
            texts = [b.text for b in resp.content if b.type == "text"]
            calls = [ToolCall(name=b.name, arguments=dict(b.input), id=b.id)
                     for b in resp.content if b.type == "tool_use"]
            content = "\n".join(texts).strip() or None
            error = None
            if resp.stop_reason == "refusal":
                error = "refusal"
            elif resp.stop_reason == "max_tokens" and not calls:
                error = "max_tokens"
            gens.append(Generation(content=content, tool_calls=calls,
                                   raw_text=json.dumps([b.model_dump() for b in resp.content
                                                        if b.type != "thinking"]),
                                   finish_reason=resp.stop_reason, parse_error=error))
        return gens, usage


# ------------------------------------------------------------ Backend B: open model
def to_template_messages(messages: list[dict]) -> list[dict]:
    """HF chat templates (Qwen2.5 included) expect tool-call arguments as dicts."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{"type": "function", "id": tc.get("id"),
                                "function": {"name": tc["function"]["name"],
                                             "arguments": _tool_args_dict(tc)}}
                               for tc in m["tool_calls"]]
            m.setdefault("content", "")
            m["content"] = m["content"] or ""
        out.append(m)
    return out


class OpenModelClient(ModelClient):
    """Open model through vLLM (/v1/completions) with an HF Transformers fallback."""

    def __init__(self, settings: dict[str, Any], **kw: Any):
        super().__init__(settings, **kw)
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model)
        self.base_url = settings.get("vllm_base_url", "http://localhost:8000/v1").rstrip("/")
        requested = settings.get("engine", "auto")
        if requested == "auto":
            requested = "vllm" if self._vllm_alive() else "hf"
            if requested == "hf":
                log.warning("vLLM server at %s unreachable; using HF Transformers", self.base_url)
        if requested not in {"vllm", "hf"}:
            raise ValueError(f"engine must be vllm, hf or auto, not {requested!r}")
        self.engine = requested
        self._hf_model = None
        if self.engine == "vllm":
            import openai

            self._oa = openai.OpenAI(base_url=self.base_url,
                                     api_key=os.environ.get("VLLM_API_KEY", "EMPTY"), max_retries=0)
            self.retryable = (openai.APIConnectionError, openai.APITimeoutError,
                              openai.RateLimitError, openai.InternalServerError)
        else:
            self.retryable = ()

    def _vllm_alive(self) -> bool:
        import urllib.request

        try:
            with urllib.request.urlopen(self.base_url + "/models", timeout=3) as r:
                return r.status == 200
        except Exception:
            return False

    def render(self, messages: list[dict], tools: list[dict] | None) -> str:
        return self.tokenizer.apply_chat_template(
            to_template_messages(messages), tools=tools or None, add_generation_prompt=True,
            tokenize=False)

    def _generate_uncached(self, messages, tools, temperature, n, seed):
        prompt = self.render(messages, tools)
        if self.engine == "vllm":
            texts, finish, usage = self._complete_vllm(prompt, temperature, n, seed)
        else:
            texts, finish, usage = self._complete_hf(prompt, temperature, n, seed)
        names = [t["function"]["name"] for t in tools or []]
        gens = []
        for text, reason in zip(texts, finish):
            g = parse_tool_calls(text, names)
            g.finish_reason = reason
            gens.append(g)
        return gens, usage

    def _complete_vllm(self, prompt: str, temperature: float, n: int, seed: int):
        resp = self._oa.completions.create(model=self.model, prompt=prompt, max_tokens=self.max_tokens,
                                           temperature=temperature, n=n, seed=seed)
        choices = sorted(resp.choices, key=lambda c: c.index)
        usage = {"input_tokens": resp.usage.prompt_tokens, "output_tokens": resp.usage.completion_tokens}
        return [c.text for c in choices], [c.finish_reason for c in choices], usage

    def _load_hf(self):
        if self._hf_model is None:
            import torch
            from transformers import AutoModelForCausalLM

            device = self.settings.get("hf_device", "auto")
            if device == "auto":
                device = ("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
            dtype_name = self.settings.get("hf_dtype", "auto")
            if dtype_name == "auto":
                dtype = torch.bfloat16 if device == "cuda" else torch.float16 if device == "mps" else torch.float32
            else:
                dtype = getattr(torch, dtype_name)
            self._hf_model = AutoModelForCausalLM.from_pretrained(self.model, torch_dtype=dtype).to(device)
            self._hf_model.eval()
            self._hf_device = device
        return self._hf_model

    def _complete_hf(self, prompt: str, temperature: float, n: int, seed: int):
        import torch

        model = self._load_hf()
        enc = self.tokenizer(prompt, return_tensors="pt").to(self._hf_device)
        torch.manual_seed(seed)
        sample = temperature > 0
        gen_kwargs: dict[str, Any] = {"max_new_tokens": self.max_tokens, "do_sample": sample,
                                      "num_return_sequences": n if sample else 1,
                                      "pad_token_id": self.tokenizer.eos_token_id}
        if sample:
            gen_kwargs["temperature"] = temperature
        else:  # silence warnings from the model's sampling defaults
            gen_kwargs.update(temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        prompt_len = enc["input_ids"].shape[1]
        texts, finish, completion_tokens = [], [], 0
        for row in out:
            new = row[prompt_len:]
            eos = (new == self.tokenizer.eos_token_id).nonzero()
            if len(eos):
                new = new[: int(eos[0])]
            completion_tokens += len(new)
            texts.append(self.tokenizer.decode(new, skip_special_tokens=True))
            finish.append("stop" if len(new) < self.max_tokens else "length")
        if not sample and n > 1:  # greedy decoding: all n samples are identical
            texts, finish = texts * n, finish * n
        usage = {"input_tokens": prompt_len * len(out), "output_tokens": completion_tokens}
        return texts, finish, usage


# ------------------------------------------------------------------------- factory
def get_client(key: str, tracker: UsageTracker | None = None,
               config: dict[str, Any] | None = None) -> ModelClient:
    """Build a client from configs/models.yaml (`api`, `open`, or any other key)."""
    settings = model_settings(key, config)
    backend = settings["backend"]
    if backend == "anthropic":
        return AnthropicClient(settings, tracker=tracker)
    if backend == "open":
        return OpenModelClient(settings, tracker=tracker)
    raise ValueError(f"Unknown backend {backend!r}")
