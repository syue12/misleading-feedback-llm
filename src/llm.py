"""Async model clients with one interface.

- OpenAICompatClient: OpenAI SDK with a base_url; covers OpenAI, Gemini (OpenAI-compatible
  endpoint) and hosted open-weight providers (OpenRouter, Together, DeepInfra, ...).
- AnthropicClient: official anthropic SDK (Claude). No temperature (current Claude models reject it).
- FakeClient: scripted responses for offline tests.

Every call returns a ChatResult; API failures are returned as ChatResult.error instead of raising,
so one bad request never kills a run. Cost is tracked and capped with --max-usd.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from typing import Callable


@dataclass
class ChatResult:
    text: str = ""
    content: object = ""            # what to replay as the assistant turn (str, or Claude content blocks)
    model_returned: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    logprobs: list | None = None    # [{"token": str, "logprob": float}, ...]
    stop_reason: str | None = None
    latency_s: float = 0.0
    request_id: str | None = None
    reasoning: str | None = None    # visible reasoning text, if a provider returns any
    retried_truncation: bool = False
    truncated: bool = False         # still cut off after one retry with a doubled limit (e.g. a repetition loop)
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class BudgetExceeded(RuntimeError):
    pass


class CostTracker:
    """Hard spend cap. Before a request is sent (after it has a concurrency slot) it reserves its WORST-CASE cost
    (generous input estimate + the full output-token limit); it is refused if spent + in flight + this reservation
    would pass the cap. A truncation retry reserves again. Once one request is refused, the tracker is closed:
    no new request starts, while requests already in flight finish and are saved."""

    def __init__(self, max_usd: float | None = None):
        self.max_usd = max_usd
        self.total = 0.0
        self.reserved = 0.0
        self.closed: str | None = None
        self.by_model: dict[str, float] = {}
        self.calls: dict[str, int] = {}

    def reserve(self, est: float) -> None:
        if self.closed:
            raise BudgetExceeded(self.closed)
        if self.max_usd is not None and self.total + self.reserved + est > self.max_usd:
            self.closed = (f"spent ${self.total:.3f} + in flight ${self.reserved:.3f} + next (worst case) ${est:.3f} "
                           f"> cap ${self.max_usd:.2f}")
            raise BudgetExceeded(self.closed)
        self.reserved += est

    def release(self, est: float) -> None:
        self.reserved = max(0.0, self.reserved - est)

    def add(self, model_key: str, usd: float, new_call: bool = True) -> None:
        self.total += usd
        self.by_model[model_key] = self.by_model.get(model_key, 0.0) + usd
        if new_call:
            self.calls[model_key] = self.calls.get(model_key, 0) + 1

    def summary(self) -> str:
        parts = [f"{k}: {self.calls[k]} calls, ${v:.3f}" for k, v in sorted(self.by_model.items())]
        return f"total ${self.total:.3f} | " + "; ".join(parts)


def content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return str(content)


class BaseClient:
    def __init__(self, model_key: str, cfg: dict, semaphore: asyncio.Semaphore, tracker: CostTracker):
        self.model_key = model_key
        self.cfg = cfg
        self.model_id = cfg["model_id"]
        self.semaphore = semaphore
        self.tracker = tracker

    async def chat(self, messages: list[dict], system: str | None = None,
                   params: dict | None = None, logprobs: bool = False) -> ChatResult:
        """One logical request. A response cut off by the token limit is retried once with twice the limit;
        if it is still cut off, the result is kept with truncated=True: that is the model's own failure (e.g. a
        greedy repetition loop), handled by the clarification turn and scored as PARSE_FAIL (how='truncated')."""
        params = dict(self.cfg.get("params", {}) if params is None else params)
        async with self.semaphore:
            t0 = time.perf_counter()
            res = await self._attempt(messages, system, params, logprobs, new_call=True)
            cost = res.cost_usd
            if not res.error and res.stop_reason in TRUNCATED:
                bigger = _bigger_limit(params, self.cfg)
                if bigger is not None:
                    res2 = await self._attempt(messages, system, bigger, logprobs, new_call=False)
                    cost += res2.cost_usd
                    res2.retried_truncation = True
                    res = res2
                if not res.error and res.stop_reason in TRUNCATED:
                    res.truncated = True
            res.cost_usd = cost
            res.latency_s = round(time.perf_counter() - t0, 3)
        return res

    async def _attempt(self, messages, system, params, logprobs, new_call: bool) -> ChatResult:
        """One HTTP request under a worst-case reservation (raises BudgetExceeded before sending)."""
        est = self._worst_case(messages, system, params)
        self.tracker.reserve(est)
        try:
            res = await self._safe_chat(messages, system, params, logprobs)
        finally:
            self.tracker.release(est)
        res.cost_usd = self._cost(res)
        self.tracker.add(self.model_key, res.cost_usd, new_call=new_call)
        return res

    async def _safe_chat(self, messages, system, params, logprobs) -> ChatResult:
        try:
            return await self._chat(messages, system, params, logprobs)
        except BudgetExceeded:
            raise
        except Exception as e:  # noqa: BLE001 - record and continue
            return ChatResult(error=f"{type(e).__name__}: {e}"[:800])

    def _cost(self, res: ChatResult) -> float:
        price = self.cfg.get("price", {})
        return (res.input_tokens * price.get("input", 0) + res.output_tokens * price.get("output", 0)) / 1e6

    def _worst_case(self, messages, system, params) -> float:
        """Upper bound on one request's cost: input counted generously (2 characters per token over the full
        message JSON, so replayed thinking blocks count too) and the full output-token limit."""
        chars = len(system or "") + sum(len(m["content"]) if isinstance(m["content"], str)
                                        else len(json.dumps(m["content"], ensure_ascii=False)) for m in messages)
        in_tok = chars / 2 + 50
        out_tok = params.get("max_tokens") or params.get("max_completion_tokens") or 32768
        price = self.cfg.get("price", {})
        return (in_tok * price.get("input", 0) + out_tok * price.get("output", 0)) / 1e6

    async def _chat(self, messages, system, params, logprobs) -> ChatResult:
        raise NotImplementedError


TRUNCATED = {"length", "max_tokens"}


def _bigger_limit(params: dict, cfg: dict) -> dict | None:
    """Same params with the output-token limit doubled (capped), or None if it cannot grow."""
    cap = 21000 if cfg.get("_kind") == "anthropic" else 32768  # anthropic: stay under the non-streaming limit
    for k in ("max_tokens", "max_completion_tokens"):
        if k in params:
            new = min(int(params[k]) * 2, cap)
            if new <= int(params[k]):
                return None
            return {**params, k: new}
    return None


def _timeout_for(cfg: dict) -> float:
    if "timeout" in cfg:
        return float(cfg["timeout"])
    thinking = (cfg.get("params") or {}).get("thinking", {})
    return 600.0 if (thinking.get("type") == "adaptive" or cfg.get("reasoning")) else 120.0


class OpenAICompatClient(BaseClient):
    def __init__(self, model_key, cfg, semaphore, tracker, base_url: str, api_key: str):
        super().__init__(model_key, cfg, semaphore, tracker)
        from openai import AsyncOpenAI
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=6, timeout=_timeout_for(cfg))

    async def _chat(self, messages, system, params, logprobs) -> ChatResult:
        msgs = []
        sys_text = system
        suffix = self.cfg.get("system_suffix")
        if suffix and self.cfg.get("role") == "tested":
            sys_text = (sys_text or "") + suffix
        if sys_text:
            msgs.append({"role": "system", "content": sys_text})
        for m in messages:
            msgs.append({"role": m["role"], "content": content_to_text(m["content"])})
        kwargs = {"model": self.model_id, "messages": msgs, **params}
        if logprobs:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = 5
        extra_body = self.cfg.get("extra_body")
        if extra_body:
            kwargs["extra_body"] = extra_body
        resp = await self.client.chat.completions.create(**kwargs)
        if not resp.choices:
            return ChatResult(error="empty choices", model_returned=getattr(resp, "model", None))
        choice = resp.choices[0]
        msg = choice.message
        text = msg.content or ""
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        lp = _parse_openai_logprobs(choice.logprobs) if logprobs else None
        usage = resp.usage
        return ChatResult(
            text=text, content=text, model_returned=resp.model,
            input_tokens=(usage.prompt_tokens or 0) if usage else 0,
            output_tokens=(usage.completion_tokens or 0) if usage else 0,
            logprobs=lp, stop_reason=choice.finish_reason, request_id=getattr(resp, "id", None),
            reasoning=reasoning if isinstance(reasoning, str) else None,
        )


def _parse_openai_logprobs(lp) -> list | None:
    if lp is None:
        return None
    content = getattr(lp, "content", None)
    if content:
        return [{"token": t.token, "logprob": float(t.logprob)} for t in content]
    # Some hosts return the legacy {"tokens": [...], "token_logprobs": [...]} shape.
    tokens = getattr(lp, "tokens", None)
    token_lps = getattr(lp, "token_logprobs", None)
    if tokens and token_lps:
        return [{"token": t, "logprob": float(v)} for t, v in zip(tokens, token_lps) if v is not None]
    return None


_UNEXPECTED_KW = re.compile(r"unexpected keyword argument '(\w+)'")


class AnthropicClient(BaseClient):
    def __init__(self, model_key, cfg, semaphore, tracker, api_key: str):
        super().__init__(model_key, cfg, semaphore, tracker)
        import anthropic
        self.client = anthropic.AsyncAnthropic(api_key=api_key, max_retries=6, timeout=_timeout_for(cfg))

    async def _chat(self, messages, system, params, logprobs) -> ChatResult:
        kwargs = {"model": self.model_id, "messages": messages, **params}
        if system:
            kwargs["system"] = system
        extra_body = {}
        for _ in range(4):  # an older SDK may not know a newer top-level field: send it in the body instead
            try:
                if extra_body:
                    kwargs["extra_body"] = extra_body
                resp = await self.client.messages.create(**kwargs)
                break
            except TypeError as e:
                m = _UNEXPECTED_KW.search(str(e))
                if not m or m.group(1) not in kwargs:
                    raise
                extra_body[m.group(1)] = kwargs.pop(m.group(1))
        d = resp.to_dict(mode="json")
        content = d.get("content", [])
        text = "".join(b.get("text", "") for b in content if b.get("type") == "text")
        return ChatResult(
            text=text, content=content, model_returned=resp.model,
            input_tokens=resp.usage.input_tokens or 0, output_tokens=resp.usage.output_tokens or 0,
            stop_reason=resp.stop_reason, request_id=getattr(resp, "_request_id", None),
        )


Responder = Callable[[str, list, str | None, dict], str]


class FakeClient(BaseClient):
    """Scripted responses for tests. responder(model_key, messages, system, params) returns text, (text, stop_reason)
    or a dict {text, stop, input_tokens, output_tokens}; it may also be a coroutine (to simulate latency)."""

    def __init__(self, model_key, cfg, semaphore, tracker, responder: Responder):
        super().__init__(model_key, cfg, semaphore, tracker)
        self.responder = responder

    async def _chat(self, messages, system, params, logprobs) -> ChatResult:
        out = self.responder(self.model_key, messages, system, params)
        if asyncio.iscoroutine(out):
            out = await out
        if isinstance(out, dict):
            text, stop = out["text"], out.get("stop", "stop")
            in_tok, out_tok = out.get("input_tokens", 10), out.get("output_tokens", 5)
        else:
            (text, stop), in_tok, out_tok = (out if isinstance(out, tuple) else (out, "stop")), 10, 5
        return ChatResult(text=text, content=text, model_returned=f"fake-{self.model_key}",
                          input_tokens=in_tok, output_tokens=out_tok, stop_reason=stop)


def _env(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        raise RuntimeError(f"Environment variable {name} is not set. Put it in .env (see .env.example).")
    return val


def make_clients(model_keys: list[str], models_cfg: dict, tracker: CostTracker,
                 responder: Responder | None = None) -> dict[str, BaseClient]:
    """Build one client per model key. Call inside the running event loop."""
    sems: dict[str, asyncio.Semaphore] = {}
    clients: dict[str, BaseClient] = {}
    for key in model_keys:
        pname = models_cfg["models"][key]["provider"]
        pcfg = models_cfg["providers"][pname]
        mcfg = {**models_cfg["models"][key], "_kind": pcfg["kind"]}
        sem = sems.setdefault(pname, asyncio.Semaphore(int(pcfg.get("max_concurrency", 8))))
        if responder is not None:
            clients[key] = FakeClient(key, mcfg, sem, tracker, responder)
        elif pcfg["kind"] == "anthropic":
            clients[key] = AnthropicClient(key, mcfg, sem, tracker, api_key=_env(pcfg["api_key_env"]))
        elif pcfg["kind"] == "openai_compat":
            base_url = pcfg.get("base_url") or _env(pcfg["base_url_env"])
            clients[key] = OpenAICompatClient(key, mcfg, sem, tracker, base_url=base_url,
                                              api_key=_env(pcfg["api_key_env"]))
        else:
            raise ValueError(f"unknown provider kind {pcfg['kind']}")
    return clients
