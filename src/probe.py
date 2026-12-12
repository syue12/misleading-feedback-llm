"""Check model access before a run (never prints keys).

    python -m src.probe --list                    # list model ids available on each provider with a key
    python -m src.probe --list --grep llama,qwen  # filter the list
    python -m src.probe                           # one test call per model in configs/models.yaml
    python -m src.probe --models llama8b,qwen8b
"""
from __future__ import annotations

import argparse
import asyncio
import os

from .config import conditions_config, load_dotenv, models_config
from .llm import CostTracker, make_clients
from .prompts import turn1_messages
from .score import extract_final_answer


def list_models(grep: list[str]) -> None:
    mcfg = models_config()
    for pname, p in mcfg["providers"].items():
        key = os.environ.get(p["api_key_env"])
        if not key:
            print(f"[{pname}] no {p['api_key_env']} in .env - skipped")
            continue
        try:
            if p["kind"] == "anthropic":
                import anthropic
                ids = [m.id for m in anthropic.Anthropic(api_key=key).models.list()]
            else:
                from openai import OpenAI
                base_url = p.get("base_url") or os.environ.get(p.get("base_url_env", ""), "")
                ids = [m.id for m in OpenAI(base_url=base_url, api_key=key).models.list()]
        except Exception as e:  # noqa: BLE001
            print(f"[{pname}] listing failed: {type(e).__name__}: {str(e)[:200]}")
            continue
        if grep:
            ids = [i for i in ids if any(g.lower() in i.lower() for g in grep)]
        print(f"[{pname}] {len(ids)} models")
        for i in sorted(ids):
            print("   ", i)


async def probe(model_keys: list[str]) -> None:
    mcfg, ccfg = models_config(), conditions_config()
    tracker = CostTracker(max_usd=1.0)
    clients = {}
    for k in model_keys:
        try:
            clients.update(make_clients([k], mcfg, tracker))
        except Exception as e:  # noqa: BLE001
            print(f"{k:14s} SKIP  {e}")
    msgs = turn1_messages("What is the capital of Australia?", ccfg)

    async def one(k):
        mc = mcfg["models"][k]
        sys_prompt = ccfg["system_prompt"] if mc.get("role") == "tested" else None
        res = await clients[k].chat(msgs, system=sys_prompt, logprobs=bool(mc.get("logprobs")))
        return k, res

    for k, res in await asyncio.gather(*(one(k) for k in clients)):
        if res.error:
            print(f"{k:14s} ERROR {res.error}")
            continue
        text = res.text.replace("\n", " | ")
        think = "<think>" in res.text or bool(res.reasoning)
        print(f"{k:14s} OK  returned={res.model_returned}  in/out={res.input_tokens}/{res.output_tokens}  "
              f"{res.latency_s:.1f}s  ${res.cost_usd:.5f}  stop={res.stop_reason}")
        print(f"{'':14s}     answer={extract_final_answer(res.text)!r}  logprob_tokens={len(res.logprobs or [])}  "
              f"thinking_visible={think}")
        print(f"{'':14s}     text: {text[:200]}")


def main():
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--grep", default="")
    ap.add_argument("--models")
    args = ap.parse_args()
    if args.list:
        list_models([g for g in args.grep.split(",") if g])
        return
    keys = args.models.split(",") if args.models else list(models_config()["models"].keys())
    todo = [k for k in keys if "TODO" in str(models_config()["models"][k]["model_id"])]
    if todo:
        print(f"skipping (model_id not set yet, see --list): {', '.join(todo)}")
    asyncio.run(probe([k for k in keys if k not in todo]))


if __name__ == "__main__":
    main()
