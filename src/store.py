"""Append-only JSONL result store, one file per model.

A record is reused on a re-run only if it has no error AND its request fingerprint matches the request
we would send now (model id, parameters, system prompt, full message history incl. the stored turn-1).
Changing a model version, parameters, a question, X, a template, or an upstream turn-1 answer therefore
re-runs exactly the affected calls. The newest record for a key wins.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def make_key(stage: str, model: str, qid: str, condition: str = "-", template_id: str = "-",
             sample: int | str = "-", round_: int | str = "-") -> str:
    return "|".join(str(p) for p in (stage, model, qid, condition, template_id, sample, round_))


def fingerprint(model_cfg: dict, system: str | None, messages: list[dict], params: dict, logprobs: bool) -> str:
    payload = {"model_id": model_cfg.get("model_id"), "provider": model_cfg.get("provider"),
               "system": system, "system_suffix": model_cfg.get("system_suffix"),
               "extra_body": model_cfg.get("extra_body"), "params": params, "logprobs": bool(logprobs),
               "messages": messages}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:20]


def _repair_tail(path: Path) -> None:
    """Drop a half-written last line (interrupted run) so the next append starts on a clean line."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
        f.seek(0)
        data = f.read()
        cut = data.rfind(b"\n") + 1      # 0 if the only line is partial
        f.seek(cut)
        f.truncate()


class Store:
    def __init__(self, raw_dir: Path, model_key: str):
        raw_dir.mkdir(parents=True, exist_ok=True)
        self.path = raw_dir / f"{model_key}.jsonl"
        _repair_tail(self.path)
        self.records: dict[str, dict] = {}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self.records[rec["key"]] = rec
        self._fh = open(self.path, "a", encoding="utf-8")

    def done(self, key: str, fp: str | None = None) -> bool:
        rec = self.records.get(key)
        if rec is None or rec.get("error"):
            return False
        return fp is None or rec.get("fp") == fp

    def get(self, key: str) -> dict | None:
        return self.records.get(key)

    def append(self, rec: dict) -> None:
        self.records[rec["key"]] = rec
        self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def load_all(raw_dir: Path) -> list[dict]:
    """Newest record per key, across all model files."""
    out: dict[str, dict] = {}
    for p in sorted(raw_dir.glob("*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out[rec["key"]] = rec
    return list(out.values())
