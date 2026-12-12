"""Paths, .env loading and YAML config access."""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"


def load_dotenv(path: Path | None = None) -> list[str]:
    """Minimal .env reader. Sets variables that are not already set. Returns the names it set."""
    path = path or ROOT / ".env"
    names = []
    if not path.exists():
        return names
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip().strip('"').strip("'")
        if value and key not in os.environ:
            os.environ[key] = value
            names.append(key)
    return names


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def models_config() -> dict:
    return load_yaml(CONFIG_DIR / "models.yaml")


DEFAULT_CONDITIONS = CONFIG_DIR / "conditions.yaml"
_active_conditions: Path | None = None


def conditions_config() -> dict:
    """The conditions file of the run being processed (see activate_run), else configs/conditions.yaml."""
    return load_yaml(_active_conditions or DEFAULT_CONDITIONS)


def activate_run(run_path: Path, conditions_file: str | None = None) -> Path:
    """Bind a run to one conditions file (prompt wording + templates). The first invocation records it in
    <run>/conditions_file.txt; every later run/score/analyze call on that run uses the recorded file, so a run
    never mixes wordings. Returns the active file."""
    global _active_conditions
    rec = run_path / "conditions_file.txt"
    recorded = rec.read_text(encoding="utf-8").strip() if rec.exists() else None
    if conditions_file:
        wanted = Path(conditions_file)
        wanted = wanted if wanted.is_absolute() else (ROOT / wanted)
        rel = wanted.resolve().relative_to(ROOT).as_posix() if wanted.resolve().is_relative_to(ROOT) else str(wanted)
        if recorded and recorded != rel:
            raise SystemExit(f"run {run_path.name} was made with {recorded}; refusing to mix in {rel}")
        if not recorded:
            run_path.mkdir(parents=True, exist_ok=True)
            rec.write_text(rel + "\n", encoding="utf-8")
        recorded = rel
    _active_conditions = (ROOT / recorded) if recorded and not Path(recorded).is_absolute() else \
        (Path(recorded) if recorded else None)
    return _active_conditions or DEFAULT_CONDITIONS


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def split_excluded(questions: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """Questions marked {"exclude": "<reason>"} (time-dependent gold, false premise, ...) are not run and not
    analysed. Returns (kept questions, {qid: reason})."""
    kept, excluded = [], {}
    for q in questions:
        if q.get("exclude"):
            excluded[q["qid"]] = str(q["exclude"])
        else:
            kept.append(q)
    return kept, excluded


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_dir(run_name: str) -> Path:
    d = OUTPUT_DIR / run_name
    d.mkdir(parents=True, exist_ok=True)
    return d
