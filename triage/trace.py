"""Local JSONL tracing. LangSmith tracing runs alongside it when LANGSMITH_TRACING=true."""

import json
import time
from pathlib import Path


class Trace:
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.events = []

    def log(self, event: str, **fields):
        record = {"ts": round(time.time(), 3), "event": event, **fields}
        self.events.append(record)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")

    def summary(self) -> dict:
        models = [e for e in self.events if e["event"] == "model_call"]
        tools = [e for e in self.events if e["event"] == "tool_call"]
        return {
            "model_calls": len(models),
            "model_ms": sum(e["ms"] for e in models),
            "input_tokens": sum(e["input_tokens"] for e in models),
            "output_tokens": sum(e["output_tokens"] for e in models),
            "tool_calls": len(tools),
            "tool_failures": sum(1 for e in tools if not e["ok"]),
            "retries": sum(e["attempts"] - 1 for e in tools),
        }
