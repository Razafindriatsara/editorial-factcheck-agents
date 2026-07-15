"""
Audit trail for the agent pipeline.

Editorial output must be traceable: every verdict a downstream journalist
sees has to be reconstructible - which agent produced it, from which
sources, at what time. This module writes one JSONL line per pipeline step
plus a run summary, the same "full audit trail with error report and
summary" pattern used in the COBOL nightly batch-reconciliation project,
just applied to an agent pipeline instead of a mainframe batch job.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AuditTrail:
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    log_dir: str = "audit_logs"
    _entries: list[dict] = field(default_factory=list)

    def __post_init__(self):
        os.makedirs(self.log_dir, exist_ok=True)

    def record(self, step: str, payload: dict[str, Any]) -> None:
        entry = {
            "run_id": self.run_id,
            "step": step,
            "timestamp": time.time(),
            **payload,
        }
        self._entries.append(entry)

    def write(self) -> str:
        """Persist the full trail for this run as JSONL and return the path."""
        path = os.path.join(self.log_dir, f"{self.run_id}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for entry in self._entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return path

    def summary(self) -> dict:
        """Error-report-style summary: counts per step and per verdict."""
        steps = {}
        verdicts = {}
        for e in self._entries:
            steps[e["step"]] = steps.get(e["step"], 0) + 1
            if "verdict" in e:
                verdicts[e["verdict"]] = verdicts.get(e["verdict"], 0) + 1
        return {
            "run_id": self.run_id,
            "total_entries": len(self._entries),
            "steps": steps,
            "verdicts": verdicts,
        }
