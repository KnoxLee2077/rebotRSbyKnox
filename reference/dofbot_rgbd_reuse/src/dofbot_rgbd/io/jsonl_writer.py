"""JSONL writer for TargetObservation3D results (section 8.6).

The first line of every file is a meta record carrying the schema version,
unit conventions and a snapshot of the configuration, so downstream consumers
(hand-eye calibration, arm control) know exactly what produced the data.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterator

from dofbot_rgbd.models import TargetObservation3D

logger = logging.getLogger(__name__)

JSONL_SCHEMA = 1


class JsonlWriter:
    def __init__(self, path: str):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self._path, "w", encoding="utf-8")
        self._meta_written = False

    def write_meta(self, meta: dict[str, Any]) -> None:
        if self._meta_written:
            return
        record = {
            "type": "meta",
            "jsonl_schema_version": JSONL_SCHEMA,
            **meta,
        }
        self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._meta_written = True

    def write_observation(self, obs: TargetObservation3D) -> None:
        if not self._meta_written:
            logger.warning("writing observations before meta; write_meta() was not called")
        self._file.write(json.dumps(obs.to_dict(), ensure_ascii=False) + "\n")

    def flush(self) -> None:
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    @property
    def path(self) -> Path:
        return self._path


def read_jsonl(path: str) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
