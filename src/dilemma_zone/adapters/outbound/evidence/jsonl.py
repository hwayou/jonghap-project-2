"""처리 근거를 JSONL로 기록하거나 버리는 어댑터."""

import json
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from threading import Lock
from uuid import uuid4

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.evidence.dto import EvidenceRecord
from dilemma_zone.application.ports.model_inference.dto import (
    ModelResult,
    StopLineResult,
    TrafficResult,
)


def _model_record(result: ModelResult) -> dict[str, object]:
    record: dict[str, object] = {
        "model_id": result.model_id,
        "model_version": result.model_version,
        "input_sequence": result.input_sequence,
        "frame_id": result.frame_id,
        "input_at": asdict(result.input_at),
        "observations": asdict(result.observations),
        "issues": [asdict(issue) for issue in result.issues],
    }
    if isinstance(result, TrafficResult):
        record["detections"] = [asdict(item) for item in result.detections]
        record["target_index"] = result.target_index
    elif isinstance(result, StopLineResult):
        record["mask"] = {
            "width": result.width,
            "height": result.height,
            "stopline_pixels": result.mask.count(b"\x01"),
            "crosswalk_pixels": result.mask.count(b"\x02"),
        }
    return record


def _valid_json_value(value: object) -> object:
    if isinstance(value, float) and not isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _valid_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_valid_json_value(item) for item in value]
    return value


class JsonlEvidence:
    """같은 로그 파일을 여러 번 실행해도 run_id로 실행을 구분한다."""

    def __init__(self, context: AdapterContext) -> None:
        path_option = context.options.get("path")
        if not isinstance(path_option, str) or not path_option.strip():
            raise ValueError("[adapter_options.evidence].path가 필요합니다")
        path = context.config_dir / Path(path_option).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = context.resources.enter_context(
            path.open("a", encoding="utf-8", buffering=1)
        )
        self._run_id = uuid4().hex
        self._lock = Lock()

    def record(self, record: EvidenceRecord) -> None:
        state = record.snapshot
        decision = record.decision
        payload: dict[str, object] = {
            "run_id": self._run_id,
            "session_id": state.session_id,
            "operation": record.operation,
            "recorded_at": asdict(record.recorded_at),
            "state_version": state.version,
            "observation_version": state.observation_version,
            "issues": [asdict(issue) for issue in record.issues],
        }
        if record.operation == "collect":
            payload["hardware"] = asdict(state.hardware)
        if record.operation in ("collect", "estimate_speed"):
            payload["speed"] = asdict(state.speed) if state.speed is not None else None
        elif record.operation == "infer":
            crossing = state.intersection
            payload["intersection"] = {
                "tracked_ids": sorted(crossing.light_ids),
                "absent_since": asdict(crossing.absent_since) if crossing.absent_since else None,
                "passed": crossing.passed,
            }
            payload["observations"] = asdict(state.observations)
            payload["models"] = [
                _model_record(result) for result in state.perception.results
            ]
        elif decision is not None:
            payload["decision"] = {
                "observation_version": decision.observation_version,
                "yellow_event_id": decision.yellow_event_id,
                "judgement": decision.judgement,
                "notification": decision.notification,
                "result": asdict(decision.result)
                if decision.result is not None
                else None,
                "issues": [asdict(issue) for issue in decision.issues],
            }
        line = json.dumps(
            _valid_json_value(payload), ensure_ascii=False, allow_nan=False
        )
        with self._lock:
            self._stream.write(line + "\n")


build = JsonlEvidence
