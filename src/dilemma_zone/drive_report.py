"""Read only a checkpoint's durable prefix, including after an unclean exit."""
import csv
import io
import json
from pathlib import Path
from typing import Any


def read_run(folder: Path) -> tuple[dict, list[dict], list[dict], list[dict]]:
    meta = json.loads((folder / "run.json").read_text())

    def lines(name: str) -> io.StringIO:
        with (folder / name).open("rb") as stream:
            data = stream.read(meta["durable_bytes"][name])
        if len(data) != meta["durable_bytes"][name]:
            raise ValueError(f"truncated checkpoint: {name}")
        return io.StringIO(data.decode("utf-8"))

    summary = list(csv.DictReader(lines("summary.csv")))
    events = [json.loads(line) for line in lines("events.jsonl")]
    refs = list(csv.DictReader(lines("reference.csv")))
    return meta, summary, events, refs


def assess(folder: Path) -> dict[str, Any]:
    meta, summary, events, refs = read_run(folder)
    speeds = [float(row["speed_mps"]) for row in summary if row["speed_mps"]]
    observed = {r["kind"] for r in refs if r["source"] != "test"}
    motion = any(e["event"] == "imu_moving" for e in events) or any(v > 0 for v in speeds)
    counts = meta["totals"]
    report = {
        "run": folder.name, "mode": meta["mode"], "origin": meta["origin"],
        "status": meta["status"], "seconds": meta["elapsed_s"],
        "frames": counts.get("frames", 0), "traffic": counts.get("traffic", 0),
        "stopline": counts.get("stopline", 0), "imu_samples": counts.get("imu_samples", 0),
        "raw_imu_rows_saved": counts.get("imu_saved", 0), "logger_drops": meta["log_items_dropped"],
        "sensor_frame_gaps": counts.get("sensor_frames_missed", 0),
        "peak_summary_speed_kmh": round(max(speeds)*3.6, 2) if speeds else None,
        "observer_marks": sorted(observed), "recorded_motion": motion,
        "external_speed_samples": sum(r["kind"] == "speed" for r in refs),
        "bytes": sum(meta["durable_bytes"].values()),
    }
    reasons = []
    if meta["mode"] != "road_test" or meta["origin"] != "live":
        reasons.append("실차 주행으로 지정한 실센서 기록이 아님")
    if meta["status"] not in ("completed", "stopped"):
        reasons.append("정상 종료 미확인: 마지막 디스크 체크포인트까지만 집계")
    if not motion:
        reasons.append("속력 관측에 이동 기록 없음")
    for kind, label in (("departure", "출발"), ("stop", "정차")):
        if kind not in observed:
            reasons.append(f"독립 관찰자의 {label} 표시 없음")
    if meta["log_items_dropped"]:
        reasons.append("기록 큐 누락 있음")
    report["field_evidence_review"] = reasons or ["실센서 이동 추정과 관찰자 출발·정차 표식을 함께 기록함"]
    return report
