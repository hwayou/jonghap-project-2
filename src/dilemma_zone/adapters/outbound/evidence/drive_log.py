"""Compact field logs. The I/O worker owns every stream and the event window."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import socket
import sys
from collections import Counter, deque
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Thread
from time import monotonic_ns
from typing import Any
from uuid import uuid4

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.camera.dto import CameraFrame
from dilemma_zone.application.ports.evidence.dto import EvidenceRecord
from dilemma_zone.application.ports.model_inference.dto import StopLineResult, TrafficResult
from dilemma_zone.settings import Settings

SECOND = 1_000_000_000
WINDOW = 5 * SECOND
IMU_FIELDS = ("t_ns", "sample_id", "source_ns", "aligned_ns", "received_ns", "ax", "ay", "az",
              "accepted", "bias_mps2", "filtered_forward_mps2", "integrated_before_zero_mps",
              "speed_mps", "state")
SUMMARY_FIELDS = ("elapsed_s", "interval_s", "source_ns", "frames", "sensor_frames_missed", "traffic",
                  "stopline", "inference_issues", "imu_samples", "max_imu_gap_ms",
                  "forward_mean_mps2", "forward_std_mps2", "speed_mps", "speed_state",
                  "signal", "stopline_y_min", "judgement", "reference_kmh", "imu_id_gaps", "log_items_dropped")


def utc() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    sync_directory(path.parent)


def code_digest() -> str:
    package = Path(__file__).resolve().parents[3]
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        if path.suffix in {".py", ".so"}:
            digest.update(str(path.relative_to(package)).encode() + b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


def socket_name(run_id: str) -> str:
    return "\0dilemma-drive-" + run_id


def has_first_drive(root: Path) -> bool:
    for path in root.glob("*-road_test-*/run.json"):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue  # An unreadable older manifest cannot establish a successful full drive.
        if (data.get("status") in {"completed", "stopped"} and data.get("origin") == "live"
                and data.get("full_imu") and data.get("totals", {}).get("imu_saved", 0)
                and (data["totals"].get("observer_departure", 0) or data["totals"].get("imu_moving", 0))):
            return True
    return False


class DriveLog:
    def __init__(self, root: Path):
        self.root = root
        self.queue: Queue[Any] = Queue(4096)
        self.dropped = 0
        self.error: Exception | None = None
        self.totals: Counter[str] = Counter()
        self.period: Counter[str] = Counter()
        self.accel_sum = self.accel_sq = self.max_gap_ms = 0.0
        self.last_sample_ns: int | None = None
        self.last_imu_number: int | None = None
        self.reference_kmh: float | None = None
        self.last_frame_number: int | None = None
        self.speed: float | None = None
        self.speed_state = "unavailable"
        self.signal: str | None = None
        self.line_y: int | None = None
        self.judgement: str | None = None
        self.last_decision: tuple[Any, ...] | None = None
        self.yellow_id: str | None = None
        self.pending: deque[tuple[int, str, Any]] = deque()
        self.window_end = -1
        self.window_start = 0
        self.last_imu_state: str | None = None
        self.last_imu_bias: float | None = None
        self.last_issues: Any = None
        self.gap_ms = 250.0

    def start(self, settings: Settings, config: Path, mode: str, full: bool,
              stack: ExitStack) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        sync_directory(self.root.parent)
        run_id = uuid4().hex
        self.path = self.root / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{mode}-{run_id[:8]}"
        self.full = mode != "replay" and (full or (mode == "road_test" and not has_first_drive(self.root)))
        self.path.mkdir()
        sync_directory(self.root)
        self.start_ns = self.last_flush = monotonic_ns()
        self.manifest: dict[str, Any] = {
            "schema_version": 1, "run_id": run_id, "mode": mode, "status": "recording",
            "road_test_declared": mode == "road_test", "origin": None, "camera": settings.adapters.camera,
            "started_utc": utc(), "start_monotonic_ns": self.start_ns, "hostname": socket.gethostname(),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "code_sha256": code_digest(), "config_file": config.name, "full_imu": self.full,
            "initial_speed_assumption": "stationary start" if mode != "replay" else None,
            "model_sha256": {}, "model_versions": {},
        }
        for key, file in settings.model_paths.items():
            with (settings.config_dir / file).open("rb") as stream:
                self.manifest["model_sha256"][key] = hashlib.file_digest(stream, "sha256").hexdigest()
        with (self.path / "config.toml").open("wb") as f:
            f.write(config.read_bytes()); f.flush(); os.fsync(f.fileno())
        self.streams = {name: stack.enter_context((self.path / name).open("x", encoding="utf-8", newline=""))
                        for name in ("summary.csv", "imu.csv", "events.jsonl", "detail.jsonl", "reference.csv")}
        self.imu_writer = csv.writer(self.streams["imu.csv"])
        self.imu_writer.writerow(IMU_FIELDS)
        self.summary = csv.writer(self.streams["summary.csv"])
        self.summary.writerow(SUMMARY_FIELDS)
        self.reference = csv.writer(self.streams["reference.csv"])
        self.reference.writerow(("elapsed_s", "board_monotonic_ns", "kind", "value_kmh", "source"))
        self.sock = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM))
        self.sock.bind(socket_name(run_id))
        self.sock.setblocking(False)
        self._persist()
        self.worker = Thread(target=self._work, name="drive-log", daemon=True)
        self.worker.start()
        stack.push(self.finish)
        print(f"drive_log {self.path}", file=sys.stderr, flush=True)

    def finish(self, exc_type: Any, exc: Any, tb: Any) -> None:
        while self.worker.is_alive():
            try:
                self.queue.put(None, timeout=.2)
                break
            except Full:
                continue
        self.worker.join()
        self.manifest["ended_utc"] = utc()
        self.manifest["status"] = ("failed" if self.error or (exc and not isinstance(exc, KeyboardInterrupt))
                                   else "stopped" if exc else "completed")
        if self.error:
            self.manifest["error"] = str(self.error)
        self._persist()
        if self.error:
            raise OSError(f"drive recording failed: {self.error}") from self.error

    def _persist(self) -> None:
        for stream in self.streams.values():
            stream.flush()
            os.fsync(stream.fileno())
        self.manifest.update(totals=dict(self.totals), log_items_dropped=self.dropped, speed_state=self.speed_state,
                             elapsed_s=round((monotonic_ns()-self.start_ns)/SECOND, 3), checkpoint_utc=utc(),
                             durable_bytes={name: stream.tell() for name, stream in self.streams.items()})
        atomic_json(self.path / "run.json", self.manifest)

    def _send(self, kind: str, payload: Any) -> None:
        if self.error:
            raise OSError(str(self.error))
        try:
            self.queue.put_nowait((monotonic_ns(), kind, payload))
        except Full:
            self.dropped += 1

    def capture(self, frame: CameraFrame) -> None:
        self._send("frame", (frame.meta, frame.rgb.width, frame.rgb.height))

    def imu_batch(self, rows: list[tuple[Any, ...]]) -> None:
        if rows:
            self._send("imu", rows)

    def record(self, record: EvidenceRecord) -> None:
        if record.operation == "infer":
            obs = record.snapshot.perception.observations
            signal = obs.signal.value if obs.signal else None
            distance, arrival, timing = obs.motion.distance, obs.motion.arrival_time, obs.timing
            row: dict[str, Any] = {"signal": signal.color.value if signal else None,
                                   "yellow_id": signal.yellow_event_id if signal else None,
                                   "signal_confidence": obs.signal.meta.confidence if obs.signal else None,
                                   "yellow_started_ns": signal.yellow_started_at.ns if signal and signal.yellow_started_at else None,
                                   "distance_m": distance.value if distance else None,
                                   "distance_provider": distance.meta.provider_id if distance else None,
                                   "arrival_time_s": arrival.value if arrival else None,
                                   "yellow_duration_s": timing.value.yellow_duration_s if timing and timing.value else None,
                                   "yellow_duration_provider": timing.meta.provider_id if timing else None,
                                   "issues": [i.code for i in record.issues], "models": {}}
            for result in record.snapshot.perception.results:
                entry: dict[str, Any] = {"frame_id": result.frame_id, "input_ns": result.input_at.ns,
                                         "version": result.model_version}
                if isinstance(result, TrafficResult):
                    entry["detections"] = [[d.label, round(d.score, 4), d.box_xyxy] for d in result.detections]
                    entry["target"] = result.target_index
                elif isinstance(result, StopLineResult):
                    first = result.mask.find(b"\x01")
                    entry["stopline_y_px"] = ([first // result.width, result.mask.rfind(b"\x01") // result.width]
                                               if first >= 0 else None)
                row["models"][result.model_id] = entry
            self._send("perception", row)
        elif record.operation == "decide" and record.decision is not None and not record.issues:
            dec = record.decision
            req = dec.request
            result = dec.result
            self._send("decision", {"judgement": dec.judgement.value, "yellow_id": dec.yellow_event_id,
                       "reasons": sorted({i.code for i in dec.issues}), "notification": dec.notification.value,
                       "issue_details": [{"code": i.code, "detail": i.detail} for i in dec.issues],
                       "can_stop": result.can_stop if result else None,
                       "can_pass": result.can_pass if result else None,
                       "speed_mps": req.speed_mps if req else None,
                       "distance_m": req.distance_m if req else None,
                       "arrival_time_s": req.arrival_time_s if req else None,
                       "yellow_remaining_s": req.yellow_remaining_s if req else None})
        elif record.operation == "collect":
            speed = record.snapshot.speed
            self._send("speed", (speed.value if speed else None,
                                  tuple(i.code for i in speed.issues) if speed else ("no_speed",),
                                  tuple(i.code for i in record.issues)))

    def _line(self, file: str, row: dict[str, Any]) -> None:
        self.streams[file].write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

    def _save(self, t: int, kind: str, value: Any) -> None:
        if kind == "imu":
            self.imu_writer.writerow(value)
            self.totals["imu_saved"] += 1
        else:
            self._line("detail.jsonl", {"t_ns": t, "kind": kind, **value})
            self.totals["detail_rows"] += 1

    def _detail(self, t: int, kind: str, value: Any) -> None:
        if (kind == "imu" and self.full) or self.window_start <= t <= self.window_end:
            self._save(t, kind, value)
        else:
            self.pending.append((t, kind, value))
            while self.pending and self.pending[0][0] < t - WINDOW:
                self.pending.popleft()

    def _event(self, t: int, event: str, **fields: Any) -> None:
        self._line("events.jsonl", {"t_ns": t, "elapsed_s": round((t-self.start_ns)/SECOND, 4),
                                    "event": event, **fields})
        self.totals[event] += 1
        if t - WINDOW > self.window_end:
            self.window_start = t - WINDOW
        self.window_end = max(self.window_end, t + WINDOW)
        while self.pending:
            at, kind, value = self.pending.popleft()
            if at >= t - WINDOW:
                self._save(at, kind, value)

    def _process(self, t: int, kind: str, data: Any) -> None:
        if kind == "frame":
            meta, width, height = data
            if not self.totals["frames"]:
                if self.manifest["mode"] == "road_test" and meta.origin != "live":
                    raise ValueError("road test received a non-live frame")
                self.manifest.update(origin=meta.origin, camera_provider=meta.provider_id, width=width,
                                     height=height, source_clock=meta.source_at.clock_id,
                                     aligned_clock=(meta.aligned_at or meta.source_at).clock_id)
            self.manifest["last_frame_id"] = meta.record_id
            self.manifest["last_frame_source_ns"] = meta.source_at.ns
            number = meta.record_id.removeprefix("frame-")
            if number.isdecimal():
                n = int(number)
                if self.last_frame_number is not None:
                    self.period["sensor_frames_missed"] += max(0, n-self.last_frame_number-1)
                self.last_frame_number = n
            self.period["frames"] += 1
            self.totals["frames"] += 1
            self._detail(t, "frame", {"id": meta.record_id, "source_ns": meta.source_at.ns,
                                       "aligned_ns": (meta.aligned_at or meta.source_at).ns})
        elif kind == "imu":
            for row in data:
                at, sample_id, ns, aligned, received, ax, ay, az, accepted, bias, accel, pre, speed, state = row
                self._detail(at, "imu", row)
                self.period["imu_samples"] += 1
                self.totals["imu_samples"] += 1
                number = sample_id.removeprefix("accel-")
                if number.isdecimal():
                    n = int(number)
                    if self.last_imu_number is not None:
                        self.period["imu_id_gaps"] += max(0, n-self.last_imu_number-1)
                    self.last_imu_number = n
                if self.last_sample_ns is not None:
                    gap = (ns-self.last_sample_ns)/1e6
                    self.max_gap_ms = max(self.max_gap_ms, gap)
                    if gap > self.gap_ms:
                        self._event(at, "imu_gap", gap_ms=round(gap, 2), sample_id=sample_id)
                self.last_sample_ns = ns
                if accepted and accel is not None:
                    self.accel_sum += accel
                    self.accel_sq += accel*accel
                    self.period["accel_n"] += 1
                if bias is not None and "bias_mps2" not in self.manifest:
                    self.manifest["bias_mps2"] = bias
                    self._event(at, "calibrated", bias_mps2=bias)
                if state != self.last_imu_state:
                    details = {"sample_id": sample_id, "pre_zero_mps": pre, "speed_mps": speed}
                    if state == "stopped" and self.last_imu_state in {"moving", "stop_unconfirmed"}:
                        details.update(reason="stable_acceleration", previous_bias_mps2=self.last_imu_bias,
                                       bias_mps2=bias)
                    self._event(at, "imu_"+state, **details)
                    self.last_imu_state = state
                self.last_imu_bias = bias
                self.speed_state, self.speed = state, speed
        elif kind == "perception":
            self._detail(t, kind, data)
            for model in data["models"]:
                self.manifest["model_versions"][model] = data["models"][model]["version"]
                self.totals[model] += 1
                self.period[model] += 1
            self.period["inference_issues"] += len(data["issues"])
            previous_signal, self.signal = self.signal, data["signal"]
            line = data["models"].get("stopline", {}).get("stopline_y_px")
            self.line_y = line[0] if line else None
            if self.signal == "yellow" and (previous_signal != "yellow" or data["yellow_id"] != self.yellow_id):
                self._event(t, "yellow", **data)
            self.yellow_id = data["yellow_id"] if self.signal == "yellow" else None
        elif kind == "decision":
            key = (data["yellow_id"], data["judgement"], tuple(data["reasons"]),
                   data["can_stop"], data["can_pass"])
            if key != self.last_decision:
                self._event(t, "decision", **data)
                self.last_decision = key
            self.judgement = data["judgement"]
        elif kind == "speed":
            speed, issues, collection_issues = data
            self.speed = speed
            key = (issues, collection_issues)
            if key != self.last_issues:
                if issues or collection_issues:
                    self._event(t, "input_quality", speed_issues=issues, collection_issues=collection_issues)
                self.last_issues = key
            if speed is not None and not issues:
                self.speed_state = "stopped" if speed == 0 else "moving"
            elif speed is None and issues != ("imu_calibrating",):
                self.speed_state = issues[0] if issues else "unavailable"

    def _mark(self) -> None:
        while True:
            try:
                raw, address = self.sock.recvfrom(1024)
            except BlockingIOError:
                return
            try:
                mark = json.loads(raw)
                kind, source, value = mark["kind"], mark["source"], mark.get("kmh")
                if kind not in {"departure", "stop", "yellow", "speed", "check"}:
                    raise ValueError("unknown marker")
                if source not in {"passenger", "speedometer", "obd", "gnss", "test"}:
                    raise ValueError("unknown reference source")
                if kind == "speed" and (type(value) not in (float, int) or not math.isfinite(value) or value < 0):
                    raise ValueError("invalid reference speed")
                t = int(mark["t_ns"])
                if not self.start_ns <= t <= monotonic_ns():
                    raise ValueError("invalid board timestamp")
                self.reference.writerow((round((t-self.start_ns)/SECOND, 4), t, kind, value, source))
                if kind == "speed":
                    self.reference_kmh = value
                self._event(t, "observer_"+kind, source=source, kmh=value, estimate_mps=self.speed)
                self._persist()
                reply = b"saved"
            except (KeyError, ValueError, TypeError) as exc:
                reply = str(exc).encode()
            if address:
                try:
                    self.sock.sendto(reply, address)
                except OSError:
                    pass

    def _checkpoint(self, t: int) -> None:
        p = self.period
        n = p["accel_n"]
        avg = self.accel_sum/n if n else None
        sd = math.sqrt(max(0, self.accel_sq/n - avg**2)) if avg is not None else None
        self.summary.writerow((round((t-self.start_ns)/SECOND, 3), round((t-self.last_flush)/SECOND, 3),
            self.manifest.get("last_frame_source_ns"),
            p["frames"], p["sensor_frames_missed"], p["traffic"], p["stopline"], p["inference_issues"],
            p["imu_samples"], round(self.max_gap_ms, 2) if p["imu_samples"] else None,
            round(avg, 5) if avg is not None else None, round(sd, 5) if sd is not None else None,
            self.speed, self.speed_state, self.signal, self.line_y, self.judgement,
            self.reference_kmh, p["imu_id_gaps"], self.dropped))
        self.totals["sensor_frames_missed"] += p["sensor_frames_missed"]
        self.totals["imu_id_gaps"] += p["imu_id_gaps"]
        self.totals["inference_issues"] += p["inference_issues"]
        self.period.clear()
        self.reference_kmh = None
        self.accel_sum = self.accel_sq = self.max_gap_ms = 0.0
        self.last_flush = t
        self._persist()

    def _work(self) -> None:
        try:
            while True:
                try:
                    item = self.queue.get(timeout=0.1)
                except Empty:
                    item = ()
                if item is None:
                    break
                if item:
                    self._process(*item)
                now = monotonic_ns()
                self._mark()
                if now-self.last_flush >= SECOND:
                    self._checkpoint(now)
            self._mark()
            self._checkpoint(monotonic_ns())
        except Exception as exc:
            self.error = exc
            print(f"drive_log failed: {exc}", file=sys.stderr, flush=True)


def build(context: AdapterContext) -> DriveLog:
    path = context.options.get("path", "output/drives")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("drive log requires a directory")
    return DriveLog(context.config_dir / path)
