"""Start and inspect a board drive; timestamp passenger references on the board."""
import argparse
import json
import os
import math
import shutil
import socket
import subprocess
import sys
import termios
import tty
import time
from pathlib import Path
from uuid import uuid4

from .adapters.outbound.evidence.drive_log import socket_name
from .settings import DEFAULT_CONFIG_PATH, read_settings

UNIT = "dilemma-road.service"


def status(root: Path, mode: str = "road_test") -> tuple[Path, dict, bool]:
    logs = sorted(root.glob(f"*-{mode}-*/run.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
    if not logs:
        raise ValueError(f"no {mode} recording in {root}")
    path = logs[0]
    data = json.loads(path.read_text())
    active = False
    if data["status"] == "recording":
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            try:
                s.connect(socket_name(data["run_id"]))
                active = True
            except OSError:
                pass
    return path.parent, data, active


def send_mark(run_id: str, kind: str, source: str, kmh: float | None = None) -> None:
    timestamp = time.monotonic_ns()
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
        s.settimeout(4)
        s.bind("\0dilemma-marker-"+uuid4().hex)
        s.connect(socket_name(run_id))
        s.send(json.dumps({"t_ns": timestamp, "kind": kind, "source": source, "kmh": kmh}).encode())
        reply = s.recv(512).decode()
        if reply != "saved":
            raise ValueError(reply)


def passenger(run_id: str) -> None:
    if not sys.stdin.isatty():
        raise ValueError("passenger markers require an interactive terminal")
    keys = {"d": "departure", "s": "stop", "y": "yellow"}
    print("동승자 관찰: d 실제 출발 / s 완전 정차 / y 황색 전환 / q 표시 도구 종료", flush=True)
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while True:
            key = sys.stdin.read(1).lower()
            if key in ("", "q"):
                return
            if key in keys:
                send_mark(run_id, keys[key], "passenger")
                print("saved", keys[key], flush=True)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("launch")
    for action in ("start", "stop", "status"):
        sub.add_parser(action).add_argument("--check", action="store_true", help="stationary live check")
    sub.add_parser("passenger")
    mark = sub.add_parser("mark")
    mark.add_argument("kind", choices=("departure", "stop", "yellow", "speed", "check"))
    mark.add_argument("--check", action="store_true", help="send a test marker to a live check")
    mark.add_argument("kmh", type=float, nargs="?")
    mark.add_argument("--source", choices=("passenger", "speedometer", "obd", "gnss"))
    report = sub.add_parser("report")
    report.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "report":
        from .drive_report import assess
        try:
            print(json.dumps(assess(args.folder), indent=2, ensure_ascii=False))
        except (OSError, ValueError, KeyError) as exc:
            parser.exit(1, f"road-test: {exc}\n")
        return
    project = Path.cwd()
    cfg = project / DEFAULT_CONFIG_PATH
    try:
        settings = read_settings(cfg)
        check = getattr(args, "check", False)
        mode = "road_test" if settings.logging.road_test and not check else "live_check"
        root = settings.config_dir / (
            settings.logging.path or str(settings.adapter_options.get("evidence", {}).get("path", "output/drives"))
        )
        if args.command == "launch" and not settings.run.background:
            os.execv(sys.executable, [sys.executable, "-B", "-u", "-m", "dilemma_zone.headless",
                                      "--config", str(cfg)])
        starting = args.command in {"launch", "start"}
        if starting:
            quota = settings.cpu_quota_percent or 75
            extra = ["--live-check", "--full-imu"] if check else []
            subprocess.run(["systemd-run", "--quiet", "--collect", "--unit="+UNIT,
                            "--service-type=notify", "-p", "TimeoutStartSec=40s",
                            "--working-directory="+str(project), "-p", "AllowedCPUs=0",
                            "-p", f"CPUQuota={quota}%", "-p", "CPUQuotaPeriodSec=20ms",
                            "-p", "KillSignal=SIGINT", "-p", "TimeoutStopSec=40s",
                            "-p", "StandardOutput=null", "--setenv=DILEMMA_FIELD_SERVICE=1",
                            "--setenv=_DILEMMA_CPU_SCOPE=1", str(project/"run"),
                            "--config", str(cfg), *extra], check=True)
        service = subprocess.run(["systemctl", "show", UNIT, "-p", "ActiveState", "-p", "StatusText"],
                                 capture_output=True, text=True)
        properties = dict(line.split("=", 1) for line in service.stdout.splitlines() if "=" in line)
        running = properties.get("ActiveState") == "active"
        service_status = properties.get("StatusText", "")
        if running and service_status.startswith("recording: "):
            path = Path(service_status.removeprefix("recording: "))
            # READY for a recorded run also requires an on-disk checkpoint.
            for _ in range(40 if starting else 1):
                info = json.loads((path / "run.json").read_text())
                if not starting or (info["origin"] and info["totals"].get("traffic")
                                    and info["totals"].get("stopline") and not info["log_items_dropped"]
                                    and (info["origin"] != "live" or info["speed_state"] in {"stopped", "moving"})):
                    break
                time.sleep(.1)
            else:
                raise ValueError("recording checkpoint unconfirmed; check ./run status")
            if check and info["mode"] != "live_check":
                raise ValueError("active service is not a stationary check")
            alive = True
        elif running and service_status == "drive log off":
            if args.command == "stop":
                subprocess.run(["systemctl", "stop", UNIT], check=True)
                print("STOPPED (drive log off)")
            elif starting or args.command == "status":
                print("READY (drive log off)")
            else:
                raise ValueError("markers require drive logging")
            return
        elif args.command == "stop" and running:
            subprocess.run(["systemctl", "stop", UNIT], check=True)
            print("STOPPED")
            return
        elif starting:
            raise ValueError("service readiness unconfirmed; check journalctl -u "+UNIT)
        elif not settings.logging.enabled:
            if args.command == "status":
                print("STOPPED (drive log off in configs/board.toml)")
                return
            raise ValueError("no active recording service")
        else:
            try:
                path, info, alive = status(root, mode)
            except ValueError:
                if args.command != "status":
                    raise
                print(f"STOPPED (no {mode} recording)")
                return
        if starting:
            free_gib = shutil.disk_usage(path).free / 1024**3
            print(f"READY {path} (mode={info['mode']}, full_imu={info['full_imu']}, free={free_gib:.1f} GiB)")
            return
        if args.command == "stop":
            if not running:
                raise ValueError("no active board service")
            subprocess.run(["systemctl", "stop", UNIT], check=True)
            info = json.loads((path / "run.json").read_text())
            alive = False
        if args.command in {"stop", "status"}:
            state = "unclean" if info["status"] == "recording" and not alive else info["status"]
            print(path)
            print(json.dumps({"status": state, "active": alive, "origin": info["origin"],
                              "mode": info["mode"], "full_imu": info["full_imu"], "elapsed_s": info["elapsed_s"],
                              "speed_state": info.get("speed_state"), "checkpoint_utc": info.get("checkpoint_utc"),
                              "log_items_dropped": info["log_items_dropped"], "totals": info["totals"]}))
            return
        if args.command == "passenger":
            if not alive or info["mode"] != "road_test":
                raise ValueError("no active road test")
            passenger(info["run_id"])
            return
        if args.check != (args.kind == "check"):
            raise ValueError("use mark --check check only for a stationary verification")
        if not alive or info["mode"] != ("live_check" if check else "road_test"):
            raise ValueError("no active recording in the requested mode")
        if (args.kind == "speed") != (args.kmh is not None):
            raise ValueError("only mark speed takes a speed in km/h")
        if args.kmh is not None and (not math.isfinite(args.kmh) or args.kmh < 0):
            raise ValueError("speed must be finite and nonnegative")
        send_mark(info["run_id"], args.kind, "test" if args.check else args.source or
                  ("speedometer" if args.kind == "speed" else "passenger"), args.kmh)
        print(f"saved {args.kind} in {path}")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"road-test: {exc}\n")


if __name__ == "__main__":
    main()
