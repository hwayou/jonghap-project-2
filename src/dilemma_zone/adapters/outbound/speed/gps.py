"""Read ground speed from a serial GPS receiver's checksummed NMEA RMC fixes."""
import os
import termios
import tty
from datetime import UTC, datetime
from functools import reduce
from math import isfinite
from operator import xor
from pathlib import Path
from time import time_ns

from dilemma_zone.adapter_plugins import AdapterContext
from dilemma_zone.application.ports.common.dto import Issue, Observation, ObservationMeta, TimePoint


class GpsSpeed:
    def __init__(self, context: AdapterContext) -> None:
        device = context.options.get("device")
        if not isinstance(device, str) or not device:
            raise ValueError("GPS requires [adapter_options.speed].device")
        baud = context.options.get("baud_rate", 9600)
        rate = getattr(termios, f"B{baud}", None)
        if type(baud) is not int or baud <= 0 or rate is None:
            raise ValueError("unsupported GPS baud_rate")
        path = context.config_dir / Path(device).expanduser()
        self.fd = os.open(path, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
        context.resources.callback(os.close, self.fd)
        original = termios.tcgetattr(self.fd)
        context.resources.callback(termios.tcsetattr, self.fd, termios.TCSANOW, original)
        tty.setraw(self.fd, termios.TCSANOW)
        attrs = termios.tcgetattr(self.fd)
        attrs[4:6] = [rate, rate]
        termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
        self.clock = context.clock
        self.session_id = context.session_id
        self.device = str(path)
        self.buffer = b""
        self.sequence = 0

    def read_speed(self) -> Observation[float] | None:
        try:
            data = os.read(self.fd, 65536)
        except BlockingIOError:
            return None
        if not data:
            raise OSError("GPS receiver disconnected")
        *lines, remainder = (self.buffer + data).split(b"\n")
        self.buffer = remainder if len(remainder) <= 1024 else b""
        for line in reversed(lines):
            line = line.rstrip(b"\r")
            if line.startswith(b"$") and line[3:7] == b"RMC,":
                return self._observation(line)
        return None

    def _observation(self, line: bytes) -> Observation[float]:
        received = self.clock.now()
        source = aligned = received
        value = None
        issues = ()
        self.sequence += 1
        try:
            body, checksum = line[1:].split(b"*")
            if len(checksum) != 2 or reduce(xor, body, 0) != int(checksum, 16):
                raise ValueError("invalid RMC checksum")
            fields = body.decode("ascii").split(",")
            if fields[2] != "A" or (len(fields) > 12 and fields[12] == "N"):
                raise ValueError("GPS fix unavailable")
            clock_text = fields[1]
            fmt = "%d%m%y%H%M%S.%f" if "." in clock_text else "%d%m%y%H%M%S"
            fix = datetime.strptime(fields[9] + clock_text, fmt).replace(tzinfo=UTC)
            ns = int(fix.timestamp()) * 1_000_000_000 + fix.microsecond * 1000
            source = TimePoint(clock_id="gps-utc", ns=ns)
            age = time_ns() - ns
            if age < 0 or age > received.ns:
                raise ValueError("GPS timestamp is outside the board clock range")
            aligned = TimePoint(clock_id=received.clock_id, ns=received.ns-age)
            knots = float(fields[7])
            if not isfinite(knots) or knots < 0:
                raise ValueError("invalid GPS speed")
            value = knots * (1852 / 3600)
        except (ValueError, IndexError, OverflowError) as exc:
            issues = (Issue(code="gps_speed_unavailable", detail=str(exc)),)
        return Observation(value=value, issues=issues, meta=ObservationMeta(
            session_id=self.session_id, record_id=f"gps-{self.sequence}", provider_id="gps-speed",
            source_at=source, aligned_at=aligned, received_at=received,
            configuration_id=self.device, origin="live",
        ))


build = GpsSpeed
