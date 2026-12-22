"""Timestamped packet simulator and bounded offline-window classifier."""

from collections import deque
from dataclasses import dataclass
from typing import Protocol, Iterator
import numpy as np
from scipy.signal import butter, sosfilt
from src.pipeline import analyze_portable
from src.portable import check_sample_rate
from src.quality import assess


@dataclass(frozen=True)
class Packet:
    start: int
    arrival: float
    samples: np.ndarray


class Source(Protocol):
    def __iter__(self) -> Iterator[Packet]: ...


def replay(x, fs, size=90, speed=1.0, loss=0.0, jitter=0.0, noise=0.0, seed=42):
    fs = check_sample_rate(fs)
    if size <= 0 or not speed > 0 or not 0 <= loss <= 1 or jitter < 0 or noise < 0:
        raise ValueError("Invalid packet settings")
    rng = np.random.default_rng(seed)
    last = 0.0
    for i in range(0, len(x), size):
        if rng.random() < loss:
            continue
        v = x[i : i + size]
        last = max(last, (i + len(v)) / fs / speed + rng.uniform(-jitter, jitter))
        yield Packet(i, last, np.asarray(v) + rng.normal(0, noise, len(v)))


class Buffered:
    def __init__(self, fs, bundle, window=12, stride=2):
        self.fs = check_sample_rate(fs)
        if not 0 < stride < window or fs <= 30:
            raise ValueError("Invalid window or detector rate")
        self.bundle = bundle
        self.raw = deque(maxlen=round(fs * window))
        self.rr = deque(maxlen=30)
        self.stride = round(fs * stride)
        self.sos = butter(2, [5, 15], fs=fs, btype="bandpass", output="sos")
        self.end = 0
        self.gaps = 0
        self.arrival = 0.0
        self.reset()

    def reset(self):
        self.raw.clear()
        self.rr.clear()
        self.state = np.zeros((len(self.sos), 2))
        self.level = 0.0
        self.previous = None
        self.template = None
        self.next_run = self.end + self.raw.maxlen
        self.committed = self.end
        self.quality = None

    def push(self, packet):
        if (
            packet.start < self.end
            or not np.isfinite(packet.arrival)
            or packet.arrival < self.arrival
            or not len(packet.samples)
        ):
            raise ValueError("Overlapping, empty or out-of-order packet")
        if not np.isfinite(packet.samples).all():
            raise ValueError("Drop corrupt packet and resume with its successor")
        self.arrival = packet.arrival
        if packet.start != self.end:
            self.gaps += 1
            self.end = packet.start
            self.reset()
        filtered, self.state = sosfilt(self.sos, packet.samples, zi=self.state)
        candidates = []
        events = []
        for value, sample in zip(filtered, packet.samples):
            self.raw.append(sample)
            self.level = max(abs(value), self.level * (1 - 1 / (2 * self.fs)))
            if (
                len(self.raw) > self.fs
                and abs(value) > 0.65 * self.level
                and (self.previous is None or self.end - self.previous > 0.25 * self.fs)
            ):
                if self.previous is not None:
                    self.rr.append((self.end - self.previous) / self.fs)
                self.previous = self.end
                candidates.append(self.end / self.fs)
            self.end += 1
            if self.end >= self.next_run:
                events.extend(self.window())
                self.next_run += self.stride
        return candidates, events

    def window(self):
        x = np.array(self.raw)
        base = self.end - len(x)
        self.quality = assess(x, self.fs)
        cutoff = self.end - round(2 * self.fs)
        events = []
        if self.quality["category"] != "unusable":
            out = analyze_portable(x, self.fs, self.bundle)
            for i, peak in enumerate(out["peaks"]):
                pos = base + round(peak * self.fs / 360)
                if self.committed <= pos < cutoff:
                    wave = out["signal"][peak - 90 : peak + 110]
                    self.template = (
                        wave.copy() if self.template is None else 0.95 * self.template + 0.05 * wave
                    )
                    events.append((pos / self.fs, int(out["pred"][i]), self.end / self.fs))
        self.committed = cutoff
        return events
