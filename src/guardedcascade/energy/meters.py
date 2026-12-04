"""GPU energy measurement and per-request attribution.

**Readers** give a cumulative energy value in joules for a set of GPUs:

* :class:`NVMLCounterReader` uses ``nvmlDeviceGetTotalEnergyConsumption`` (mJ since driver
  load; Volta and newer). This is preferred: it is exact at the driver's resolution.
* :class:`NVMLPowerSampler` is the fallback when the counter is unsupported. A background
  thread samples ``nvmlDeviceGetPowerUsage`` and integrates with the trapezoid rule.

**Attribution** (:class:`EnergyLedger`). A request's energy is the device energy consumed
during the request's lifetime ``[t0, t1]``. When requests overlap (batching), the energy
in each sampling interval is split among the requests active in it, in proportion to their
**token share**. Each request's token rate is ``tokens / duration``, assumed uniform over
its lifetime. Requests still running at attribution time are assumed to have the same rate
as the request being attributed. This is an *estimate*, used for online metrics and API
metadata.

For the paper's per-query numbers, experiments run requests one at a time (no overlap), so
the attributed energy equals the measured counter delta exactly. Under load, aggregate
J/request (total energy / requests) is reported alongside the per-request estimate.

Idle power is included: the energy is what the GPU consumed while serving, which matches
what an operator pays for. Experiments also record idle power so readers can subtract it.
"""

from __future__ import annotations

import bisect
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol


class EnergyReader(Protocol):
    source: str

    def read_joules(self) -> float:
        """Cumulative energy in joules (monotone non-decreasing)."""
        ...


class NVMLCounterReader:
    source = "nvml_counter"

    def __init__(self, device_indices: Sequence[int] = (0,)) -> None:
        import pynvml  # type: ignore[import-not-found]  # noqa: PLC0415 - optional dependency

        self._nvml: Any = pynvml
        pynvml.nvmlInit()
        self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in device_indices]
        self.read_joules()  # raises NVMLError if unsupported

    def read_joules(self) -> float:
        return (
            float(sum(self._nvml.nvmlDeviceGetTotalEnergyConsumption(h) for h in self._handles))
            / 1e3
        )


class NVMLPowerSampler:
    """Integrates sampled power (W) over time. Call :meth:`start` before reading."""

    source = "nvml_power_sampling"

    def __init__(self, device_indices: Sequence[int] = (0,), interval_s: float = 0.05) -> None:
        import pynvml  # noqa: PLC0415

        self._nvml: Any = pynvml
        pynvml.nvmlInit()
        self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in device_indices]
        self._interval = interval_s
        self._lock = threading.Lock()
        self._joules = 0.0
        self._last: tuple[float, float] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="gc-power")

    def _watts(self) -> float:
        return float(sum(self._nvml.nvmlDeviceGetPowerUsage(h) for h in self._handles)) / 1e3

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._tick()
            self._stop.wait(self._interval)

    def _tick(self) -> None:
        t, w = time.perf_counter(), self._watts()
        with self._lock:
            if self._last is not None:
                t0, w0 = self._last
                self._joules += 0.5 * (w + w0) * (t - t0)
            self._last = (t, w)

    def start(self) -> NVMLPowerSampler:
        self._tick()
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def read_joules(self) -> float:
        self._tick()
        with self._lock:
            return self._joules


def best_reader(device_indices: Sequence[int] = (0,)) -> EnergyReader | None:
    """NVML counter if supported, else power sampling, else None (no GPU / no pynvml)."""
    try:
        return NVMLCounterReader(device_indices)
    except Exception:
        pass
    try:
        return NVMLPowerSampler(device_indices).start()
    except Exception:
        return None


@dataclass
class _Req:
    t0: float
    t1: float | None = None
    tokens: int = 0

    def rate(self, default: float) -> float:
        if self.t1 is None:
            return default
        return self.tokens / max(self.t1 - self.t0, 1e-9)


class EnergyLedger:
    """Token-share attribution of a cumulative energy signal to overlapping requests.

    Thread-safe. ``clock`` and ``reader`` are injectable for tests.
    """

    def __init__(
        self,
        reader: EnergyReader,
        *,
        clock: Callable[[], float] = time.perf_counter,
        history_s: float = 600.0,
        max_finished: int = 10_000,
    ) -> None:
        self.reader = reader
        self.source = reader.source
        self._clock = clock
        self._history_s = history_s
        self._samples: deque[tuple[float, float]] = deque()
        self._reqs: dict[str, _Req] = {}
        self._finished: deque[str] = deque()
        self._max_finished = max_finished
        self._lock = threading.Lock()

    def sample(self) -> None:
        t, j = self._clock(), self.reader.read_joules()
        with self._lock:
            self._samples.append((t, j))
            while self._samples and self._samples[0][0] < t - self._history_s:
                self._samples.popleft()

    def begin(self, req_id: str) -> None:
        self.sample()
        with self._lock:
            self._reqs[req_id] = _Req(t0=self._clock())

    def end(self, req_id: str, tokens: int) -> float:
        """Mark the request finished and return its attributed joules."""
        self.sample()
        with self._lock:
            r = self._reqs[req_id]
            r.t1 = self._clock()
            r.tokens = max(tokens, 1)
            joules = self._attribute(req_id, r)
            self._finished.append(req_id)
            while len(self._finished) > self._max_finished:
                self._reqs.pop(self._finished.popleft(), None)
            return joules

    def _attribute(self, rid: str, r: _Req) -> float:
        assert r.t1 is not None
        times = [s[0] for s in self._samples]
        lo = max(bisect.bisect_right(times, r.t0) - 1, 0)
        hi = bisect.bisect_left(times, r.t1)
        my_rate = r.rate(0.0)
        total = 0.0
        for i in range(lo, min(hi, len(self._samples) - 1)):
            (ta, ja), (tb, jb) = self._samples[i], self._samples[i + 1]
            overlap = max(0.0, min(tb, r.t1) - max(ta, r.t0))
            if overlap <= 0 or tb <= ta:
                continue
            e = (jb - ja) * overlap / (tb - ta)  # energy in the part of the interval we span
            mid = 0.5 * (max(ta, r.t0) + min(tb, r.t1))
            weights = 0.0
            for oid, o in self._reqs.items():
                if o.t0 <= mid and (o.t1 is None or o.t1 >= mid):
                    weights += my_rate if oid == rid else o.rate(my_rate)
            total += e * (my_rate / weights if weights > 0 else 1.0)
        return total
