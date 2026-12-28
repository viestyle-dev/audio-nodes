"""RoomReverb: a synthetic room impulse response, convolved with a mono send.

The impulse response has two parts:

- early reflections. Indoors, image sources of a box room (width x depth x
  height, reflection order 1..7, losing ``reflection_loss`` per wall) up to
  90 ms, heard by two ears 17 cm apart. Outdoors (``outdoor``), 26 scattered
  echoes within 12..232 ms.
- a late tail of white noise in four bands (40-350, 350-1500, 1500-5000 and
  5000-16000 Hz), each decaying by 60 dB over that band's RT60 and fading in
  from 12 ms over 50 ms.

The output is stereo and is not normalised: the late level is ``late`` times
fixed band amplitudes. The early level is ``early`` times 3 / path length
indoors and ``early`` times 0.5 * exp(-t / 0.11) outdoors.
"""

from __future__ import annotations

import math
from typing import ClassVar, TypeAlias

import numpy as np
from nonoha_core.data_type import PropertyDataType
from nonoha_core.node import BaseNode, NodeDoc, PropertyDescription
from nonoha_core.port import PortValue
from numpy.typing import NDArray
from scipy.signal import lfilter

from ._common import (
    SAMPLE_RATE_PROPERTY,
    add_input,
    add_output,
    apply_numeric,
    frames_type,
    silence,
)
from .convolution import PartitionedConvolver

F64Array: TypeAlias = NDArray[np.float64]

BANDS: tuple[tuple[float, float], ...] = ((40.0, 350.0), (350.0, 1500.0), (1500.0, 5000.0), (5000.0, 16000.0))
"""Late-tail bands (Hz). The RT60 properties follow this order."""
BAND_LEVELS = (0.020, 0.019, 0.013, 0.007)
"""Amplitude of each band's noise at ``late`` = 1 outdoors (indoors x 1.2)."""
SPEED_OF_SOUND = 343.0
EAR_OFFSET = 0.085
SOURCE_AT = (0.68, 0.3, 1.2)
"""Source position: fractions of width and depth, height in metres."""
LISTENER_AT = (0.35, 0.6, 1.3)
"""Listener position: fractions of width and depth, height in metres."""
SVF_Q = 0.6


def _svf(sr: float, f: float, highpass: bool) -> tuple[F64Array, F64Array]:
    """Biquad of a TPT state-variable lowpass or highpass at ``f`` with Q 0.6."""
    g = math.tan(math.pi * min(max(f, 8.0), sr * 0.47) / sr)
    k = 1.0 / SVF_Q
    d = 1.0 + g * k + g * g
    a = np.array([1.0, 2.0 * (g * g - 1.0) / d, (1.0 - g * k + g * g) / d])
    if highpass:
        return np.array([1.0, -2.0, 1.0]) / d, a
    return np.array([g * g, 2.0 * g * g, g * g]) / d, a


def _spread_tap(out: F64Array, n: int, frac: float, gain: float, width: int) -> None:
    """Add a tap of total ``gain`` spread over ``width`` samples, split between n and n+1."""
    if n < 0 or n + width + 1 > len(out):
        return
    out[n : n + width] += gain * (1.0 - frac) / width
    out[n + 1 : n + width + 1] += gain * frac / width


def _early_indoor(ir: F64Array, sr: float, rng: np.random.Generator, size: tuple[float, float, float], early: float, loss: float) -> None:
    dims = np.array(size)
    src = np.array([size[0] * SOURCE_AT[0], size[1] * SOURCE_AT[1], SOURCE_AT[2]])
    mic = np.array([size[0] * LISTENER_AT[0], size[1] * LISTENER_AT[1], LISTENER_AT[2]])
    for i in range(-4, 5):
        for j in range(-4, 5):
            for k in range(-3, 4):
                order = abs(i) + abs(j) + abs(k)
                if order == 0 or order > 7:
                    continue
                q = np.array([i, j, k])
                image = np.where(q & 1, q * dims + dims - src, q * dims + src)
                for c, side in ((0, -1.0), (1, 1.0)):
                    rel = image - mic
                    rel[0] -= side * EAR_OFFSET
                    d = float(np.hypot(np.hypot(rel[0], rel[1]), rel[2]))
                    t = (d - 3.0) / SPEED_OF_SOUND * sr + rng.uniform(-1.0, 1.0) * 2.0
                    if t < 20 or t > sr * 0.09:
                        continue
                    g = early * loss**order * 3.0 / d * (1.0 + side * 0.35 * (image[0] - mic[0]) / d)
                    n = int(t)
                    width = min(14, 1 + order * 2)
                    _spread_tap(ir[:, c], n, t - n, g * 1.3, width)


def _early_outdoor(ir: F64Array, sr: float, rng: np.random.Generator, early: float) -> None:
    for _ in range(26):
        t = 0.012 + 0.22 * rng.uniform() ** 1.3
        g = early * 0.5 * math.exp(-t / 0.11) * rng.uniform(0.3, 1.0)
        pan = rng.uniform(-1.0, 1.0)
        for c, side in ((0, -1.0), (1, 1.0)):
            n = int((t - side * pan * 0.0004) * sr)
            width = int(rng.integers(8, 41))
            if n < 0 or n + width > len(ir):
                continue
            ir[n : n + width, c] += g / width * 2.0 * (1.0 + side * pan * 0.5) * (0.5 + rng.uniform(size=width))


def room_impulse(
    sr: float,
    seed: int,
    rt60: tuple[float, float, float, float],
    early: float,
    late: float,
    size: tuple[float, float, float] | None = None,
    reflection_loss: float = 0.72,
) -> F64Array:
    """Stereo impulse response, shape (samples, 2). ``size`` None means outdoors."""
    if any(r <= 0 for r in rt60):
        raise ValueError("rt60 must be > 0")
    rng = np.random.default_rng(seed)
    n = math.ceil(sr * max(1.6, rt60[0] * 1.2))
    ir = np.zeros((n, 2))
    if size is None:
        _early_outdoor(ir, sr, rng, early)
    else:
        _early_indoor(ir, sr, rng, size, early, reflection_loss)
    s = np.arange(n, dtype=np.float64)
    fade = np.clip((s / sr - 0.012) / 0.05, 0.0, 1.0)
    indoor = 1.0 if size is None else 1.2
    for c in range(2):
        for (lo, hi), rt, level in zip(BANDS, rt60, BAND_LEVELS):
            noise = rng.uniform(-1.0, 1.0, n)
            noise = lfilter(*_svf(sr, lo, highpass=True), noise)
            noise = lfilter(*_svf(sr, hi, highpass=False), noise)
            ir[:, c] += np.asarray(noise) * np.exp(-6.9 / (rt * sr) * s) * fade * (late * level * indoor)
    return ir


_SPEC: dict[str, type] = {
    "outdoor": bool,
    "width": float,
    "depth": float,
    "height": float,
    "rt60_low": float,
    "rt60_low_mid": float,
    "rt60_high_mid": float,
    "rt60_high": float,
    "early": float,
    "late": float,
    "reflection_loss": float,
    "seed": int,
    "partition": int,
    "sample_rate": int,
}


class RoomReverbNode(BaseNode):
    """Mono send in, stereo room response out (synthetic impulse response)."""

    @classmethod
    def describe(cls, properties=None):
        return NodeDoc(
            description=(
                "Room reverb by convolution with a synthetic impulse response: image-source early "
                "reflections of a box room (or scattered outdoor echoes) and a noise tail with an "
                "RT60 per band. Mono in, stereo wet out, no added latency"
            ),
            category="Audio",
            inputs={"frames": "Mono send f32[1]"},
            outputs={"frames": "Stereo wet frames f32[2]"},
        )

    PROPERTIES: ClassVar[dict[str, PropertyDescription]] = {
        "outdoor": {"description": "Scattered echoes instead of a box room", "data_type": "bool", "default_value": False},
        "width": {"description": "Room width (m)", "data_type": "f64", "default_value": 13.0},
        "depth": {"description": "Room depth (m)", "data_type": "f64", "default_value": 8.0},
        "height": {"description": "Room height (m)", "data_type": "f64", "default_value": 2.7},
        "rt60_low": {"description": "RT60 (s), 40-350 Hz", "data_type": "f64", "default_value": 0.5},
        "rt60_low_mid": {"description": "RT60 (s), 350-1500 Hz", "data_type": "f64", "default_value": 0.42},
        "rt60_high_mid": {"description": "RT60 (s), 1500-5000 Hz", "data_type": "f64", "default_value": 0.36},
        "rt60_high": {"description": "RT60 (s), 5000-16000 Hz", "data_type": "f64", "default_value": 0.26},
        "early": {"description": "Early reflection level", "data_type": "f64", "default_value": 0.9},
        "late": {"description": "Late tail level", "data_type": "f64", "default_value": 0.42},
        "reflection_loss": {"description": "Amplitude kept per wall reflection", "data_type": "f64", "default_value": 0.72},
        "seed": {"description": "Random seed of the impulse response", "data_type": "i32", "default_value": 7},
        "partition": {"description": "Convolution partition (samples); larger is cheaper per sample", "data_type": "i32", "default_value": 1024},
        "sample_rate": SAMPLE_RATE_PROPERTY,
    }

    def __init__(self, name: str):
        super().__init__(name, "RoomReverb")
        add_input(self, "frames", frames_type(1), self._on_frames)
        self._out = add_output(self, "frames", frames_type(2))
        self._build()

    def impulse(self) -> F64Array:
        """The impulse response the node convolves with, shape (samples, 2)."""
        p = self.properties
        rt60 = (float(p["rt60_low"]), float(p["rt60_low_mid"]), float(p["rt60_high_mid"]), float(p["rt60_high"]))
        size = None if bool(p["outdoor"]) else (float(p["width"]), float(p["depth"]), float(p["height"]))
        return room_impulse(
            float(p["sample_rate"]), int(p["seed"]), rt60, float(p["early"]), float(p["late"]), size, float(p["reflection_loss"])
        )

    def _build(self) -> None:
        self._conv = PartitionedConvolver(self.impulse(), int(self.properties["partition"]))

    def _on_frames(self, values: list[PortValue]):
        x = values[0]
        if len(x) == 0:
            return
        if not x.any() and self._conv.skip(len(x)):
            # Zeros came in and the tail has died out: send the shared zeros
            self._out.dispatch([silence(len(x), 2)])
            return
        self._out.dispatch([self._conv.process(x[:, 0].astype(np.float64)).astype(np.float32)])

    def set_properties(self, properties: dict[str, PropertyDataType]):
        apply_numeric(self, properties, _SPEC)
        self._build()
        if self.parent_graph is not None:
            self.parent_graph.notify_node_updated(self)
