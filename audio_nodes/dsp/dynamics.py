"""Compressor: feed-forward peak compressor (a limiter at high ratios).

The channels are linked: one gain, from the loudest channel of each sample,
is applied to all of them. The gain computer works in dB with a soft knee:

- below ``threshold - knee/2`` the gain is 0 dB;
- above ``threshold + knee/2`` the output level is
  ``threshold + (level - threshold) / ratio``;
- inside the knee the two join with a quadratic curve.

The gain reduction follows the target with one-pole smoothing: ``attack``
seconds when the reduction grows, ``release`` seconds when it shrinks.
``makeup`` dB is added at the end.
"""

from __future__ import annotations

import math
from typing import ClassVar, TypeAlias

import numpy as np
from nonoha_core.data_type import PropertyDataType
from nonoha_core.node import NodeDoc, PropertyDescription
from nonoha_core.port import PortValue
from numpy.typing import NDArray

from ._common import (
    F32,
    SAMPLE_RATE_PROPERTY,
    ChannelsNode,
    add_input,
    add_output,
    apply_numeric,
    frames_type,
)

F64Array: TypeAlias = NDArray[np.float64]

_SPEC: dict[str, type] = {
    "threshold": float,
    "ratio": float,
    "knee": float,
    "attack": float,
    "release": float,
    "makeup": float,
    "sample_rate": int,
}


def static_gain_db(level_db: F64Array, threshold: float, ratio: float, knee: float) -> F64Array:
    """Target gain (dB, <= 0) for input levels in dB."""
    over = level_db - threshold
    slope = 1.0 / ratio - 1.0
    gain = np.where(over > 0.0, slope * over, 0.0)
    if knee > 0.0:
        inside = np.abs(over) <= knee / 2.0
        gain = np.where(inside, slope * (over + knee / 2.0) ** 2 / (2.0 * knee), gain)
    return gain


def smooth_reduction(target: F64Array, start: float, attack: float, release: float) -> tuple[F64Array, float]:
    """One-pole smoothing of the gain (dB): ``attack`` coefficient going down, ``release`` going up."""
    out = np.empty_like(target)
    g = start
    for i, t in enumerate(target.tolist()):
        g += (attack if t < g else release) * (t - g)
        out[i] = g
    return out, g


class CompressorNode(ChannelsNode):
    """Linked-channel peak compressor with soft knee, attack, release and makeup gain."""

    @classmethod
    def describe(cls, properties=None):
        return NodeDoc(
            description=(
                "Feed-forward peak compressor with linked channels: soft knee, attack and release "
                "smoothing of the gain reduction, and makeup gain. A high ratio (20 or more) makes it a limiter"
            ),
            category="Audio",
            inputs={"frames": "Audio frames f32[channels]"},
            outputs={"frames": "Compressed frames", "reduction": "Gain reduction at the end of the block (dB, <= 0) f32"},
        )

    PROPERTIES: ClassVar[dict[str, PropertyDescription]] = {
        "threshold": {"description": "Level (dBFS) where compression starts", "data_type": "f64", "default_value": -6.0},
        "ratio": {"description": "Input dB over the threshold per output dB (>= 1)", "data_type": "f64", "default_value": 20.0},
        "knee": {"description": "Width (dB) of the soft knee around the threshold", "data_type": "f64", "default_value": 2.0},
        "attack": {"description": "Seconds for the gain reduction to grow (1 - 1/e)", "data_type": "f64", "default_value": 0.001},
        "release": {"description": "Seconds for the gain reduction to recover (1 - 1/e)", "data_type": "f64", "default_value": 0.1},
        "makeup": {"description": "Gain (dB) added after compression", "data_type": "f64", "default_value": 0.0},
        "channels": {"description": "Channel count of the frames ports", "data_type": "i32", "default_value": 2},
        "sample_rate": SAMPLE_RATE_PROPERTY,
    }

    def __init__(self, name: str):
        super().__init__(name, "Compressor")
        self._channels = int(self.properties["channels"])
        add_input(self, "frames", frames_type(self._channels), self._on_frames)
        self._out = add_output(self, "frames", frames_type(self._channels))
        self._reduction = add_output(self, "reduction", F32)
        self._frames_inputs = {"frames": self._on_frames}
        self._frames_outputs = ("frames",)
        self._gain_db = 0.0
        self._load()

    def _load(self) -> None:
        p = self.properties
        sr = float(p["sample_rate"])
        self._threshold = float(p["threshold"])
        self._ratio = max(1.0, float(p["ratio"]))
        self._knee = max(0.0, float(p["knee"]))
        self._attack = 1.0 - math.exp(-1.0 / max(1.0, float(p["attack"]) * sr))
        self._release = 1.0 - math.exp(-1.0 / max(1.0, float(p["release"]) * sr))
        self._makeup = float(p["makeup"])

    def _on_frames(self, values: list[PortValue]):
        x = values[0]
        if len(x) == 0:
            return
        peak = np.max(np.abs(x), axis=1).astype(np.float64)
        level = 20.0 * np.log10(np.maximum(peak, 1e-9))
        target = static_gain_db(level, self._threshold, self._ratio, self._knee)
        gain_db, self._gain_db = smooth_reduction(target, self._gain_db, self._attack, self._release)
        gain = 10.0 ** ((gain_db + self._makeup) / 20.0)
        self._out.dispatch([(x * gain[:, None]).astype(np.float32)])
        self._reduction.dispatch([np.array([self._gain_db], dtype=np.float32)])

    def set_properties(self, properties: dict[str, PropertyDataType]):
        apply_numeric(self, properties, _SPEC)
        self._load()
        if "channels" in properties:
            self._set_channels(int(properties["channels"]))
            self._out = self.outputs["frames"]
        if self.parent_graph is not None:
            self.parent_graph.notify_node_updated(self)
