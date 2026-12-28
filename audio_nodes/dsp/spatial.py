"""Spatializer: place a stereo source by azimuth and distance.

The model is a distance ratio ``k = ref_distance / distance`` (distance kept
within ``min_distance .. max_distance``). From ``k`` and the azimuth the node
derives, per sample:

- left/right gains of the mid signal (equal-power, unity at the centre);
- the stereo width of the side signal, ``width * k**width_exponent``;
- the direct level, ``k**dry_exponent`` (1 at ``ref_distance``);
- the send level to a reverb, ``k**send_exponent``;

and once per block the cutoff of a one-pole lowpass,
``cutoff * k**cutoff_exponent`` (air absorption: far sources sound duller).

At ``ref_distance`` and azimuth 0 the node passes the mid signal unchanged
apart from the lowpass at ``cutoff``.
"""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np
from nonoha_core.data_type import PropertyDataType
from nonoha_core.node import BaseNode, NodeDoc, PropertyDescription
from nonoha_core.port import PortValue
from scipy.signal import lfilter

from ._common import (
    F32,
    SAMPLE_RATE_PROPERTY,
    Glide,
    add_input,
    add_output,
    apply_numeric,
    frames_type,
    last_value,
)

_SPEC: dict[str, type] = {
    "azimuth": float,
    "distance": float,
    "ref_distance": float,
    "min_distance": float,
    "max_distance": float,
    "spread": float,
    "dry_exponent": float,
    "send_exponent": float,
    "width": float,
    "width_exponent": float,
    "max_width": float,
    "cutoff": float,
    "cutoff_exponent": float,
    "min_cutoff": float,
    "max_cutoff": float,
    "glide": float,
    "sample_rate": int,
}


class SpatializerNode(BaseNode):
    """Stereo in, placed stereo out plus a mono reverb send."""

    @classmethod
    def describe(cls, properties=None):
        return NodeDoc(
            description=(
                "Place a stereo source by azimuth and distance: equal-power pan of the mid signal, "
                "stereo width, direct level, high-frequency loss and reverb send all follow the "
                "distance ratio ref_distance / distance"
            ),
            category="Audio",
            inputs={
                "frames": "Stereo frames f32[2]",
                "azimuth": "Direction -1 (left) to +1 (right)",
                "distance": "Distance in metres",
            },
            outputs={
                "frames": "Placed stereo frames f32[2]",
                "send": "Mono send to a reverb f32[1]: the mid signal times the send level",
            },
        )

    PROPERTIES: ClassVar[dict[str, PropertyDescription]] = {
        "azimuth": {"description": "Initial direction -1..+1", "data_type": "f64", "default_value": 0.0},
        "distance": {"description": "Initial distance in metres", "data_type": "f64", "default_value": 5.0},
        "ref_distance": {"description": "Distance (m) where the direct level is 1", "data_type": "f64", "default_value": 5.0},
        "min_distance": {"description": "Nearest distance (m) used", "data_type": "f64", "default_value": 1.0},
        "max_distance": {"description": "Farthest distance (m) used", "data_type": "f64", "default_value": 24.0},
        "spread": {"description": "Pan reached at azimuth +-1 (1 = fully left or right)", "data_type": "f64", "default_value": 0.92},
        "dry_exponent": {"description": "Direct level = k**dry_exponent", "data_type": "f64", "default_value": 0.85},
        "send_exponent": {"description": "Send level = k**send_exponent", "data_type": "f64", "default_value": 0.28},
        "width": {"description": "Side signal scale at ref_distance", "data_type": "f64", "default_value": 1.0},
        "width_exponent": {"description": "Side scale = width * k**width_exponent", "data_type": "f64", "default_value": 0.45},
        "max_width": {"description": "Largest side scale", "data_type": "f64", "default_value": 1.15},
        "cutoff": {"description": "Lowpass cutoff (Hz) at ref_distance", "data_type": "f64", "default_value": 19000.0},
        "cutoff_exponent": {"description": "Cutoff = cutoff * k**cutoff_exponent", "data_type": "f64", "default_value": 0.75},
        "min_cutoff": {"description": "Lowest cutoff (Hz)", "data_type": "f64", "default_value": 900.0},
        "max_cutoff": {"description": "Highest cutoff (Hz)", "data_type": "f64", "default_value": 20000.0},
        "glide": {"description": "Seconds to reach a new azimuth or distance", "data_type": "f64", "default_value": 0.05},
        "sample_rate": SAMPLE_RATE_PROPERTY,
    }

    def __init__(self, name: str):
        super().__init__(name, "Spatializer")
        add_input(self, "frames", frames_type(2), self._on_frames)
        add_input(self, "azimuth", F32, lambda v: self._azimuth.set(last_value(v)))
        add_input(self, "distance", F32, lambda v: self._distance.set(last_value(v)))
        self._out = add_output(self, "frames", frames_type(2))
        self._send = add_output(self, "send", frames_type(1))
        self._azimuth = Glide(float(self.properties["azimuth"]))
        self._distance = Glide(float(self.properties["distance"]))
        self._last = np.zeros(2)  # last lowpass output per channel
        self._load()

    def _load(self) -> None:
        p = self.properties
        self._ref = float(p["ref_distance"])
        self._dmin, self._dmax = float(p["min_distance"]), float(p["max_distance"])
        self._spread = float(p["spread"])
        self._dry_exp, self._send_exp = float(p["dry_exponent"]), float(p["send_exponent"])
        self._width, self._width_exp, self._max_width = float(p["width"]), float(p["width_exponent"]), float(p["max_width"])
        self._cutoff, self._cutoff_exp = float(p["cutoff"]), float(p["cutoff_exponent"])
        self._min_cutoff, self._max_cutoff = float(p["min_cutoff"]), float(p["max_cutoff"])
        self._glide = float(p["glide"])
        self._sr = float(p["sample_rate"])

    def ratio(self, distance: np.ndarray) -> np.ndarray:
        """Distance ratio k = ref_distance / distance, distance kept within its range."""
        return self._ref / np.clip(distance, self._dmin, self._dmax)

    def cutoff_at(self, k: float) -> float:
        return min(max(self._cutoff * k**self._cutoff_exp, self._min_cutoff), self._max_cutoff)

    def _on_frames(self, values: list[PortValue]):
        x = values[0]
        n = len(x)
        if n == 0:
            return
        k = self.ratio(self._distance.ramp(n, self._sr, self._glide))
        theta = np.clip(self._azimuth.ramp(n, self._sr, self._glide), -1.0, 1.0) * self._spread
        theta += 1.0
        theta *= math.pi / 4.0
        mid = (x[:, 0].astype(np.float64) + x[:, 1]) * 0.5
        side = (x[:, 0].astype(np.float64) - x[:, 1]) * 0.5
        side *= np.clip(self._width * k**self._width_exp, 0.0, self._max_width)
        placed = np.empty((n, 2))
        placed[:, 0] = mid * np.cos(theta) * math.sqrt(2.0) + side
        placed[:, 1] = mid * np.sin(theta) * math.sqrt(2.0) - side
        alpha = 1.0 - math.exp(-2.0 * math.pi * min(self.cutoff_at(float(k[-1])), self._sr * 0.45) / self._sr)
        # The one-pole state is (1 - alpha) * last output; rebuilt here because alpha may change per block.
        placed, _ = lfilter([alpha], [1.0, alpha - 1.0], placed, axis=0, zi=((1.0 - alpha) * self._last)[None, :])
        self._last = placed[-1].copy()
        placed *= (k**self._dry_exp)[:, None]
        self._out.dispatch([placed.astype(np.float32)])
        self._send.dispatch([(mid * k**self._send_exp).astype(np.float32)[:, None]])

    def set_properties(self, properties: dict[str, PropertyDataType]):
        apply_numeric(self, properties, _SPEC)
        self._load()
        if "azimuth" in properties:
            self._azimuth.jump(float(self.properties["azimuth"]))
        if "distance" in properties:
            self._distance.jump(float(self.properties["distance"]))
        if self.parent_graph is not None:
            self.parent_graph.notify_node_updated(self)
