"""AudioFileWrite — write the frames a graph produces to an audio file.

No audio device is involved, so a graph can render faster than real time:
an AudioClock whose prefill covers the whole length emits every block on
``start``, and this node writes them as they arrive.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import ClassVar

import numpy as np
import soundfile as sf
from nonoha_core.data_type import PropertyDataType
from nonoha_core.node import NodeDoc, PropertyDescription
from nonoha_core.port import PortValue

from .dsp._common import (
    ANY,
    BOOL,
    F64,
    ChannelsNode,
    add_input,
    add_output,
    apply_numeric,
    frames_type,
)

logger = logging.getLogger(__name__)

SUBTYPES = ("FLOAT", "PCM_16", "PCM_24")


class AudioFileWriteNode(ChannelsNode):
    """Write incoming frames to a file between ``start`` and ``stop`` (or ``seconds``)."""

    @classmethod
    def describe(cls, properties=None):
        return NodeDoc(
            description=(
                "Write audio frames to a file (WAV, FLAC, ... by extension). "
                "'start' creates the file; frames are written until 'stop' "
                "or until 'seconds' of audio have been written."
            ),
            category="Audio",
            inputs={
                "frames": "Audio frames f32[channels] to write",
                "start": "Any value: create (or overwrite) the file and start writing",
                "stop": "Any value: close the file",
            },
            outputs={
                "written": "Seconds of audio written so far, after each block",
                "done": "True, dispatched once when the file is closed",
            },
        )

    PROPERTIES: ClassVar[dict[str, PropertyDescription]] = {
        "file_path": {
            "description": "Output file path relative to the flow's data directory; the extension picks the format",
            "data_type": "str",
            "default_value": "",
        },
        "channels": {"description": "Channel count of the frames port and the file", "data_type": "i32", "default_value": 2},
        "sample_rate": {"description": "Sample rate written to the file, in Hz", "data_type": "i32", "default_value": 44100},
        "seconds": {"description": "Length to write, in seconds; 0 = until stop", "data_type": "f64", "default_value": 0.0},
        "subtype": {"description": "Sample format: FLOAT, PCM_16 or PCM_24", "data_type": "str", "default_value": "FLOAT"},
    }

    def __init__(self, name: str):
        super().__init__(name, "AudioFileWrite")
        self._channels = int(self.properties["channels"])
        add_input(self, "frames", frames_type(self._channels), self._on_frames)
        add_input(self, "start", ANY, self._on_start)
        add_input(self, "stop", ANY, self._on_stop)
        self._out_written = add_output(self, "written", F64)
        self._out_done = add_output(self, "done", BOOL)
        self._frames_inputs = {"frames": self._on_frames}
        self._frames_outputs = ()
        self._file: sf.SoundFile | None = None
        self._written = 0
        self._limit = 0
        self._done = np.array([True])
        self._done.setflags(write=False)
        self._mirror()

    def _mirror(self) -> None:
        p = self.properties
        self._file_path = str(p["file_path"])
        self._sr = int(p["sample_rate"])
        self._seconds = max(0.0, float(p["seconds"]))
        subtype = str(p["subtype"])
        if subtype not in SUBTYPES:
            raise ValueError(f"subtype must be one of {', '.join(SUBTYPES)}")
        self._subtype = subtype

    def _resolve(self) -> Path:
        graph = self.parent_graph
        if graph is None or graph.persist is None:
            raise RuntimeError(f"{self.name}: no data directory (the node is not in a saved flow)")
        return graph.persist.data_dir_path / self._file_path

    def _on_start(self, values: list[PortValue]):
        self._close(notify=False)
        if self._file_path == "":
            logger.error(f"{self.name}: file_path is empty")
            return
        try:
            path = self._resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = sf.SoundFile(
                path, mode="w", samplerate=self._sr, channels=self._channels, subtype=self._subtype
            )
        except (OSError, RuntimeError, sf.LibsndfileError) as e:
            logger.error(f"{self.name}: cannot create {self._file_path}: {e}")
            self._file = None
            return
        self._written = 0
        self._limit = round(self._seconds * self._sr)

    def _on_frames(self, values: list[PortValue]):
        f = self._file
        if f is None:
            return
        block = values[0]
        if self._limit > 0:
            block = block[: self._limit - self._written]
        f.write(block)
        self._written += len(block)
        self._out_written.dispatch([np.array([self._written / self._sr], dtype=np.float64)])
        if self._limit > 0 and self._written >= self._limit:
            self._close(notify=True)

    def _on_stop(self, values: list[PortValue]):
        self._close(notify=True)

    def _close(self, notify: bool) -> None:
        f = self._file
        if f is None:
            return
        self._file = None
        f.close()
        if notify:
            self._out_done.dispatch([self._done])

    def set_properties(self, properties: dict[str, PropertyDataType]):
        apply_numeric(
            self,
            properties,
            {"file_path": str, "sample_rate": int, "seconds": float, "subtype": str},
        )
        self._mirror()
        if "channels" in properties:
            self._close(notify=True)
            self._set_channels(int(properties["channels"]))
        if self.parent_graph is not None:
            self.parent_graph.notify_node_updated(self)

    def finalize(self):
        self._close(notify=False)
        super().finalize()
