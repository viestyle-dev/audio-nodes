"""Tests for AudioFileWrite (frames to an audio file, no audio device)."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

from audio_nodes.audio_file_write_node import AudioFileWriteNode
from audio_nodes.dsp.clock import AudioClockNode
from audio_nodes.dsp.generators import OscillatorNode

SR = 48000
ANY = np.array([True])


def make_writer(data_dir: Path, **properties) -> tuple[AudioFileWriteNode, list[float], list[bool]]:
    node = AudioFileWriteNode("writer")
    graph = Mock()
    graph.persist.data_dir_path = data_dir
    node.parent_graph = graph
    node.set_properties({"sample_rate": SR, **properties})
    written: list[float] = []
    done: list[bool] = []
    node.outputs["written"].subscribe(id(written), lambda v: written.append(float(v[0][0])))
    node.outputs["done"].subscribe(id(done), lambda v: done.append(bool(v[0][0])))
    return node, written, done


def ramp(n: int, channels: int, start: int = 0) -> np.ndarray:
    col = (np.arange(start, start + n, dtype=np.float32) / 100000.0)[:, None]
    return np.repeat(col, channels, axis=1)


def test_writes_exactly_seconds_then_closes_once(tmp_path):
    node, written, done = make_writer(tmp_path, file_path="out/a.wav", channels=2, seconds=0.25)
    node.inputs["start"].dispatch([ANY])
    for i in range(10):  # 10 blocks of 2400 = 0.5 s offered, 0.25 s wanted
        node.inputs["frames"].dispatch([ramp(2400, 2, start=i * 2400)])
    assert done == [True]
    assert written[-1] == pytest.approx(0.25)
    data, sr = sf.read(tmp_path / "out" / "a.wav", dtype="float32", always_2d=True)
    assert sr == SR
    assert data.shape == (12000, 2)
    np.testing.assert_array_equal(data, ramp(12000, 2))


def test_writes_only_between_start_and_stop(tmp_path):
    node, _, done = make_writer(tmp_path, file_path="b.wav", channels=1)
    node.inputs["frames"].dispatch([ramp(100, 1)])  # before start: ignored
    node.inputs["start"].dispatch([ANY])
    node.inputs["frames"].dispatch([ramp(300, 1)])
    node.inputs["stop"].dispatch([ANY])
    node.inputs["frames"].dispatch([ramp(100, 1)])  # after stop: ignored
    node.inputs["stop"].dispatch([ANY])  # second stop: no second done
    assert done == [True]
    assert sf.info(str(tmp_path / "b.wav")).frames == 300


def test_start_again_overwrites(tmp_path):
    node, _, _ = make_writer(tmp_path, file_path="c.wav", channels=1)
    node.inputs["start"].dispatch([ANY])
    node.inputs["frames"].dispatch([ramp(500, 1)])
    node.inputs["start"].dispatch([ANY])
    node.inputs["frames"].dispatch([ramp(200, 1)])
    node.finalize()
    assert sf.info(str(tmp_path / "c.wav")).frames == 200


def test_pcm16_subtype(tmp_path):
    node, _, _ = make_writer(tmp_path, file_path="d.wav", channels=1, subtype="PCM_16", seconds=0.01)
    node.inputs["start"].dispatch([ANY])
    node.inputs["frames"].dispatch([ramp(1000, 1)])
    assert sf.info(str(tmp_path / "d.wav")).subtype == "PCM_16"


def test_unknown_subtype_is_refused(tmp_path):
    node = AudioFileWriteNode("writer")
    with pytest.raises(ValueError):
        node.set_properties({"subtype": "MP3"})


def test_empty_path_or_no_flow_writes_nothing(tmp_path):
    node, written, _ = make_writer(tmp_path, channels=1)
    node.inputs["start"].dispatch([ANY])
    node.inputs["frames"].dispatch([ramp(10, 1)])
    assert written == []
    lone = AudioFileWriteNode("lone")
    lone.set_properties({"file_path": "x.wav"})
    lone.inputs["start"].dispatch([ANY])  # no parent graph: logs, writes nothing
    assert list(tmp_path.iterdir()) == []


def test_channels_change_rebuilds_the_frames_port(tmp_path):
    node, _, _ = make_writer(tmp_path, file_path="e.wav", channels=2)
    node.set_properties({"channels": 1})
    assert node.inputs["frames"].value_type_list[0].shape == (1,)
    node.inputs["start"].dispatch([ANY])
    node.inputs["frames"].dispatch([ramp(50, 1)])
    node.finalize()
    assert sf.info(str(tmp_path / "e.wav")).channels == 1


def test_renders_a_clocked_graph_faster_than_real_time(tmp_path):
    """A clock whose prefill covers the length renders the whole file on start."""
    clock = AudioClockNode("clock")
    clock.set_properties({"sample_rate": SR, "block_size": 2400, "prefill_blocks": 20})
    osc = OscillatorNode("osc")
    osc.set_properties({"sample_rate": SR, "frequency": 1000.0, "amplitude": 0.5})
    node, _, done = make_writer(tmp_path, file_path="tone.wav", channels=1, seconds=1.0)
    clock.outputs["time"].subscribe(id(osc), lambda v: osc.inputs["time"].dispatch(v))
    osc.outputs["frames"].subscribe(id(node), lambda v: node.inputs["frames"].dispatch(v))

    node.inputs["start"].dispatch([ANY])
    clock.inputs["start"].dispatch([ANY])

    assert done == [True]
    data, _ = sf.read(tmp_path / "tone.wav", dtype="float32")
    assert len(data) == SR
    spectrum = np.abs(np.fft.rfft(data))
    assert np.argmax(spectrum) * SR / len(data) == pytest.approx(1000.0, abs=1.0)
    assert np.max(np.abs(data)) == pytest.approx(0.5, abs=0.01)
