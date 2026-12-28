"""Tests for the block-based synthesis nodes (audio_nodes.dsp)."""

import os
import subprocess
import sys
import time

import numpy as np
import pytest

from nonoha_core._testing import assert_all_ports_documented
from nonoha_core.node_registry import NodeRegistry
from nonoha_core.nodes.value_nodes import EmptyValueNode, ZerosNode

import audio_nodes
from audio_nodes.dsp import NODES
from audio_nodes.dsp.clock import AudioClockNode
from audio_nodes.dsp.generators import NoiseNode, OscillatorNode
from audio_nodes.dsp._common import silence
from audio_nodes.dsp.processors import EnvelopeNode, MixerNode, ModFilterNode, PannerNode, SoftClipNode
from audio_nodes.dsp.reverb import ReverbNode
from audio_nodes.dsp.voices import PolyVoiceNode

SR = 44100
BLOCK = 2205
ANY = np.array([True])


def clock_block(n=BLOCK, start=0):
    return [np.arange(start, start + n, dtype=np.float64) / SR]


def collect(port):
    got = []
    port.subscribe(id(got), lambda v: got.append(v[0]))
    return got


# --- registration -----------------------------------------------------------------

def test_portable_registration_excludes_device_nodes():
    registry = NodeRegistry()
    audio_nodes.register_portable_nodes(registry)
    names = set(registry.node_definitions)
    assert set(NODES) | {"AudioGain"} == names
    sub = NodeRegistry()
    for name, factory in NODES.items():
        sub.register_node(name, factory)
    assert_all_ports_documented(sub)


def test_portable_registration_never_imports_sounddevice():
    code = (
        "import sys, audio_nodes\n"
        "from nonoha_core.node_registry import NodeRegistry\n"
        "audio_nodes.register_portable_nodes(NodeRegistry())\n"
        "assert 'sounddevice' not in sys.modules, 'sounddevice was imported'\n"
    )
    env = dict(os.environ)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


# --- AudioClock -----------------------------------------------------------------------

def test_clock_prefill_then_demand():
    clock = AudioClockNode("c")
    clock.set_properties({"block_size": 100, "prefill_blocks": 3, "blocks_per_demand": 2})
    times, primed = collect(clock.outputs["time"]), collect(clock.outputs["primed"])

    clock.inputs["demand"].dispatch([ANY])
    assert times == []  # not started yet

    clock.inputs["start"].dispatch([ANY])
    assert len(times[0]) == 300 and primed and bool(primed[0][0])
    clock.inputs["demand"].dispatch([ANY])
    assert len(times[1]) == 200
    np.testing.assert_allclose(times[1][0], 300 / SR)  # continuous time

    clock.inputs["stop"].dispatch([ANY])
    clock.inputs["demand"].dispatch([ANY])
    assert len(times) == 2



def test_clock_sends_one_time_block_per_request_and_no_end():
    """A block is one 'time' value: what a block is over is known from the values that arrive, not from a second signal."""
    clock = AudioClockNode("c")
    clock.set_properties({"block_size": 100, "prefill_blocks": 2, "blocks_per_demand": 1})
    sizes: list[int] = []
    clock.outputs["time"].subscribe(1, lambda v: sizes.append(len(v[0])))
    clock.inputs["start"].dispatch([ANY])
    clock.inputs["demand"].dispatch([ANY])
    assert sizes == [200, 100]
    assert set(clock.outputs) == {"time", "primed"}

# --- Oscillator / Noise --------------------------------------------------------------

def test_oscillator_frequency_and_phase_continuity():
    osc = OscillatorNode("o")
    osc.set_properties({"frequency": 441.0, "amplitude": 1.0, "glide": 0.0})
    out = collect(osc.outputs["frames"])
    osc.inputs["time"].dispatch(clock_block(SR))
    y = out[0][:, 0]
    spectrum = np.abs(np.fft.rfft(y))
    assert np.argmax(spectrum) == 441  # 1 Hz bins over one second

    # Change pitch between blocks: the waveform must not jump.
    osc.inputs["frequency"].dispatch([np.array([660.0], np.float32)])
    osc.inputs["time"].dispatch(clock_block(BLOCK))
    joined = np.concatenate([out[0][-200:, 0], out[1][:200, 0]])
    max_step = 2 * np.pi * 660 / SR
    assert np.max(np.abs(np.diff(joined))) <= max_step * 1.01


@pytest.mark.parametrize("wave", ["saw", "square", "triangle"])
def test_oscillator_waveforms_bounded(wave):
    osc = OscillatorNode("o")
    osc.set_properties({"waveform": wave, "frequency": 3000.0, "amplitude": 0.5})
    out = collect(osc.outputs["frames"])
    osc.inputs["time"].dispatch(clock_block())
    assert out[0].shape == (BLOCK, 1)
    assert np.all(np.isfinite(out[0])) and np.max(np.abs(out[0])) <= 0.5 * 1.1


def test_noise_colors_have_falling_spectrum():
    def band_ratio(color):
        node = NoiseNode("n")
        node.set_properties({"color": color, "amplitude": 1.0, "seed": 7})
        out = collect(node.outputs["frames"])
        for _ in range(20):
            node.inputs["time"].dispatch(clock_block(4096))
        y = np.concatenate(out)[:, 0]
        power = np.abs(np.fft.rfft(y)) ** 2
        freqs = np.fft.rfftfreq(len(y), 1 / SR)
        low = power[(freqs > 200) & (freqs < 400)].mean()
        high = power[(freqs > 6400) & (freqs < 12800)].mean()
        return 10 * np.log10(low / high)

    assert abs(band_ratio("white")) < 2.0
    assert 10.0 < band_ratio("pink") < 20.0  # ~3 dB/oct over 5 octaves
    assert band_ratio("brown") > band_ratio("pink")


# --- ModFilter / Panner / SoftClip --------------------------------------------------

def sine(freq, n=BLOCK, amp=1.0):
    t = np.arange(n) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32).reshape(-1, 1)


def test_lowpass_attenuates_and_sweeps_stay_stable():
    filt = ModFilterNode("f")
    filt.set_properties({"cutoff": 500.0, "glide": 0.0})
    out = collect(filt.outputs["frames"])
    for _ in range(4):
        filt.inputs["frames"].dispatch([sine(8000)])
    rms = np.sqrt(np.mean(out[-1] ** 2))
    assert rms < 0.707 / 20  # > 26 dB down

    rng = np.random.default_rng(3)
    for _ in range(50):
        filt.inputs["cutoff"].dispatch([np.array([rng.uniform(30, 18000)], np.float32)])
        filt.inputs["q"].dispatch([np.array([rng.uniform(0.5, 12)], np.float32)])
        filt.inputs["frames"].dispatch([rng.standard_normal((BLOCK, 1)).astype(np.float32)])
    assert np.all(np.isfinite(out[-1])) and np.max(np.abs(out[-1])) < 50


def test_filter_channels_change_rebuilds_ports():
    filt = ModFilterNode("f")
    filt.set_properties({"channels": 2})
    assert filt.inputs["frames"].value_type_list[0].shape == (2,)
    out = collect(filt.outputs["frames"])
    filt.inputs["frames"].dispatch([np.zeros((10, 2), np.float32)])
    assert out[0].shape == (10, 2)


def test_panner_equal_power():
    pan = PannerNode("p")
    pan.set_properties({"glide": 0.0})
    out = collect(pan.outputs["frames"])
    pan.inputs["frames"].dispatch([np.ones((4, 1), np.float32)])
    np.testing.assert_allclose(out[0][0], [np.sqrt(0.5)] * 2, rtol=1e-5)
    pan.inputs["pan"].dispatch([np.array([-1.0], np.float32)])
    pan.inputs["frames"].dispatch([np.ones((4, 1), np.float32)])
    np.testing.assert_allclose(out[1][-1], [1.0, 0.0], atol=1e-6)


def test_soft_clip_bounds():
    clip = SoftClipNode("s")
    clip.set_properties({"drive": 2.0})
    out = collect(clip.outputs["frames"])
    clip.inputs["frames"].dispatch([np.array([[-10, 10], [0, 0.01]], np.float32)])
    assert np.max(np.abs(out[0])) <= 1.0 + 1e-6 and out[0][1, 0] == 0


# --- Mixer ------------------------------------------------------------------------------

def feed(mixer, i, block):
    """What an edge into the value ``in.i`` does."""
    mixer.inputs["in"].receive_value_with_index(i, [block])


def test_mixer_has_one_input_with_a_value_per_source_and_the_flag_on_the_last():
    mixer = MixerNode("m")
    mixer.set_properties({"inputs": 3, "channels": 1})
    port = mixer.inputs["in"]
    assert len(port.value_type_list) == 3 and port.value_type_list[0].shape == (1,)
    assert port.dispatch_flags == [False, False, True]
    assert [k for k in mixer.inputs if not k.startswith("@")] == ["in", "gain"]


def test_mixer_fires_when_the_flagged_source_arrives_with_every_value():
    a = np.full((5, 2), 0.25, np.float32)
    b = np.full((5, 2), 0.5, np.float32)
    mixer = MixerNode("m")
    mixer.set_properties({"inputs": 2})
    out = collect(mixer.outputs["frames"])
    feed(mixer, 0, a)
    assert out == []  # the flag is on in.1
    feed(mixer, 1, b)
    np.testing.assert_allclose(out[0], 0.75)


def test_mixer_waits_for_a_value_that_has_not_arrived():
    """The flagged source alone does not fire the input: every value must hold one."""
    mixer = MixerNode("m")
    mixer.set_properties({"inputs": 3})
    out = collect(mixer.outputs["frames"])
    feed(mixer, 0, np.ones((3, 2), np.float32))
    feed(mixer, 2, np.ones((3, 2), np.float32))
    assert out == []  # in.1 has not arrived
    feed(mixer, 1, np.ones((3, 2), np.float32))
    assert out == []  # not flagged: it waits for the next round of the last source
    feed(mixer, 2, np.ones((3, 2), np.float32))
    np.testing.assert_allclose(out[0], 3.0)


def test_mixer_gain_input_replaces_the_gain_property():
    """The gain input sets the output gain from the next block."""
    a = np.full((5, 2), 0.25, np.float32)
    mixer = MixerNode("m")
    mixer.set_properties({"inputs": 1, "gain": 0.7})
    out = collect(mixer.outputs["frames"])
    feed(mixer, 0, a)
    mixer.inputs["gain"].dispatch([np.array([2.0], np.float32)])
    feed(mixer, 0, a)
    assert len(out) == 2
    np.testing.assert_allclose(out[0], 0.25 * 0.7, rtol=1e-6)
    np.testing.assert_allclose(out[1], 0.5, rtol=1e-6)
    assert mixer.properties["gain"] == 2.0


def test_mixer_adds_silent_inputs_and_passes_silence_on():
    """A quiet source sends zero frames: the sum is the others, and zeros of the block's length when all are quiet."""
    a = np.full((5, 2), 0.25, np.float32)
    mixer = MixerNode("m")
    mixer.set_properties({"inputs": 3, "gain": 2.0})
    out = collect(mixer.outputs["frames"])
    for i, v in enumerate((silence(5, 2), a, silence(5, 2))):
        feed(mixer, i, v)
    np.testing.assert_allclose(out[0], 0.5)
    for i in range(3):
        feed(mixer, i, silence(5, 2))
    assert out[1].shape == (5, 2) and out[1].dtype == np.float32 and not out[1].any()


def test_mixer_adds_silence_as_zeros_of_ones_own():
    """A quiet node's kept silence gives the same frames as zeros made each block."""
    rng = np.random.default_rng(0)
    blocks = [rng.standard_normal((7, 2)).astype(np.float32) for _ in range(4)]
    zeros, shared = MixerNode("z"), MixerNode("s")
    zeros.set_properties({"inputs": 3})
    shared.set_properties({"inputs": 3})
    got_z, got_s = collect(zeros.outputs["frames"]), collect(shared.outputs["frames"])
    for x in blocks:
        for i, v in enumerate((x, np.zeros((7, 2), np.float32), x * 0.5)):
            feed(zeros, i, v)
        for i, v in enumerate((x, silence(7, 2), x * 0.5)):
            feed(shared, i, v)
    for z, s in zip(got_z, got_s, strict=True):
        np.testing.assert_array_equal(z, s)


def test_mixer_broadcasts_a_value_of_one_frame_to_every_frame():
    """(B, 2) + (1, 2) as np.add does: the one frame adds to each of the B frames, in either order."""
    a = np.arange(10, dtype=np.float32).reshape(5, 2)
    one = np.array([[0.5, -1.0]], np.float32)
    for order in ((a, one), (one, a)):
        mixer = MixerNode("m")
        mixer.set_properties({"inputs": 2})
        out = collect(mixer.outputs["frames"])
        for i, v in enumerate(order):
            feed(mixer, i, v)
        np.testing.assert_array_equal(out[0], a + one)


def test_mixer_skips_a_value_whose_one_frame_is_zero():
    """A (1, 2) zero frame and a (B, 2) stride-0 view of one zero frame add nothing: the sum is the other source."""
    a = np.full((5, 2), 0.25, np.float32)
    zero_row = np.zeros((1, 2), np.float32)
    view = np.broadcast_to(zero_row, (5, 2))
    mixer = MixerNode("m")
    mixer.set_properties({"inputs": 3, "gain": 2.0})
    out = collect(mixer.outputs["frames"])
    for i, v in enumerate((zero_row, a, view)):
        feed(mixer, i, v)
    assert out[0].shape == (5, 2)
    np.testing.assert_array_equal(out[0], a * 2.0)


def test_mixer_passes_on_the_zeros_that_arrived_when_all_are_quiet():
    """All quiet: the Mixer makes no zeros of its own and knows no length; it sends one of the zeros it got."""
    zero_row = np.zeros((1, 2), np.float32)
    mixer = MixerNode("m")
    mixer.set_properties({"inputs": 3})
    out = collect(mixer.outputs["frames"])
    for i in range(3):
        feed(mixer, i, zero_row)
    assert out[0] is zero_row


def test_mixer_keeps_no_value_past_its_dispatch():
    """A source reuses its buffer: what the Mixer sent does not change when the buffer is written again."""
    buf = np.full((3, 2), 1.0, np.float32)
    mixer = MixerNode("m")
    mixer.set_properties({"inputs": 2})
    out = collect(mixer.outputs["frames"])
    feed(mixer, 0, buf)
    feed(mixer, 1, buf)
    buf[:] = 9.0
    np.testing.assert_allclose(out[0], 2.0)


def test_mixer_input_count_change_keeps_the_flag_on_the_last():
    mixer = MixerNode("m")
    mixer.set_properties({"inputs": 6})
    assert mixer.inputs["in"].dispatch_flags == [False] * 5 + [True]
    mixer.set_properties({"inputs": 2})
    assert mixer.inputs["in"].dispatch_flags == [False, True]
    assert [k for k in mixer.inputs if not k.startswith("@")] == ["in", "gain"]
    mixer.set_properties({"channels": 1})
    assert mixer.inputs["in"].value_type_list[0].shape == (1,)
    assert len(mixer.inputs["in"].value_type_list) == 2


def _graph_with_sources(count: int):
    """count sources driven in order by a Sequence from one clock input, into the Mixer's one input."""
    from nonoha_core.data_type import DataType, PortValueType
    from nonoha_core.node import BaseNodeGraph
    from nonoha_core.nodes.flow_control_nodes import SequenceNode
    from nonoha_core.port import StaticTypeInputPort

    graph = BaseNodeGraph("g", {})
    graph.add_input_port(StaticTypeInputPort("time", [PortValueType(DataType.Float64)]))
    seq = SequenceNode("seq")
    seq.set_properties({"count": count, "value_type_list": "f64"})
    graph.add_node(seq)
    graph.connect_input_to_node("time", "seq", "in")
    sources = []
    for i in range(count):
        osc = OscillatorNode(f"s{i}")
        osc.set_properties({"frequency": 110.0 * (i + 1), "amplitude": 0.2, "sample_rate": SR})
        graph.add_node(osc)
        graph.connect_nodes("seq", f"out_{i}", f"s{i}", "time")
        sources.append(osc)
    mixer = MixerNode("mix")
    mixer.set_properties({"inputs": count, "channels": 1})
    graph.add_node(mixer)
    for i in range(count):
        graph.connect_nodes(f"s{i}", "frames", "mix", f"in.{i}")
    return graph, mixer


def test_mixer_in_a_graph_mixes_each_block_once_in_step():
    graph, mixer = _graph_with_sources(3)
    out = collect(mixer.outputs["frames"])
    for k in range(4):
        graph.inputs["time"].dispatch(clock_block(start=k * BLOCK))
    assert len(out) == 4 and all(len(o) == BLOCK for o in out)



def test_silence_is_read_only_zero_frames():
    """silence(n, c): zero frames a quiet node keeps and sends every block of one length; nobody can write them."""
    a, b = silence(BLOCK, 2), silence(5, 1)
    assert a.shape == (BLOCK, 2) and b.shape == (5, 1) and a.dtype == np.float32
    assert not a.any() and not a.flags.writeable
    with pytest.raises(ValueError):
        a[0, 0] = 1.0


def test_silence_holds_one_frame_whatever_the_block_length():
    """silence(n, c) is one zero frame shown as n frames (stride 0): its memory does not grow with n, its length is n."""
    a, b = silence(BLOCK, 2), silence(7, 2)
    assert len(a) == BLOCK and len(b) == 7
    assert a.strides[0] == 0 and b.strides[0] == 0
    assert np.shares_memory(a, b)  # the same one zero frame for every length


def test_mixer_with_every_source_quiet_keeps_the_block_length():
    """All quiet: the Mixer passes on zeros of the block's length, so the nodes after it still advance a block."""
    mixer = MixerNode("m")
    mixer.set_properties({"inputs": 2})
    out = collect(mixer.outputs["frames"])
    feed(mixer, 0, silence(BLOCK, 2))
    feed(mixer, 1, silence(BLOCK, 2))
    assert len(out) == 1 and out[0].shape == (BLOCK, 2) and not out[0].any()


def test_silence_is_what_the_zeros_node_sends():
    """silence and nonoha-core's Zeros node send the same frames: zeros of the block's shape, read-only."""
    zeros = ZerosNode("z")
    zeros.set_properties({"value_type": "f32[2]"})
    got = collect(zeros.outputs["zeros"])
    zeros.inputs["dispatch"].dispatch(clock_block())
    np.testing.assert_array_equal(got[0], silence(BLOCK, 2))
    assert got[0].dtype == np.float32 and not got[0].flags.writeable


def test_mixer_adds_what_the_zeros_node_sends():
    """A Zeros node's value goes into the Mixer like a quiet source: the sum is the others alone, all Zeros is zeros."""
    zeros = ZerosNode("z")
    zeros.set_properties({"value_type": "f32[2]"})
    got = collect(zeros.outputs["zeros"])
    zeros.inputs["dispatch"].dispatch(clock_block(5))
    a = np.full((5, 2), 0.25, np.float32)
    mixer = MixerNode("m")
    mixer.set_properties({"inputs": 2})
    out = collect(mixer.outputs["frames"])
    feed(mixer, 0, got[0])
    feed(mixer, 1, a)
    np.testing.assert_array_equal(out[0], a)
    feed(mixer, 0, got[0])
    feed(mixer, 1, got[0])
    assert out[1].shape == (5, 2) and not out[1].any()


def test_zeros_in_place_of_a_source_keeps_the_mixer_firing_in_step():
    """Taking a source out while it plays: its value gets zeros, the others go on as if the source were quiet."""
    graph, mixer = _graph_with_sources(3)
    out = collect(mixer.outputs["frames"])
    s1, s2 = collect(graph.nodes["s1"].outputs["frames"]), collect(graph.nodes["s2"].outputs["frames"])
    graph.inputs["time"].dispatch(clock_block())
    graph.disconnect_nodes("s0", "frames", "mix", "in.0")
    quiet = ZerosNode("quiet")
    quiet.set_properties({"value_type": "f32[1]"})
    graph.add_node(quiet)
    graph.connect_nodes("seq", "out_0", "quiet", "dispatch")
    graph.connect_nodes("quiet", "zeros", "mix", "in.0")
    for k in range(1, 4):
        graph.inputs["time"].dispatch(clock_block(start=k * BLOCK))
    assert len(out) == 4  # no block is lost
    for k in range(1, 4):
        np.testing.assert_allclose(out[k], s1[k] + s2[k], atol=1e-6)  # the others, in step



def test_mixer_skips_a_value_of_no_frames():
    """An EmptyValue's value (0, channels) adds nothing: the sum is the others, with their length."""
    a = np.full((5, 2), 0.25, np.float32)
    mixer = MixerNode("m")
    mixer.set_properties({"inputs": 2})
    out = collect(mixer.outputs["frames"])
    feed(mixer, 0, np.empty((0, 2), np.float32))
    feed(mixer, 1, a)
    assert out[0].shape == (5, 2)
    np.testing.assert_array_equal(out[0], a)


def test_mixer_skips_the_one_zero_row_zeros_sends_at_activation():
    """Zeros sends one read-only zero row (1, channels) at activation (nonoha-core, dispatch_on_init); the Mixer skips it."""
    row = np.zeros((1, 2), np.float32)
    row.setflags(write=False)
    a = np.full((5, 2), 0.25, np.float32)
    mixer = MixerNode("m")
    mixer.set_properties({"inputs": 2})
    out = collect(mixer.outputs["frames"])
    feed(mixer, 0, row)
    feed(mixer, 1, a)
    np.testing.assert_array_equal(out[0], a)
    assert out[0] is not a  # a copy: the value is valid during its dispatch only


def test_mixer_skips_what_an_activated_zeros_node_sends():
    """A real Zeros node, activated (nonoha-core dispatch_on_init), feeds the Mixer its one zero row: skipped."""
    zeros = ZerosNode("z")
    zeros.set_properties({"value_type": "f32[2]"})
    got = collect(zeros.outputs["zeros"])
    zeros._do_activate()  # pyright: ignore[reportPrivateUsage] -- the engine's activation step, as core's own tests do
    assert len(got) == 1 and got[0].shape == (1, 2) and not got[0].any() and not got[0].flags.writeable
    a = np.full((5, 2), 0.25, np.float32)
    mixer = MixerNode("m")
    mixer.set_properties({"inputs": 2})
    out = collect(mixer.outputs["frames"])
    feed(mixer, 0, got[0])
    feed(mixer, 1, a)
    np.testing.assert_array_equal(out[0], a)
    feed(mixer, 0, got[0])
    feed(mixer, 1, got[0])
    assert out[1].shape == (1, 2) and not out[1].any()  # all quiet: the zeros pass on


def test_mixer_with_empty_and_zeros_only_sends_the_zeros_with_frames():
    """All quiet, one of them empty: the Mixer sends the zeros that have the block's frames, not the empty value."""
    mixer = MixerNode("m")
    mixer.set_properties({"inputs": 3})
    out = collect(mixer.outputs["frames"])
    feed(mixer, 0, np.empty((0, 2), np.float32))
    feed(mixer, 1, np.zeros((1, 2), np.float32))
    feed(mixer, 2, silence(BLOCK, 2))
    assert len(out) == 1 and out[0].shape == (BLOCK, 2) and not out[0].any()


def _swap_in_empty_value(graph, source: str, slot: int):
    """Take a source out while it plays: connect an EmptyValue to its value first, then remove its edge."""
    empty = EmptyValueNode("empty")
    empty.set_properties({"value_type": "f32[1]"})
    graph.add_node(empty)
    graph.disconnect_nodes(source, "frames", "mix", f"in.{slot}")
    graph.connect_nodes("empty", "value", "mix", f"in.{slot}")


def test_empty_value_in_place_of_a_source_keeps_the_mixer_firing_in_step():
    """The EmptyValue sends once; its slot has no flag, so the Mixer fires every block with the others alone."""
    graph, mixer = _graph_with_sources(3)
    out = collect(mixer.outputs["frames"])
    s1, s2 = collect(graph.nodes["s1"].outputs["frames"]), collect(graph.nodes["s2"].outputs["frames"])
    graph.inputs["time"].dispatch(clock_block())
    _swap_in_empty_value(graph, "s0", 0)
    for k in range(1, 5):
        graph.inputs["time"].dispatch(clock_block(start=k * BLOCK))
    assert len(out) == 5  # no block is lost, none is doubled
    for k in range(1, 5):
        assert out[k].shape == (BLOCK, 1)
        np.testing.assert_allclose(out[k], s1[k] + s2[k], atol=1e-6)


def test_a_source_put_back_after_an_empty_value_is_in_step():
    """Putting the source back: its next block is added with the others' block of the same time."""
    graph, mixer = _graph_with_sources(3)
    out = collect(mixer.outputs["frames"])
    srcs = [collect(graph.nodes[f"s{i}"].outputs["frames"]) for i in range(3)]
    graph.inputs["time"].dispatch(clock_block())
    _swap_in_empty_value(graph, "s0", 0)
    graph.inputs["time"].dispatch(clock_block(start=BLOCK))
    graph.disconnect_nodes("empty", "value", "mix", "in.0")
    graph.connect_nodes("s0", "frames", "mix", "in.0")
    for k in range(2, 5):
        graph.inputs["time"].dispatch(clock_block(start=k * BLOCK))
    assert len(out) == 5  # the reconnect fills in.0 (no flag) and fires nothing; one sum per block
    for k in range(2, 5):
        np.testing.assert_allclose(out[k], srcs[0][k] + srcs[1][k] + srcs[2][k], atol=1e-6)

# --- Envelope -------------------------------------------------------------------------

def test_envelope_adsr_shape():
    env = EnvelopeNode("e")
    env.set_properties({"attack": 0.01, "decay": 0.02, "sustain": 0.5, "release": 0.05})
    out = collect(env.outputs["frames"])
    ones = np.ones((BLOCK, 1), np.float32)

    env.inputs["frames"].dispatch([ones])
    assert np.max(out[0]) == 0  # gate closed: silence

    env.inputs["gate"].dispatch([np.array([1.0], np.float32)])
    env.inputs["frames"].dispatch([ones])
    y = out[1][:, 0]
    peak_at = int(np.argmax(y))
    assert y[peak_at] == pytest.approx(1.0) and peak_at == pytest.approx(0.01 * SR, abs=2)
    assert y[-1] == pytest.approx(0.5)  # reached sustain

    env.inputs["gate"].dispatch([np.array([0.0], np.float32)])
    env.inputs["frames"].dispatch([ones])
    y = out[2][:, 0]
    assert y[0] < 0.5 and y[-1] == 0.0


# --- PolyVoice / Reverb ------------------------------------------------------------------

def test_polyvoice_plays_decays_and_steals():
    pv = PolyVoiceNode("v")
    pv.set_properties({"decay": 0.2, "max_voices": 2})
    out, active = collect(pv.outputs["frames"]), collect(pv.outputs["active"])
    notes = np.array([[[440, 1, -1], [660, 1, 1], [880, 1, 0]]], np.float32)
    pv.inputs["notes"].dispatch([notes])
    pv.inputs["time"].dispatch(clock_block())
    assert int(active[0][0]) == 2  # third note stole the oldest
    first = out[0]
    assert first.shape == (BLOCK, 2) and np.max(np.abs(first)) > 0.01

    for _ in range(40):  # 2 s of blocks: well past 6 x decay
        pv.inputs["time"].dispatch(clock_block())
    assert int(active[-1][0]) == 0
    assert np.max(np.abs(out[-1])) == 0


def test_reverb_tail_and_dry_passthrough():
    rv = ReverbNode("r")
    out = collect(rv.outputs["frames"])
    impulse = np.zeros((BLOCK, 2), np.float32)
    impulse[0] = 1.0
    rv.inputs["frames"].dispatch([impulse])
    rv.inputs["frames"].dispatch([np.zeros((BLOCK, 2), np.float32)])
    assert np.sqrt(np.mean(out[1] ** 2)) > 1e-4  # tail continues after the impulse

    dry = ReverbNode("d")
    dry.set_properties({"mix": 0.0})
    out = collect(dry.outputs["frames"])
    x = np.random.default_rng(0).standard_normal((BLOCK, 2)).astype(np.float32)
    dry.inputs["frames"].dispatch([x])
    np.testing.assert_allclose(out[0], x, atol=1e-6)


# --- block algorithms match the plain per-sample definitions --------------------------------


def _polyvoice_reference(pv: PolyVoiceNode, n: int) -> np.ndarray:
    """The modal voice formula, evaluated directly (sin and exp per sample).

    Active voices, plus the stolen ones fading out linearly over the samples they have left.
    """
    k = np.arange(n)[None, :]
    freq = np.concatenate([pv._freq, pv._rel_freq])
    age = np.concatenate([pv._age, pv._rel_age])
    t = (age[:, None] + k) / SR
    voice = np.zeros_like(t)
    for ratio, weight, tau in zip(pv._ratios, pv._weights, pv._tau):
        freqs = freq * ratio
        partial = np.sin(2 * np.pi * freqs[:, None] * t) * np.exp(-t / tau)
        voice += partial * (weight * (freqs < pv._nyquist_guard))[:, None]
    voice *= 1 - np.exp(-t / 0.003)
    gain = np.ones_like(t)
    gain[len(pv._freq):] = np.clip((pv._rel_left[:, None] - k) / pv._fade, 0, 1)
    voice *= gain * (np.concatenate([pv._vel, pv._rel_vel]) * pv._gain)[:, None]
    theta = (np.concatenate([pv._pan, pv._rel_pan]) + 1) * np.pi / 4
    return voice.T @ np.stack([np.cos(theta), np.sin(theta)], axis=1)


@pytest.mark.parametrize("voice", ["pluck", "bell", "chime"])
def test_polyvoice_matches_the_direct_formula(voice):
    pv = PolyVoiceNode("v")
    pv.set_properties({"voice": voice, "decay": 1.5, "max_voices": 12})
    out = collect(pv.outputs["frames"])
    rng = np.random.default_rng(7)
    stolen = False
    for block in range(24):
        if block % 3 == 0:  # new notes, some above the Nyquist guard for the upper partials
            notes = [[rng.uniform(80, 12000), rng.uniform(0.2, 1), rng.uniform(-1, 1)] for _ in range(3)]
            pv.inputs["notes"].dispatch([np.array([notes], np.float32)])
        n = (BLOCK, 1000, 4410, 37)[block % 4]
        pv._start_pending()
        stolen = stolen or len(pv._rel_freq) > 0
        expected = _polyvoice_reference(pv, n) if len(pv._freq) + len(pv._rel_freq) else np.zeros((n, 2))
        pv.inputs["time"].dispatch(clock_block(n))
        np.testing.assert_allclose(out[-1], expected, atol=2e-6)
    assert stolen, "the test should steal sounding voices"


def test_polyvoice_fades_a_stolen_voice_instead_of_cutting_it():
    def play(notes_by_block, blocks):
        pv = PolyVoiceNode("v")
        pv.set_properties({"voice": "pluck", "decay": 2.0, "max_voices": 1})
        out = collect(pv.outputs["frames"])
        for b in range(blocks):
            if b in notes_by_block:
                pv.inputs["notes"].dispatch([np.array([notes_by_block[b]], np.float32)])
            pv.inputs["time"].dispatch(clock_block())
        return np.concatenate(out)[:, 0]

    first, second = [[317.0, 1.0, 0.0]], [[523.25, 1.0, 0.0]]  # 317 Hz is mid-swing at the steal
    stolen = play({0: first, 3: second}, 5)  # the second note steals the first, still loud
    alone = play({0: first}, 5)
    newcomer = play({3: second}, 5)
    at = 3 * BLOCK
    fade = round(0.01 * SR)
    # No step: the stolen voice goes on where it was, the new one starts from silence
    assert stolen[at] == pytest.approx(alone[at] + newcomer[at], abs=1e-6)
    assert abs(alone[at]) > 0.01
    # It is gone after the fade: only the new voice is left
    np.testing.assert_allclose(stolen[at + fade:], newcomer[at + fade:], atol=1e-6)
    # In between, the stolen voice is itself times a linear ramp from 1 to 0
    k = np.arange(fade + 50)
    ramp = np.clip((fade - k) / fade, 0, 1)
    np.testing.assert_allclose((stolen - newcomer)[at : at + fade + 50], alone[at : at + fade + 50] * ramp, atol=1e-6)


def _filter_reference(mode, cutoff, q, x, zi):
    """ModFilter as sub-blocks of 128 samples, coefficients at each middle sample."""
    from scipy.signal import lfilter

    out = np.empty_like(x, dtype=np.float64)
    for start in range(0, len(x), 128):
        end = min(len(x), start + 128)
        mid = (start + end - 1) >> 1
        w0 = 2 * np.pi * min(max(cutoff[mid], 20.0), SR * 0.45) / SR
        cw, sw = np.cos(w0), np.sin(w0)
        alpha = sw / (2 * max(0.1, q[mid]))
        b = {"lowpass": [(1 - cw) / 2, 1 - cw, (1 - cw) / 2],
             "highpass": [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2],
             "bandpass": [alpha, 0.0, -alpha]}[mode]
        a0 = 1 + alpha
        out[start:end], zi = lfilter(np.array(b) / a0, [1.0, -2 * cw / a0, (1 - alpha) / a0], x[start:end], axis=0, zi=zi)
    return out, zi


@pytest.mark.parametrize("mode", ["lowpass", "highpass", "bandpass"])
def test_filter_matches_the_sub_block_definition_gliding_and_steady(mode):
    filt = ModFilterNode("f")
    filt.set_properties({"mode": mode, "cutoff": 900.0, "q": 2.0, "glide": 0.05, "channels": 2})
    out = collect(filt.outputs["frames"])
    rng = np.random.default_rng(5)
    zi = np.zeros((2, 2))
    for block in range(12):
        if block in (0, 6):  # glide to a new cutoff and q, then hold
            filt.inputs["cutoff"].dispatch([np.array([rng.uniform(100, 8000)], np.float32)])
            filt.inputs["q"].dispatch([np.array([rng.uniform(0.5, 8)], np.float32)])
        x = rng.standard_normal((BLOCK, 2)).astype(np.float32)
        cut0, cut_t, q0, q_t = filt._cutoff.current, filt._cutoff.target, filt._q.current, filt._q.target
        filt.inputs["frames"].dispatch([x])
        ramp = lambda c0, c1: np.minimum((np.arange(1, BLOCK + 1)) / (0.05 * SR), 1.0) * (c1 - c0) + c0
        expected, zi = _filter_reference(mode, ramp(cut0, cut_t), ramp(q0, q_t), x, zi)
        assert out[-1].dtype == np.float32
        np.testing.assert_allclose(out[-1], expected, rtol=1e-4, atol=1e-4)


def _freeverb_reference(x: np.ndarray, sr: int, room_size: float, damping: float) -> np.ndarray:
    """Per-sample Freeverb: the wet signal of each channel (before width/mix)."""
    from audio_nodes.dsp import reverb

    scale = sr / 44100.0
    spread = max(1, round(reverb._STEREO_SPREAD * scale))
    feedback = room_size * 0.28 + 0.7
    damp = damping * 0.4
    mono = (x[:, 0].astype(np.float64) + x[:, 1]) * reverb._INPUT_GAIN
    wet = []
    for offset in (0, spread):
        combs = [[np.zeros(max(1, round(d * scale)) + offset), 0, 0.0] for d in reverb._COMB_DELAYS]
        aps = [[np.zeros(max(1, round(d * scale)) + offset), 0] for d in reverb._ALLPASS_DELAYS]
        y = np.zeros(len(mono))
        for k, sample in enumerate(mono):
            acc = 0.0
            for comb in combs:
                buf, i, store = comb
                out = buf[i]
                store = out * (1 - damp) + store * damp
                buf[i] = sample + store * feedback
                comb[1], comb[2] = (i + 1) % len(buf), store
                acc += out
            for ap in aps:
                buf, i = ap
                delayed = buf[i]
                buf[i] = acc + delayed * reverb._ALLPASS_FEEDBACK
                ap[1] = (i + 1) % len(buf)
                acc = delayed - acc
            y[k] = acc
        wet.append(y)
    return np.stack(wet, axis=1)


def test_reverb_matches_per_sample_freeverb():
    # A low sample rate shortens the delays, so the rings wrap many times and
    # blocks of odd sizes cross the chunk boundaries.
    sr = 8000
    rv = ReverbNode("r")
    rv.set_properties({"sample_rate": sr, "room_size": 0.7, "damping": 0.6, "mix": 1.0, "width": 1.0})
    out = collect(rv.outputs["frames"])
    x = np.random.default_rng(11).standard_normal((3000, 2)).astype(np.float32)
    pos = 0
    for n in (1000, 37, 203, 1460, 300):
        rv.inputs["frames"].dispatch([x[pos : pos + n]])
        pos += n
    expected = _freeverb_reference(x, sr, 0.7, 0.6)  # width 1, mix 1: out = wet
    np.testing.assert_allclose(np.concatenate(out), expected, rtol=1e-5, atol=1e-6)


# --- performance budget -----------------------------------------------------------------

def test_block_budget_for_a_demo_sized_patch():
    """8 voices + pad + noise + filter + reverb must render a 50 ms block fast."""
    clock = AudioClockNode("c")
    pad, noise = OscillatorNode("pad"), NoiseNode("n")
    filt, pan, mixer = ModFilterNode("f"), PannerNode("p"), MixerNode("m")
    pv, rv, clip = PolyVoiceNode("v"), ReverbNode("r"), SoftClipNode("s")
    mixer.set_properties({"inputs": 3})
    pv.set_properties({"max_voices": 8, "decay": 3.0})

    pad_st = PannerNode("pp")
    clock.outputs["time"].subscribe(1, pad.inputs["time"].dispatch)
    clock.outputs["time"].subscribe(2, noise.inputs["time"].dispatch)
    clock.outputs["time"].subscribe(3, pv.inputs["time"].dispatch)
    pad.outputs["frames"].subscribe(4, pad_st.inputs["frames"].dispatch)
    noise.outputs["frames"].subscribe(5, filt.inputs["frames"].dispatch)
    filt.outputs["frames"].subscribe(6, pan.inputs["frames"].dispatch)
    pad_st.outputs["frames"].subscribe(7, lambda v: mixer.inputs["in"].receive_value_with_index(0, v))
    pan.outputs["frames"].subscribe(8, lambda v: mixer.inputs["in"].receive_value_with_index(1, v))
    pv.outputs["frames"].subscribe(9, lambda v: mixer.inputs["in"].receive_value_with_index(2, v))
    mixer.outputs["frames"].subscribe(10, rv.inputs["frames"].dispatch)
    rv.outputs["frames"].subscribe(11, clip.inputs["frames"].dispatch)
    final = collect(clip.outputs["frames"])

    clock.set_properties({"prefill_blocks": 1, "blocks_per_demand": 1})
    clock.inputs["start"].dispatch([ANY])
    pv.inputs["notes"].dispatch([np.array([[[220 * (i + 1), 0.8, 0] for i in range(8)]], np.float32)])
    start = time.perf_counter()
    for _ in range(20):
        filt.inputs["cutoff"].dispatch([np.array([np.random.uniform(200, 4000)], np.float32)])
        clock.inputs["demand"].dispatch([ANY])
    per_block = (time.perf_counter() - start) / 20
    assert len(final) == 21 and final[-1].shape == (BLOCK, 2)
    assert per_block < 0.025, f"{per_block * 1000:.1f} ms per 50 ms block"


def test_mod_filter_sends_the_shared_zeros_once_quiet_and_its_state_has_died_out():
    from audio_nodes.dsp._common import silence

    filt = ModFilterNode("f")
    filt.set_properties({"cutoff": 30.0, "glide": 0.0, "channels": 2})
    out = collect(filt.outputs["frames"])
    filt.inputs["frames"].dispatch([silence(BLOCK, 2)])
    assert out[-1].strides[0] == 0 and out[-1].shape == (BLOCK, 2) and not out[-1].any()
    hit = np.zeros((BLOCK, 2), np.float32)
    hit[0] = 1.0
    filt.inputs["frames"].dispatch([hit])
    first = out[-1].copy()
    filt.inputs["frames"].dispatch([silence(BLOCK, 2)])
    assert out[-1].strides[0] != 0 and np.abs(out[-1]).max() > 0  # the low filter still rings
    for _ in range(4000):
        filt.inputs["frames"].dispatch([silence(BLOCK, 2)])
        if out[-1].strides[0] == 0:
            break
    else:
        raise AssertionError("the filter never went quiet")
    filt.inputs["frames"].dispatch([hit])
    np.testing.assert_allclose(out[-1], first, atol=1e-6)  # as from a fresh start
