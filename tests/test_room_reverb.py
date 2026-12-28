"""Tests for the partitioned convolver and the RoomReverb node."""

import math
import time

import numpy as np
import pytest
from scipy.signal import butter, fftconvolve, lfilter, sosfilt

from audio_nodes.dsp.convolution import PartitionedConvolver
from audio_nodes.dsp.room import BANDS, RoomReverbNode, _svf, room_impulse

SR = 48000
OFFICE = {"rt60": (0.5, 0.42, 0.36, 0.26), "early": 0.9, "late": 0.42, "size": (13.0, 8.0, 2.7)}


@pytest.mark.parametrize("blocks", [[2400] * 5, [100, 1024, 1, 2047, 3000, 7]])
def test_convolver_matches_linear_convolution_for_any_block_lengths(blocks):
    rng = np.random.default_rng(1)
    ir = rng.standard_normal((5000, 2))
    x = rng.standard_normal(sum(blocks))
    conv = PartitionedConvolver(ir, partition=256)
    out = []
    pos = 0
    for n in blocks:
        out.append(conv.process(x[pos : pos + n]))
        pos += n
    got = np.concatenate(out)
    want = np.stack([fftconvolve(x, ir[:, c])[: len(x)] for c in range(2)], axis=1)
    np.testing.assert_allclose(got, want, atol=1e-9)


def test_convolver_with_long_partitions_and_many_of_them_matches_linear_convolution():
    """2048-sample partitions under 50 ms blocks, a 1.5 s response (36 partitions): the tail summed over the delay line."""
    rng = np.random.default_rng(2)
    ir = rng.standard_normal((72000, 2)) * np.exp(-np.arange(72000) / 15000.0)[:, None]
    x = rng.standard_normal(2400 * 40)
    conv = PartitionedConvolver(ir, partition=2048)
    got = np.concatenate([conv.process(x[i : i + 2400]) for i in range(0, len(x), 2400)])
    want = np.stack([fftconvolve(x, ir[:, c])[: len(x)] for c in range(2)], axis=1)
    np.testing.assert_allclose(got, want, atol=1e-9 * np.abs(want).max())


def test_convolver_adds_no_latency():
    ir = np.zeros((300, 1))
    ir[0, 0] = 1.0
    conv = PartitionedConvolver(ir, partition=128)
    x = np.arange(1.0, 51.0)
    np.testing.assert_allclose(conv.process(x)[:, 0], x, atol=1e-12)


def test_svf_coefficients_match_the_per_sample_tpt_filter():
    """The biquads equal the TPT state-variable filter run one sample at a time."""
    w = np.random.default_rng(2).uniform(-1, 1, 2000)
    for f in (350.0, 5000.0):
        g = math.tan(math.pi * f / SR)
        k = 1 / 0.6
        a1 = 1 / (1 + g * (g + k))
        a2, a3 = g * a1, g * g * a1
        x1 = x2 = 0.0
        lp, hp = [], []
        for x in w:
            v3 = x - x2
            v1 = a1 * x1 + a2 * v3
            v2 = x2 + a2 * x1 + a3 * v3
            x1, x2 = 2 * v1 - x1, 2 * v2 - x2
            lp.append(v2)
            hp.append(x - k * v1 - v2)
        np.testing.assert_allclose(lfilter(*_svf(SR, f, highpass=False), w), lp, atol=1e-9)
        np.testing.assert_allclose(lfilter(*_svf(SR, f, highpass=True), w), hp, atol=1e-9)


def band_decay_seconds(ir: np.ndarray, lo: float, hi: float) -> float:
    """RT60 from the Schroeder curve between -5 and -25 dB (T20 x 3), inside the band's middle octave."""
    centre = math.sqrt(lo * hi)
    sos = butter(4, [centre / math.sqrt(2), centre * math.sqrt(2)], "bandpass", fs=SR, output="sos")
    y = np.asarray(sosfilt(sos, ir), dtype=np.float64)
    energy = np.cumsum((y**2)[::-1])[::-1]
    curve = 10 * np.log10(energy / energy[0])
    t5 = np.argmax(curve <= -5) / SR
    t25 = np.argmax(curve <= -25) / SR
    return (t25 - t5) * 3


def tail(rt60):
    return room_impulse(SR, 7, rt60=rt60, early=0.0, late=0.42, size=OFFICE["size"])[:, 0]


@pytest.mark.parametrize("band", range(4))
def test_equal_rt60_gives_that_decay_in_every_band(band):
    assert band_decay_seconds(tail((0.6, 0.6, 0.6, 0.6)), *BANDS[band]) == pytest.approx(0.6, rel=0.1)


@pytest.mark.parametrize("band", range(4))
def test_a_band_rt60_lengthens_its_own_band_most(band):
    """The bands overlap (Q 0.6 filters), so one band's RT60 also reaches its neighbours, but less."""
    base = (0.4, 0.4, 0.4, 0.4)
    longer = tuple(0.8 if i == band else 0.4 for i in range(4))
    gain = [band_decay_seconds(tail(longer), *BANDS[i]) / band_decay_seconds(tail(base), *BANDS[i]) for i in range(4)]
    assert int(np.argmax(gain)) == band
    assert gain[band] > 1.5


def test_impulse_is_stereo_long_enough_and_seeded():
    a = room_impulse(SR, 7, **OFFICE)
    assert a.shape == (math.ceil(SR * 1.6), 2)
    np.testing.assert_array_equal(a, room_impulse(SR, 7, **OFFICE))
    assert not np.array_equal(a, room_impulse(SR, 8, **OFFICE))
    assert not np.allclose(a[:, 0], a[:, 1])
    hall = room_impulse(SR, 7, rt60=(2.3, 2.2, 1.7, 0.9), early=1.3, late=0.95, size=(24.0, 15.0, 8.0))
    assert len(hall) == math.ceil(SR * 2.3 * 1.2)


def test_indoor_early_reflections_start_after_20_samples_and_end_by_90_ms():
    ir = room_impulse(SR, 7, rt60=OFFICE["rt60"], early=1.0, late=0.0, size=OFFICE["size"])
    nz = np.nonzero(np.any(ir != 0, axis=1))[0]
    assert nz[0] >= 20
    assert nz[-1] <= SR * 0.09 + 16


def test_outdoor_has_no_box_reflections_but_has_echoes():
    ir = room_impulse(SR, 7, rt60=(1.1, 1.3, 0.95, 0.5), early=1.0, late=0.0, size=None)
    nz = np.nonzero(np.any(ir != 0, axis=1))[0]
    assert nz[0] >= int(0.012 * SR) - 20
    assert nz[-1] <= int(0.232 * SR) + 41


def test_node_outputs_the_impulse_response_for_a_click():
    node = RoomReverbNode("r")
    node.set_properties({"sample_rate": SR, "partition": 512})
    got = []
    node.outputs["frames"].subscribe(id(got), lambda v: got.append(v[0]))
    click = np.zeros((2400, 1), np.float32)
    click[0, 0] = 1.0
    node.inputs["frames"].dispatch([click])
    for _ in range(9):
        node.inputs["frames"].dispatch([np.zeros((2400, 1), np.float32)])
    out = np.concatenate(got)
    assert out.shape == (24000, 2) and out.dtype == np.float32
    np.testing.assert_allclose(out, node.impulse()[:24000], atol=1e-6)


def test_node_rebuilds_the_impulse_when_properties_change():
    node = RoomReverbNode("r")
    node.set_properties({"sample_rate": SR})
    short = len(node.impulse())
    node.set_properties({"rt60_low": 2.5})
    assert len(node.impulse()) == math.ceil(SR * 2.5 * 1.2) > short
    node.set_properties({"outdoor": True})
    assert node.properties["outdoor"] is True


def test_a_50_ms_block_takes_under_10_percent_of_real_time():
    node = RoomReverbNode("r")
    node.set_properties({"sample_rate": SR})
    x = np.random.default_rng(3).standard_normal((2400, 1)).astype(np.float32)
    times = []
    for _ in range(40):
        t = time.perf_counter()
        node.inputs["frames"].dispatch([x])
        times.append(time.perf_counter() - t)
    assert float(np.median(times)) < 0.005


def test_convolver_skips_zeros_only_once_its_tail_has_died_out():
    """skip() refuses while the tail rings, then takes zeros; the output is the linear convolution throughout."""
    rng = np.random.default_rng(3)
    ir = rng.standard_normal((1000, 2))
    blocks = [300, 0, 700, 2400, 2400, 2400, 1, 999, 300, 2400]
    x = np.zeros(sum(blocks))
    x[:300] = rng.standard_normal(300)
    x[-10] = 1.0  # sound again after the skipped zeros
    conv = PartitionedConvolver(ir, partition=256)
    out, skipped, pos = [], [], 0
    for n in blocks:
        part = x[pos : pos + n]
        if n and not part.any() and conv.skip(n):
            out.append(np.zeros((n, 2)))
            skipped.append(pos)
        else:
            out.append(conv.process(part))
        pos += n
    want = np.stack([fftconvolve(x, ir[:, c])[: len(x)] for c in range(2)], axis=1)
    np.testing.assert_allclose(np.concatenate(out), want, atol=1e-9)
    assert skipped and skipped[0] >= 300 + (4 + 2) * 256 - 256  # not before the tail of 1000 samples has passed
    assert not conv.settled


def _reverb_out(node: RoomReverbNode, x: np.ndarray) -> np.ndarray:
    got: list[np.ndarray] = []
    node.outputs["frames"].subscribe(1, lambda v: got.append(v[0]))  # the same key replaces the last one
    node.inputs["frames"].dispatch([x])
    return got[0]


def test_room_reverb_sends_the_shared_zeros_when_quiet_and_its_tail_is_gone():
    from audio_nodes.dsp._common import silence

    node = RoomReverbNode("r")
    node.set_properties({"partition": 256})
    hit = np.zeros((2400, 1), np.float32)
    hit[0] = 1.0
    first = _reverb_out(node, hit)
    assert np.abs(first).max() > 0
    ringing = _reverb_out(node, silence(2400, 1))
    assert ringing.strides[0] != 0 and np.abs(ringing).max() > 0  # the tail still rings
    outs = [_reverb_out(node, silence(2400, 1)) for _ in range(40)]
    assert outs[-1].strides[0] == 0 and not outs[-1].any() and outs[-1].shape == (2400, 2)
    assert all(not o.any() for o in outs if o.strides[0] == 0)
    again = _reverb_out(node, hit)
    np.testing.assert_allclose(again, first, atol=1e-6)  # it plays again as from a fresh start
