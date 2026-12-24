"""Tests for the Compressor node (audio_nodes.dsp.dynamics)."""

import math

import numpy as np
import pytest

from audio_nodes.dsp.dynamics import CompressorNode, static_gain_db

SR = 48000
BLOCK = 2400


def node(**properties):
    c = CompressorNode("c")
    c.set_properties({"sample_rate": SR, **properties})
    out, red = [], []
    c.outputs["frames"].subscribe(id(out), lambda v: out.append(v[0]))
    c.outputs["reduction"].subscribe(id(red), lambda v: red.append(float(v[0][-1])))
    return c, out, red


def sine(amplitude, seconds=1.0, f=1000.0):
    t = np.arange(int(SR * seconds)) / SR
    s = amplitude * np.sin(2 * math.pi * f * t)
    return np.stack([s, s], axis=1).astype(np.float32)


def run(c, x):
    for i in range(0, len(x), BLOCK):
        c.inputs["frames"].dispatch([x[i : i + BLOCK]])


def peak_db(x):
    return 20 * math.log10(float(np.max(np.abs(x))))


def test_static_curve_hard_and_soft_knee():
    levels = np.array([-20.0, -6.0, 0.0])
    np.testing.assert_allclose(static_gain_db(levels, -6.0, 20.0, 0.0), [0.0, 0.0, -5.7])
    soft = static_gain_db(np.array([-7.0, -6.0, -5.0, -4.0]), -6.0, 20.0, 2.0)
    assert soft[0] == 0.0
    assert soft[1] == pytest.approx(-0.95 / 4)
    assert soft[2] == pytest.approx(-0.95, rel=1e-9)
    assert soft[3] == pytest.approx(-1.9)


def test_signal_below_the_threshold_passes_unchanged():
    c, out, red = node(threshold=-6.0)
    x = sine(0.25)
    run(c, x)
    np.testing.assert_allclose(np.concatenate(out), x, atol=1e-7)
    assert red[-1] == 0.0


def test_loud_signal_is_held_near_the_threshold():
    c, out, red = node(threshold=-6.0, ratio=20.0, knee=0.0, attack=0.001, release=0.1)
    run(c, sine(1.0, seconds=2.0))
    settled = np.concatenate(out)[SR:]
    assert peak_db(settled) == pytest.approx(-5.7, abs=0.3)
    assert red[-1] < -5.0


def test_channels_are_linked():
    c, out, _ = node(threshold=-12.0, knee=0.0)
    x = sine(1.0)
    x[:, 1] *= 0.1
    run(c, x)
    y = np.concatenate(out)[SR // 2 :]
    np.testing.assert_allclose(y[:, 1], y[:, 0] * 0.1, atol=1e-6)


def test_release_recovers_and_makeup_adds_gain():
    c, _, red = node(threshold=-6.0, knee=0.0, release=0.05)
    run(c, sine(1.0, seconds=0.5))
    assert red[-1] < -5.0
    run(c, sine(0.1, seconds=0.5))
    assert red[-1] > -0.01
    c2, out2, _ = node(makeup=6.0)
    run(c2, sine(0.1, seconds=0.1))
    assert peak_db(np.concatenate(out2)) == pytest.approx(20 * math.log10(0.1) + 6.0, abs=0.01)


def test_channels_property_changes_the_ports():
    c, _, _ = node(channels=1)
    got = []
    c.outputs["frames"].subscribe(id(got), lambda v: got.append(v[0]))
    c.inputs["frames"].dispatch([np.full((10, 1), 0.1, np.float32)])
    assert got[0].shape == (10, 1)
