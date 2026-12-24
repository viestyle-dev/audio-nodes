"""Tests for the Spatializer node (audio_nodes.dsp.spatial)."""

import math

import numpy as np
import pytest

from audio_nodes.dsp.spatial import SpatializerNode

SR = 48000
BLOCK = 2400


def collect(port):
    got = []
    port.subscribe(id(got), lambda v: got.append(v[0]))
    return got


def node(**properties):
    sp = SpatializerNode("s")
    sp.set_properties({"sample_rate": SR, "glide": 0.0, **properties})
    return sp, collect(sp.outputs["frames"]), collect(sp.outputs["send"])


def run(sp, x, blocks=4):
    for _ in range(blocks):
        sp.inputs["frames"].dispatch([x])


def db(a, b):
    return 20 * math.log10(a / b)


def test_reference_distance_and_centre_pass_the_mid_signal():
    sp, out, send = node()
    run(sp, np.full((BLOCK, 2), 0.5, np.float32))
    np.testing.assert_allclose(out[-1][-1], [0.5, 0.5], rtol=1e-4)
    np.testing.assert_allclose(send[-1][-1], [0.5], rtol=1e-6)


@pytest.mark.parametrize("distance", [2.5, 10.0, 20.0])
def test_direct_and_send_levels_follow_the_distance_ratio(distance):
    sp, out, send = node(distance=distance)
    run(sp, np.full((BLOCK, 2), 0.5, np.float32), blocks=8)
    k = 5.0 / distance
    assert db(out[-1][-1][0], 0.5) == pytest.approx(20 * math.log10(k**0.85), abs=0.01)
    assert db(send[-1][-1][0], 0.5) == pytest.approx(20 * math.log10(k**0.28), abs=0.01)


def test_distance_is_kept_within_its_range():
    near, out_near, _ = node(distance=0.2)
    edge, out_edge, _ = node(distance=1.0)
    x = np.full((BLOCK, 2), 0.5, np.float32)
    run(near, x, blocks=8)
    run(edge, x, blocks=8)
    np.testing.assert_allclose(out_near[-1][-1], out_edge[-1][-1], rtol=1e-6)


@pytest.mark.parametrize("azimuth", [-1.0, -0.4, 0.7])
def test_azimuth_is_an_equal_power_pan_of_the_mid_signal(azimuth):
    sp, out, _ = node(azimuth=azimuth)
    run(sp, np.full((BLOCK, 2), 0.5, np.float32), blocks=8)
    a = (azimuth * 0.92 + 1) * math.pi / 4
    np.testing.assert_allclose(out[-1][-1], [0.5 * math.cos(a) * math.sqrt(2), 0.5 * math.sin(a) * math.sqrt(2)], rtol=1e-3)


def test_far_sources_lose_high_frequencies():
    rng = np.random.default_rng(1)
    x = rng.uniform(-0.5, 0.5, (BLOCK, 2)).astype(np.float32)
    x[:, 1] = x[:, 0]
    ratios = []
    for distance in (5.0, 24.0):
        sp, out, _ = node(distance=distance)
        run(sp, x, blocks=8)
        y = np.concatenate(out)[:, 0].astype(np.float64)
        spec = np.abs(np.fft.rfft(y)) ** 2
        freqs = np.fft.rfftfreq(len(y), 1 / SR)
        ratios.append(spec[freqs > 8000].sum() / spec[(freqs > 200) & (freqs < 1000)].sum())
    assert ratios[1] < ratios[0] * 0.5
    assert SpatializerNode("s").cutoff_at(5.0 / 24.0) == pytest.approx(19000 * (5 / 24) ** 0.75)


def test_width_scales_the_side_signal():
    sp, out, _ = node(width=0.5)
    x = np.zeros((BLOCK, 2), np.float32)
    x[:, 0], x[:, 1] = 0.5, -0.5  # pure side
    run(sp, x, blocks=8)
    np.testing.assert_allclose(out[-1][-1], [0.25, -0.25], rtol=1e-3)


def test_a_distance_change_glides_without_a_step():
    sp, out, _ = node(glide=0.05)
    x = np.full((BLOCK, 2), 0.5, np.float32)
    run(sp, x, blocks=4)
    sp.inputs["distance"].dispatch([np.array([20.0], np.float32)])
    run(sp, x, blocks=1)
    y = out[-1][:, 0]
    assert np.max(np.abs(np.diff(y))) < 0.01
    assert y[-1] == pytest.approx(0.5 * (5 / 20) ** 0.85, rel=0.02)
