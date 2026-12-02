"""FRC of precomputed particle halves, independent of alignment pixels."""

import numpy as np
import pytest

from minflux_viewer.analysis import particle_stats as ps
from minflux_viewer.analysis import precision_calculation as pc


def test_half_frc_matches_the_shared_helpers_on_a_single_common_grid():
    rng = np.random.default_rng(31)
    a = rng.normal(0, 13, (4000, 3))
    b = rng.normal(0, 13, (4000, 3))
    out = ps.half_frc(a, b, 101.5, 1.0)
    assert out.image_px == 102 and out.pixel_size_nm <= 1.0
    edges = np.linspace(-50.75, 50.75, 103)
    images = [np.histogram2d(p[:, 1], p[:, 0], bins=(edges, edges))[0] for p in (a, b)]
    curve = pc._radial_frc(*images, *pc._rfft_ring_index(102))
    freq = np.arange(len(curve)) / 101.5
    keep = freq <= 0.8 * freq[-1]
    np.testing.assert_array_equal(out.frc_mean, curve[keep])
    np.testing.assert_array_equal(out.freq_inv_nm, freq[keep])
    q = pc._frc_crossing(freq[keep], pc._smooth_frc(curve[keep]), 1 / 7)
    assert out.resolution_nm == pytest.approx(1 / q)
    swapped = ps.half_frc(b, a, 101.5, 1.0)
    np.testing.assert_array_equal(out.frc_mean, swapped.frc_mean)


def test_no_crossing_and_insufficient_support_are_honest():
    a = np.random.default_rng(8).uniform(-45, 45, (1000, 3))
    out = ps.half_frc(a, a, 100)
    assert np.isnan(out.resolution_nm) and np.isnan(out.crossing_freq)
    assert "No 1/7 crossing" in out.status
    outside = a + [10000, 0, 0]
    for b in (outside, a[:10], np.empty((0, 3)), a * np.nan):
        out = ps.half_frc(a, b, 100)
        assert np.isnan(out.resolution_nm) and "Too few" in out.status
        assert out.freq_inv_nm.size == 0


@pytest.mark.parametrize("box, pixel", [(0, 1), (np.nan, 1), (100, 3), (100, 0), (5000, 1)])
def test_invalid_or_excessive_frc_grid_is_refused(box, pixel):
    with pytest.raises(ValueError):
        ps.half_frc_grid(box, pixel)
