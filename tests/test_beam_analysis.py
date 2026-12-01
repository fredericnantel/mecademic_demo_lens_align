"""Edge-fit stability of app_logic/beam_analysis on noisy, dim, soft-edged beams.

Frames are like the rig's: hard disc with a ~6 px soft edge, one side dimmer,
~30 counts above a 3-count background with sigma 3 + shot noise, 8-bit, red.
"""

import os

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from app_logic import beam_analysis as ba  # noqa: E402

PX = 3.45
H, W = 400, 480
PARAMS = {"channel": "red", "pixel_size_um": PX, "detect_snr": 20, "edge_k": 5,
          "display": "none", "targets_enabled": False}


def _frame(rng, cx, cy, d_um):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = d_um / PX / 2
    tilt = 1 + 0.4 * ((xx - cx) - (yy - cy)) * 0.7 / r
    sig = 30.0 * (318 / d_um) ** 2 * np.clip(tilt, 0.2, None) * \
        0.5 * (1 - np.tanh((np.hypot(xx - cx, yy - cy) - r) / 3.0))
    img = 3 + sig + rng.normal(0, 3, sig.shape) + rng.normal(0, 1, sig.shape) * np.sqrt(2 * sig)
    g = np.clip(np.round(img), 0, 255).astype(np.uint8)
    return np.dstack([g, np.full_like(g, 3), np.full_like(g, 5)])


def _run(params, positions, seed=3):
    ba.reset()
    rng = np.random.default_rng(seed)
    out = [ba.analyze(_frame(rng, *p), params).data for p in positions]
    ba.reset()
    return out


@pytest.mark.parametrize("d_um", [318.0, 600.0])
def test_a_still_beam_reports_steadily(d_um):
    still = [(240.0, 200.0, d_um)] * 25
    per_frame = _run({**PARAMS, "smooth_frames": 1}, still)
    averaged = _run(PARAMS, still)
    assert all(d["found"] for d in per_frame + averaged)
    sd = lambda ds, k: float(np.std([d[k] for d in ds[5:]]))   # noqa: E731
    for key in ("x_um", "y_um", "diameter_um"):
        assert sd(averaged, key) < 0.6 * sd(per_frame, key), key
    assert sd(averaged, "diameter_um") < 1.0
    # truth: centre (240, 200) px, diameter d_um
    last = averaged[-1]
    assert abs(last["x_um"] - 240 * PX) < 5 and abs(last["diameter_um"] - d_um) < 10


def test_moves_show_at_once_and_raw_is_per_frame():
    pos = [(240.0, 200.0, 318.0)] * 6 + [(240.0 + 20 / PX, 200.0, 318.0)] + \
          [(240.0 + 20 / PX, 200.0, 330.0)]
    out = _run(PARAMS, pos)
    moved, grown = out[6], out[7]
    assert moved["smoothed_frames"] == 1 and grown["smoothed_frames"] == 1
    assert abs(moved["x_um"] - (240 * PX + 20)) < 3
    assert abs(grown["diameter_um"] - 330) < 5
    assert out[5]["smoothed_frames"] == 5
    assert all(f"raw_{k}" in out[5] for k in ("x_px", "y_px", "diameter_px", "x_um", "y_um",
                                              "diameter_um"))
    assert out[0]["raw_x_um"] == out[0]["x_um"]             # first frame: nothing to average


def test_alignment_reads_the_per_frame_values():
    from app_logic.beam_alignment import ResultReader
    d = {"found": True, "x_um": 1.0, "y_um": 2.0, "diameter_um": 3.0, "clipped": False,
         "raw_x_um": 10.0, "raw_y_um": 20.0, "raw_diameter_um": 30.0}
    m = ResultReader.single(d)
    assert list(m.xy) == [10.0, 20.0] and m.d == 30.0
    m = ResultReader.single({k: v for k, v in d.items() if not k.startswith("raw_")})
    assert list(m.xy) == [1.0, 2.0] and m.d == 3.0


# Real rig frames (red channel, cropped around the beam), Nov 27 2026: a ~270 um
# hard-edged beam with diffraction rings whose fit used to jump by up to 60 um
# (background 1 count higher on one side), and a saturated focused spot in a
# wide glow (fit used to land in the glow).
RIG = os.path.join(os.path.dirname(__file__), "data", "rig_beam_frames.npz")


@pytest.mark.parametrize("name, radius_px", [("f214804", 38.5), ("f215534", 13.5)])
def test_rig_frames_measure_steadily_at_the_half_intensity_edge(name, radius_px):
    frames = np.load(RIG)[name]
    ba.reset()
    params = {**PARAMS, "smooth_frames": 1}
    out = [ba.analyze(np.dstack([f, f, f]), params).data for f in frames]
    ba.reset()
    assert all(d["found"] for d in out)
    dia = np.array([d["diameter_px"] for d in out])
    xs = np.array([d["x_px"] for d in out])
    assert dia.std() < 0.5 and xs.std() < 0.5, (dia, xs)
    # radius at the 50 % crossing of the radial profile (measured on these frames)
    assert abs(dia.mean() / 2 - radius_px) < 1.0, dia.mean() / 2


def test_long_exposure_keeps_the_whole_beam_and_nothing_else():
    """The drawn line must be as wide as the measured beam: dim pixels inside
    the edge ellipse are kept (and shown above the background colour), bright
    noise outside it is not."""
    from types import SimpleNamespace
    ba.reset()
    ba._state["trace"] = "on"
    level = np.zeros((100, 100), np.uint8)
    yy, xx = np.indices(level.shape)
    inside = (xx - 50) ** 2 + (yy - 50) ** 2 <= 20 ** 2
    level[inside] = 200
    level[inside & (xx < 40)] = 10                     # the beam's dim side
    level[5, 5] = 250                                  # noise / hot pixel outside
    r = SimpleNamespace(cx_px=50.0, cy_px=50.0, major_px=40.0, minor_px=40.0, angle_deg=0.0)
    acc = ba._trace_accumulate(level, r, 1, 0.02, 0.3)
    ba.reset()
    assert acc[5, 5] == 0
    assert (acc[inside] >= int(255 * 0.3)).all()       # dim side drawn, not background
    assert acc[~inside].max() == 0 or (acc[~inside] > 0).sum() < 0.02 * inside.sum()
