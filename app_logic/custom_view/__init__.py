"""Custom view: the processed feed of the `vision` device (beam, targets), the
lens mount and where the lens is.

Channels for the page:

* ``result``: the vision device's latest result (beam, target);
* ``lens_pose``: the robot's cached pose (source below), with where the lens
  is ("beam", "slot", "moving") and its offset from ``align_pose`` in the tool
  frame (x, y across the beam, z along it), i.e. the axes alignment moves in;
* ``cell_geometry`` / ``lens_calibration`` / ``alignment``: published by task
  code (lens_cell): the poses read from the robot variables, the held lens's
  focus curve, each lens's alignment result. The geometry exists once a task
  has run after INITIALIZE (the robot variables are read by setup_motion).

The CV device already holds the frames, so the videos read its cache
(``vision.video_source(...)``) rather than the camera: the camera keeps a
single reader, and a frame is compressed only once the analysis produced a
new one. The page reads the result from the ``result`` channel and the
running state from the device's Live data (``/api/devices/vision/live``).
"""

import math

#: Device ids in config.yaml.
VISION = "vision"
ROBOT = "robot"
POSE_RATE_HZ = 15          # the page redraws at ~4 Hz; the trail wants a little more
AT_BEAM_XY_MM = 10.0       # lens "at the beam": within this across the beam ...
AT_BEAM_Z_MARGIN_MM = 5.0  # ... and z_limit_mm + this along it
AT_SLOT_MM = 3.0           # lens "at slot k": within this of the slot's up-down line
FPS = 30                   # a ceiling: the feeds change at the analysis rate_hz
JPEG_QUALITY = 75
MAX_WIDTH = 1600           # the page scales the feed to its panel; keep display_width sharp


def setup(hub, devices):
    """Declare the processed feed and the result channel for this workspace.

    The raw feed is left out (its panel is commented out in index.html): add
    ``hub.add_video("raw", vision.video_source("raw"), ...)`` to bring it back.
    """
    vision = devices[VISION]
    hub.add_video("processed", vision.video_source("processed"), fps=FPS, quality=JPEG_QUALITY,
                  max_width=MAX_WIDTH, device=VISION)
    sent = [None]

    def latest_result():
        result = vision.last_result()
        if result is None or result["seq"] == sent[0]:
            return None   # nothing new: record nothing
        sent[0] = result["seq"]
        return result

    hub.add_source("result", latest_result, rate_hz=10, history_s=60, device=VISION)

    robot = devices.get(ROBOT)
    if robot is not None and hasattr(robot, "rt"):
        last_stamp = [None]

        def read_lens_pose():
            # Cached real-time pose (thread-safe, no query sent): see DataHub.add_source.
            pose = robot.rt.GetRtTargetCartPos(include_timestamp=True, synchronous_update=False)
            if pose.timestamp == last_stamp[0]:
                return None                       # no new robot cycle: record nothing
            last_stamp[0] = pose.timestamp
            return lens_location([float(v) for v in pose.data], hub.latest("cell_geometry"))

        hub.add_source("lens_pose", read_lens_pose, rate_hz=POSE_RATE_HZ, history_s=60,
                       device=ROBOT)


def _rotation(rx, ry, rz):
    """Mecademic Euler angles (degrees, mobile XYZ): R = Rx(rx) Ry(ry) Rz(rz)."""
    a, b, c = (math.radians(v) for v in (rx, ry, rz))
    ca, sa, cb, sb, cc, sc = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    return [[cb * cc, -cb * sc, sb],
            [ca * sc + sa * sb * cc, ca * cc - sa * sb * sc, -sa * cb],
            [sa * sc - ca * sb * cc, sa * cc + ca * sb * sc, ca * cb]]


def _segment_distance(p, a, b):
    ab = [bb - aa for aa, bb in zip(a, b)]
    n2 = sum(v * v for v in ab)
    t = 0.0 if n2 == 0 else max(0.0, min(1.0, sum((pp - aa) * v for pp, aa, v in zip(p, a, ab)) / n2))
    return math.dist(p, [aa + t * v for aa, v in zip(a, ab)])


def lens_location(pose, geometry):
    """Where the lens is, from the robot pose (TRF in WRF) and the cell poses.

    ``offset_mm``: pose - align_pose expressed in align_pose's frame, i.e. the
    tool-frame x / y / z alignment moves in (None without the geometry).
    ``where``: "beam" (near align_pose), "slot" (on slot ``slot``'s up-down
    line), "moving", or "unknown" (no geometry yet).
    """
    out = {"pose": [round(v, 3) for v in pose], "offset_mm": None, "where": "unknown", "slot": None}
    if not geometry or not geometry.get("align_pose"):
        return out
    align = geometry["align_pose"]
    R = _rotation(*align[3:6])
    d = [p - a for p, a in zip(pose[:3], align[:3])]
    off = [sum(R[i][j] * d[i] for i in range(3)) for j in range(3)]   # R^T d
    out["offset_mm"] = [round(v, 4) for v in off]
    z_lim = float(geometry.get("z_limit_mm") or 0.0)
    if math.hypot(off[0], off[1]) <= AT_BEAM_XY_MM and abs(off[2]) <= z_lim + AT_BEAM_Z_MARGIN_MM:
        out["where"] = "beam"
        return out
    best = None
    for s in geometry.get("slots") or []:
        dist = _segment_distance(pose[:3], s["up"][:3], s["down"][:3])
        if dist <= AT_SLOT_MM and (best is None or dist < best[0]):
            best = (dist, s["slot"])
    if best is not None:
        out["where"], out["slot"] = "slot", best[1]
    else:
        out["where"] = "moving"
    return out
