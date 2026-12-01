"""Manual actions: buttons of the Manual tab (each also listed in config.yaml)."""

from __future__ import annotations

from typing import Dict

from core import AppContext
from devices import Device

try:
    from . import lens_cell as cell
except ImportError:  # pragma: no cover - depends on how the workspace is loaded
    import lens_cell as cell


def inspect_once(devices: Dict[str, Device], context: AppContext | None = None):
    """Log what beam_analysis sees on the next frame."""
    vision = devices[cell.VISION]
    with cell.step(context, "Inspect"):
        result = vision.analyze_once(timeout=5.0)
    d = result["data"]
    if d.get("found"):
        vision.logger.info(
            f"Inspect: beam at ({d.get('x_um', 0):.0f}, {d.get('y_um', 0):.0f}) um, diameter "
            f"{d.get('diameter_um', 0):.0f} um, ellipticity {d.get('ellipticity', 0):.2f}"
            f"{', CLIPPED' if d.get('clipped') else ''}{', SATURATED' if d.get('saturated') else ''}"
            f" (SNR {d.get('detect_snr')}, {result['analysis_ms']} ms).")
    else:
        vision.logger.info(f"Inspect: no beam ({d.get('status')}, SNR {d.get('detect_snr')}).")
    return result


def pick_up(devices: Dict[str, Device], context: AppContext | None = None):
    """Take the lens from next_slot into the gripper."""
    slot = int(context.get_variable("next_slot", 1)) if context is not None else 1
    with cell.step(context, "Pick lens"):
        cell.pick(devices, context, slot)


def drop_off(devices: Dict[str, Device], context: AppContext | None = None):
    """Put the held lens back into its slot (held_lens)."""
    with cell.step(context, "Return lens"):
        cell.place(devices, context)


def open_gripper(devices: Dict[str, Device], context: AppContext | None = None):
    """Open the gripper where the robot is (no robot move); held_lens -> 0."""
    with cell.step(context, "Open gripper"):
        held = cell.held_lens(context)
        devices[cell.GRIPPER].release()
        if context is not None:
            context.set_variable("held_lens", 0)
        if held:
            devices[cell.ROBOT].logger.warning(
                f"Open gripper: the lens from slot {held} was released where the robot is, "
                f"not in its slot; held_lens is now 0.")
        cell.gripper_wait(context, "gripper_open_wait_s")


def close_gripper(devices: Dict[str, Device], context: AppContext | None = None):
    """Close the gripper where the robot is (no robot move). held_lens -> next_slot
    (the slot the lens is taken to come from, so Drop off returns it there),
    unless a lens is already recorded as held."""
    with cell.step(context, "Close gripper"):
        devices[cell.GRIPPER].grip()
        if context is not None and not cell.held_lens(context):
            slot = int(context.get_variable("next_slot", 1))
            context.set_variable("held_lens", slot)
            devices[cell.ROBOT].logger.info(
                f"Close gripper: held_lens = {slot} (next_slot). If the gripper is empty, "
                f"use Open gripper to set it back to 0.")
        cell.gripper_wait(context, "gripper_close_wait_s")


def align_once(devices: Dict[str, Device], context: AppContext | None = None):
    """Held lens into the beam, calibrate, align n_targets targets. The lens stays held."""
    with cell.step(context, "Move to beam"):
        cell.go_to_beam(devices, context)
    summary = cell.run_alignment(devices, context)
    devices[cell.VISION].logger.info(
        f"Align once: {summary.stopped_because}; moves per target "
        f"{[t.moves for t in summary.targets]}")


def next_target(devices: Dict[str, Device], context: AppContext | None = None):
    """Skip the current target circle."""
    cell.beam_analysis.next_target()


def reset_targets(devices: Dict[str, Device], context: AppContext | None = None):
    """Start the target sequence over."""
    cell.beam_analysis.reset_targets()


def show_targets(devices: Dict[str, Device], context: AppContext | None = None):
    """Show the target circles (e.g. to check them) until the next alignment or HOME."""
    cell.beam_analysis.enable_targets(True)


def hide_targets(devices: Dict[str, Device], context: AppContext | None = None):
    cell.beam_analysis.enable_targets(False)


def clear_display(devices: Dict[str, Device], context: AppContext | None = None):
    """Back to the live display (the M drawn after an alignment is held until then)."""
    cell.beam_analysis.clear_trace()


def save_frames(devices: Dict[str, Device], context: AppContext | None = None, n: int = 20):
    """Save the next n camera frames (lossless, active area only) with their
    analysis data, to app_logic/captures/frames_<time>.npz, for tuning the
    beam analysis offline. The robot doesn't move."""
    import json
    import os
    import time as _time

    import numpy as np
    vision = devices[cell.VISION]
    frames, datas = [], []
    with cell.step(context, "Save frames"):
        res = vision.wait_for_result(timeout=5.0)
        for _ in range(n):
            cell.check_abort(context)
            res = vision.wait_for_result(after_seq=res["seq"], timeout=5.0)
            raw = vision.last_raw_image()
            if raw is None:
                continue
            x0, y0, w, h = res["data"]["area_px"]
            frames.append(np.array(raw[y0:y0 + h, x0:x0 + w]))
            datas.append(res["data"])
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, _time.strftime("frames_%Y%m%d_%H%M%S.npz"))
        np.savez_compressed(path, frames=np.stack(frames),
                            data=json.dumps(datas, default=str),
                            params=json.dumps(getattr(vision, "params", {}), default=str))
    vision.logger.info(f"Save frames: {len(frames)} frames saved to {path}")


def get_manual_actions():
    return {
        "inspect_once": inspect_once,
        "pick_up": pick_up,
        "drop_off": drop_off,
        "open_gripper": open_gripper,
        "close_gripper": close_gripper,
        "align_once": align_once,
        "next_target": next_target,
        "reset_targets": reset_targets,
        "show_targets": show_targets,
        "hide_targets": hide_targets,
        "clear_display": clear_display,
        "save_frames": save_frames,
    }
