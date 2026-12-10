"""HOME task: park the robot above the lens holder.

Runs on demand from the Control tab, and at the start and end of every PROD
run. It does NOT return a lens still in the gripper (e.g. after an ABORT): it
parks with it and warns; use the "Drop off" manual action to put it back
(PROD refuses to start while a lens is held).
"""

from typing import Dict

from core import AppContext
from devices import Device

try:
    from . import lens_cell as cell
except ImportError:  # pragma: no cover - depends on how the workspace is loaded
    import lens_cell as cell


def home(devices: Dict[str, Device], context: AppContext | None = None):
    with cell.step(context, "Hide targets"):
        cell.beam_analysis.enable_targets(False)
    with cell.step(context, "Set up motion"):
        cell.setup_motion(devices, context)
    with cell.step(context, "Park"):
        cell.park(devices, context)
    held = cell.held_lens(context)
    if held:
        devices[cell.ROBOT].logger.warning(
            f"HOME: the lens from slot {held} is still in the gripper. "
            f"Use 'Drop off' to put it back before starting PROD.")
