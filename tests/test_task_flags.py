"""context.stop_requested() / abort_requested(): what long task code polls to stop at a safe point."""

import importlib
import threading

from core.ControllerState import ControllerState
from core.Task import TaskType

from conftest import wait_for


def _run_prod_with(ready_controller, monkeypatch, cycle):
    task_module = importlib.import_module("core.Task")
    real_loader = task_module.load_task_function
    monkeypatch.setattr(
        task_module, "load_task_function",
        lambda name: cycle if name == "prod_cycle" else real_loader(name),
    )
    assert ready_controller.start_task(TaskType.PROD)


def _watching_cycle(seen, started, release):
    def cycle(devices, context):
        seen.append(("start", context.stop_requested(), context.abort_requested()))
        started.set()
        release.wait(5.0)
        seen.append(("end", context.stop_requested(), context.abort_requested()))
    return cycle


def test_flags_are_false_without_a_task(ready_controller):
    assert ready_controller.context.stop_requested() is False
    assert ready_controller.context.abort_requested() is False


def test_stop_sets_stop_only(ready_controller, monkeypatch):
    seen, started, release = [], threading.Event(), threading.Event()
    _run_prod_with(ready_controller, monkeypatch, _watching_cycle(seen, started, release))
    assert started.wait(5.0)
    ready_controller.stop_current_task()
    release.set()
    wait_for(lambda: ready_controller.get_state() == ControllerState.READY)
    assert seen[0] == ("start", False, False)
    assert seen[1] == ("end", True, False)
    # unbound once the task is over
    assert ready_controller.context.stop_requested() is False


def test_abort_sets_both(ready_controller, monkeypatch):
    seen, started, release = [], threading.Event(), threading.Event()
    _run_prod_with(ready_controller, monkeypatch, _watching_cycle(seen, started, release))
    assert started.wait(5.0)
    ready_controller.abort_current_task()
    release.set()
    wait_for(lambda: ready_controller.get_state() in (ControllerState.READY, ControllerState.FAULTED))
    assert seen[1] == ("end", True, True)
    assert ready_controller.context.abort_requested() is False
