"""Editable analysis params of a cv_process device (Settings > Devices > vision > Features...)."""

import os

import pytest
import yaml

from conftest import REPO_ROOT, wait_for
from devices.CVProcessDevice import _normalize_editable, _param_type
from devices.registry import validate_devices_config
from test_cv_process import analysis, camera, make_vision  # noqa: F401  (fixtures)

EDITABLE = {
    "scale": {"min": 0, "max": 10, "group": "Main"},
    "mode": {"choices": ["a", "b"]},
    "show": {},
    "count": {"type": "int", "min": 1},
}
PARAMS = {"scale": 1.5, "mode": "a", "show": False, "other": 7}


def _scale_seen(vision, value):
    vision.wait_for_result(timeout=5)
    return vision.wait_for_result(timeout=5)["data"]["scale"] == value


def _features(vision):
    return {f["name"]: f for g in vision.settings()["groups"] for f in g["features"]}


def test_no_editable_params_no_features_dialog(make_vision):
    assert make_vision(analysis_params={"scale": 1}).has_settings is False


def test_types_ranges_and_groups(make_vision):
    vision = make_vision(analysis_params=PARAMS, editable_params=EDITABLE)
    assert vision.has_settings
    data = vision.settings()
    assert [g["name"] for g in data["groups"]] == ["Main", "Analysis"]
    f = _features(vision)
    assert {n: f[n]["type"] for n in f} == {"scale": "IFloat", "mode": "IEnumeration",
                                            "show": "IBoolean", "count": "IInteger"}
    assert f["scale"]["value"] == 1.5 and f["count"]["value"] is None
    assert data["can_save"] is False

    for name, bad in (("scale", 11), ("scale", "x"), ("mode", "c"), ("count", 2.5),
                      ("count", 0), ("show", "maybe"), ("other", 1)):
        with pytest.raises(ValueError):
            vision.write_setting(name, bad)


def test_apply_reaches_the_analysis_and_discard_restores(make_vision):
    vision = make_vision(analysis_params=PARAMS, editable_params=EDITABLE, autostart=True)
    vision.initialize()
    assert vision.write_setting("scale", "2.5") == {"name": "scale", "value": 2.5, "unsaved": 1}
    wait_for(lambda: _scale_seen(vision, 2.5))
    assert vision.params["other"] == 7                     # untouched params kept
    vision.write_setting("scale", 1.5)                     # back to where it was: nothing to save
    assert vision.settings()["unsaved"] == 0
    vision.write_setting("scale", 4)
    vision.write_setting("count", 3)
    assert vision.discard_settings() == {"discarded": 2}
    assert vision.params["scale"] == 1.5 and "count" not in vision.params
    wait_for(lambda: _scale_seen(vision, 1.5))


def test_save_then_initialize_reloads_the_file(make_vision, tmp_path):
    path = str(tmp_path / "analysis_params.yaml")
    vision = make_vision(analysis_params=PARAMS, editable_params=EDITABLE, params_file=path)
    vision.initialize()
    vision.write_setting("scale", 3.0)
    vision.write_setting("show", True)
    assert vision.save_settings() == {"saved": 2, "file": path}
    with open(path) as fh:
        assert yaml.safe_load(fh) == {"scale": 3.0, "show": True}
    f = _features(vision)
    assert f["scale"]["in_file"] and f["scale"]["saved"] == 3.0 and not f["scale"]["pending"]

    fresh = make_vision(analysis_params=PARAMS, editable_params=EDITABLE, params_file=path)
    assert fresh.params["scale"] == 1.5                    # config only until INITIALIZE
    fresh.initialize()
    assert fresh.params == {**PARAMS, "scale": 3.0, "show": True}

    fresh.forget_setting("show")
    fresh.save_settings()
    with open(path) as fh:
        assert yaml.safe_load(fh) == {"scale": 3.0}
    fresh.initialize()
    assert fresh.params["show"] is False                   # back to analysis_params


def test_save_refuses_a_file_edited_since_initialize(make_vision, tmp_path):
    path = tmp_path / "analysis_params.yaml"
    path.write_text("scale: 2.0\n")
    vision = make_vision(analysis_params=PARAMS, editable_params=EDITABLE, params_file=str(path))
    vision.initialize()
    assert vision.params["scale"] == 2.0
    path.write_text("scale: 9.0\n")
    os.utime(path, (1, 1))
    vision.write_setting("scale", 5.0)
    with pytest.raises(ValueError, match="changed on disk"):
        vision.save_settings()


def test_bad_editable_specs_are_refused():
    with pytest.raises(ValueError, match="unknown key"):
        _normalize_editable({"x": {"maximum": 3}})
    with pytest.raises(ValueError, match="give it a type"):
        _param_type("x", {}, None)


def test_the_lens_demo_editable_params_are_valid():
    config_dir = os.path.join(REPO_ROOT, "app_logic")
    with open(os.path.join(config_dir, "config.yaml"), encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    entries, issues = validate_devices_config(config["devices"], base_dir=config_dir)
    assert issues == []
    vision = next(e for e in entries if e.name == "vision").kwargs
    assert vision["params_file"] == os.path.join(config_dir, "analysis_params.yaml")
    editable = _normalize_editable(vision["editable_params"])
    for name, spec in editable.items():
        value = vision["analysis_params"].get(name)
        assert value is not None, f"{name} has no value in analysis_params"
        kind = _param_type(name, spec, value)
        if kind == "IEnumeration":
            assert value in spec["choices"], name
        for bound, ok in (("min", lambda b: value >= b), ("max", lambda b: value <= b)):
            if spec.get(bound) is not None:
                assert ok(spec[bound]), f"{name}={value} outside its {bound}"
