"""
Tests for running applications from apps directories outside CLEF
(CLEF_APPS_PATH / --apps-dir), alongside CLEF's built-in apps/.
"""

import os
import sys
import textwrap
from pathlib import Path

import pytest

from core.io.input_device.BaseDataInterface import BaseDataInterface
from core.io.input_device.BaseInputDevice import BaseInputDevice
from core.io.output_device.BaseOutputDevice import BaseOutputDevice
from core.logic.BaseClosedLoopLogic import BaseClosedLoopLogic
from core.utils import clef_cli
from core.utils.apps_dirs import APPS_PATH_ENV, BUILTIN_APPS_DIR, resolve_apps_dirs
from core.utils.plugin_discovery import import_plugins_from
from core.utils.registry import DuplicateClassError

BASES = (BaseInputDevice, BaseOutputDevice, BaseDataInterface, BaseClosedLoopLogic)


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """No CLEF_APPS_PATH from the environment, and registries restored after each test."""
    monkeypatch.delenv(APPS_PATH_ENV, raising=False)
    for base in BASES:
        monkeypatch.setattr(base, "_registry", dict(base._registry))


def write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip())


def make_apps_dir(root: Path, app="ext_app", data_dir=None) -> Path:
    """An apps directory with one app: an output device, a logic class and configs."""
    write(
        root / "io" / "output_device" / "ext_output.py",
        """
        from core.io.output_device.BaseOutputDevice import BaseOutputDevice

        class ExtOutput(BaseOutputDevice):
            device_class = "ext_output_test"
            received = []

            def _update_output(self, **kwargs):
                ExtOutput.received.append(kwargs["value"])
        """,
    )
    write(
        root / "logic" / "ext_logic.py",
        """
        from core.logic.BaseClosedLoopLogic import BaseClosedLoopLogic

        class ExtLogic(BaseClosedLoopLogic):
            logic_class = "ext_logic_test"

            def _check_logic(self):
                self.count = getattr(self, "count", 0) + 1
                return {"ext_out": {"value": self.count}}
        """,
    )
    config = root / "config" / app
    write(
        config / "session_config.yaml",
        f"""
        session_name: "{app}"
        sample_data_dir: "{data_dir or root / 'data'}"
        session_parameters:
          num_samples: 3
          save_samples: false
          save_metadata: false
        """,
    )
    write(
        config / "io_config.yaml",
        """
        input_devices:
          - input_device_name: "camera"
            input_device_class: "base_input_device"
            data_interface_class: "base_data_interface"
        output_devices:
          - output_device_name: "ext_out"
            output_device_class: "ext_output_test"
        """,
    )
    write(
        config / "logic_config.yaml",
        """
        logic_algorithms:
          - logic_algorithm_name: "ext"
            logic_class: "ext_logic_test"
            io_parameters:
              output_device_names: ["ext_out"]
              input_device_names: ["camera"]
        """,
    )
    return root


# ---------------------------------------------------------------------------
# resolve_apps_dirs
# ---------------------------------------------------------------------------

def test_builtin_apps_only_by_default():
    assert resolve_apps_dirs() == [BUILTIN_APPS_DIR]


def test_env_then_extra_dirs_are_added_after_builtin(tmp_path, monkeypatch):
    a, b, c = (tmp_path / n for n in "abc")
    for d in (a, b, c):
        d.mkdir()
    monkeypatch.setenv(APPS_PATH_ENV, f"{a}{os.pathsep}{b}")
    assert resolve_apps_dirs([c, a]) == [BUILTIN_APPS_DIR, a, b, c]


def test_missing_apps_dir_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope"):
        resolve_apps_dirs([tmp_path / "nope"])


# ---------------------------------------------------------------------------
# Duplicate class keys
# ---------------------------------------------------------------------------

DEVICE = """
from core.io.output_device.BaseOutputDevice import BaseOutputDevice

class Dev(BaseOutputDevice):
    device_class = "dup_device_test"
"""


def test_same_key_in_two_files_is_an_error(tmp_path):
    write(tmp_path / "a" / "dev.py", DEVICE)
    write(tmp_path / "b" / "dev.py", DEVICE)
    import_plugins_from(tmp_path / "a")
    with pytest.raises(DuplicateClassError, match="dup_device_test"):
        import_plugins_from(tmp_path / "b")


def test_same_file_loaded_twice_is_fine(tmp_path):
    write(tmp_path / "a" / "dev.py", DEVICE)
    import_plugins_from(tmp_path / "a")
    import_plugins_from(tmp_path / "a")
    assert "dup_device_test" in BaseOutputDevice._registry


def test_external_app_cannot_shadow_a_builtin(tmp_path):
    import_plugins_from(BUILTIN_APPS_DIR / "logic")
    builtin_key = next(k for k in BaseClosedLoopLogic._registry if k != "base_closed_loop_logic")
    write(
        tmp_path / "logic" / "shadow.py",
        f"""
        from core.logic.BaseClosedLoopLogic import BaseClosedLoopLogic

        class Shadow(BaseClosedLoopLogic):
            logic_class = "{builtin_key}"
        """,
    )
    with pytest.raises(DuplicateClassError, match=builtin_key):
        import_plugins_from(tmp_path / "logic")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_configs_are_found_in_an_external_apps_dir(tmp_path):
    apps_dir = make_apps_dir(tmp_path / "ext")
    configs = clef_cli.find_app_configs("ext_app", resolve_apps_dirs([apps_dir]))
    assert configs == {
        t: apps_dir / "config" / "ext_app" / f"{t}_config.yaml" for t in ("session", "io", "logic")
    }


def test_builtin_configs_are_still_found_with_an_external_apps_dir(tmp_path):
    apps_dir = make_apps_dir(tmp_path / "ext")
    configs = clef_cli.find_app_configs("limit_cycle", resolve_apps_dirs([apps_dir]))
    assert configs["session"] == BUILTIN_APPS_DIR / "config" / "limit_cycle" / "session_config.yaml"


def test_app_name_in_two_apps_dirs_is_an_error(tmp_path, capsys):
    a = make_apps_dir(tmp_path / "a")
    b = make_apps_dir(tmp_path / "b")
    assert clef_cli.find_app_configs("ext_app", resolve_apps_dirs([a, b])) == {}
    assert "more than one apps directory" in capsys.readouterr().out


def test_cli_rejects_a_missing_apps_dir(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["clef", "--apps-dir", str(tmp_path / "nope"), "limit_cycle"])
    assert clef_cli.main() == 1
    assert "Apps directory not found" in capsys.readouterr().out


@pytest.mark.parametrize("how", ["flag", "env"])
def test_cli_runs_an_app_from_an_external_apps_dir(tmp_path, monkeypatch, how):
    apps_dir = make_apps_dir(tmp_path / "ext", data_dir=tmp_path / "data")
    argv = ["clef", "ext_app"]
    if how == "flag":
        argv[1:1] = ["--apps-dir", str(apps_dir)]
    else:
        monkeypatch.setenv(APPS_PATH_ENV, str(apps_dir))
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr("builtins.input", lambda _: "y")

    assert clef_cli.main() == 0
    # The external logic drove the external output device once per sample
    assert BaseOutputDevice._registry["ext_output_test"].received == [1, 2, 3]
