"""
Apps directories for CLEF.

An apps directory holds application code and configs in the same layout as
CLEF's own ``apps/``, any part of which may be absent::

    <apps_dir>/
        config/<app_name>/{session,io,logic}_config.yaml
        io/input_device/*.py
        io/output_device/*.py
        logic/*.py

CLEF always loads its built-in ``apps/``. Applications kept in other
repositories are added with the ``CLEF_APPS_PATH`` environment variable
(directories separated by ``os.pathsep``, ``:`` on macOS/Linux) or the CLI's
``--apps-dir`` option.
"""

import os
from pathlib import Path
from typing import Iterable, List, Union

BUILTIN_APPS_DIR = Path(__file__).resolve().parent.parent.parent / "apps"
APPS_PATH_ENV = "CLEF_APPS_PATH"


def resolve_apps_dirs(extra_dirs: Iterable[Union[str, Path]] = ()) -> List[Path]:
    """Return the apps directories to load, in order.

    CLEF's built-in apps directory comes first, then the ``CLEF_APPS_PATH``
    entries, then ``extra_dirs``. Duplicates are dropped.

    Raises:
        FileNotFoundError: if an added directory does not exist.
    """
    env_value = os.environ.get(APPS_PATH_ENV, "")
    env_dirs = [d for d in env_value.split(os.pathsep) if d]

    apps_dirs = [BUILTIN_APPS_DIR]
    for d in [*env_dirs, *extra_dirs]:
        apps_dir = Path(d).expanduser().resolve()
        if not apps_dir.is_dir():
            raise FileNotFoundError(f"Apps directory not found: {d}")
        if apps_dir not in apps_dirs:
            apps_dirs.append(apps_dir)
    return apps_dirs
