"""
Class registration shared by CLEF's plugin base classes.

Each base class (input/output device, data interface, logic) keeps a registry
from its config key (e.g. ``device_class``) to the class. With applications
loaded from several apps directories, two files could define the same key;
rather than letting whichever loads last silently win, that is an error.
"""

import sys
from pathlib import Path
from typing import Dict, Optional, Type


class DuplicateClassError(ValueError):
    """Two different files registered a class under the same key."""


def _source_file(cls: Type) -> Optional[Path]:
    module = sys.modules.get(cls.__module__)
    path = getattr(module, "__file__", None)
    return Path(path).resolve() if path else None


def register_class(registry: Dict[str, Type], key: str, cls: Type, kind: str) -> None:
    """Add ``cls`` to ``registry`` under ``key``.

    The same file may register a key more than once (plugin files are
    re-imported each time a manager loads them, and a plugin may also be
    imported by module name from another plugin); the newest class wins.

    Raises:
        DuplicateClassError: if a class from a different file already has ``key``.
    """
    existing = registry.get(key)
    if existing is not None and existing is not cls:
        existing_file, new_file = _source_file(existing), _source_file(cls)
        if existing_file and new_file and existing_file != new_file:
            raise DuplicateClassError(
                f"{kind} '{key}' is defined in both {existing_file} and {new_file}; "
                f"rename one of them"
            )
    registry[key] = cls
