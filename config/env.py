"""Read secret settings (API keys, model names) from a `.env` file in the project folder.

Format, one setting per line:   NAME=value        (lines starting with # are comments)

Rules:
  * Real environment variables always win over the file (so a key set in the terminal is never overridden).
  * Empty values are ignored, so a half-filled file is harmless.
  * Only the NAMES of loaded settings are ever returned or printed, never the values.
  * The file is optional. If it does not exist, nothing happens.
"""
import os
import re
import shutil
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _parse_line(line: str):
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    if line.lower().startswith("export "):
        line = line[7:].lstrip()
    name, value = line.split("=", 1)
    name, value = name.strip(), value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    if not _KEY.match(name) or not value:
        return None
    return name, value


def load_env(path: Optional[Path] = None) -> List[str]:
    """Load settings from the .env file into os.environ. Returns the NAMES that were set."""
    path = Path(path) if path else PROJECT_ROOT / ".env"
    if not path.is_file():
        return []
    loaded = []
    with open(path, "r", encoding="utf-8-sig") as f:  # utf-8-sig: tolerates the BOM that Notepad may add
        for raw in f:
            item = _parse_line(raw)
            if item and item[0] not in os.environ:
                os.environ[item[0]] = item[1]
                loaded.append(item[0])
    return loaded


def init_env(path: Optional[Path] = None, template: Optional[Path] = None) -> str:
    """Create `.env` from `.env.example`. Never overwrites an existing file. Returns a message for the user."""
    path = Path(path) if path else PROJECT_ROOT / ".env"
    template = Path(template) if template else PROJECT_ROOT / ".env.example"
    if path.exists():
        return f"{path.name} already exists, so it was left untouched. Open it and fill in your settings."
    if not template.is_file():
        return f"Cannot create {path.name}: the template {template.name} is missing."
    shutil.copyfile(template, path)
    return f"Created {path}. Open it in Notepad, fill in your settings, and save."
