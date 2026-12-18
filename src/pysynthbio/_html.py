"""HTML escaping helpers shared by the VERDICT display code (private)."""

from __future__ import annotations

import html
from typing import Any


def escape(value: Any) -> str:
    """HTML-escape ``str(value)``, quotes included; ``None`` becomes ``"None"``."""
    return html.escape(str(value), quote=True)


def escape_or_dash(value: Any) -> str:
    """HTML-escape ``value``, showing ``None`` and ``""`` as an em dash."""
    return escape("—" if value is None or value == "" else value)
