from __future__ import annotations

import sys
import types
from pathlib import Path

_root = Path(__file__).resolve().parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

if "adakv" not in sys.modules:
    _pkg = types.ModuleType("adakv")
    _pkg.__path__ = [str(_root)]
    sys.modules["adakv"] = _pkg
