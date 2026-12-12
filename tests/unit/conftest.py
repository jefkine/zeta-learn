# -*- coding: utf-8 -*-

import os
import sys

# pytest.ini uses --import-mode=importlib, which does not put this folder on sys.path.
# the shared helpers (gradcheck, layer_adapter) are imported by plain module name.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
