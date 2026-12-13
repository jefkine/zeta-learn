# -*- coding: utf-8 -*-
"""REFAC-009 acceptance tests: path set-up (pytest.ini uses --import-mode=importlib, which does not put this folder on
sys.path). The library is not imported here: the subject of the task is two test suites, run as subprocesses."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

if HERE not in sys.path:
    sys.path.insert(0, HERE)
