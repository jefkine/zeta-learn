# -*- coding: utf-8 -*-
"""FEAT-017 acceptance tests: path set-up. Library modules are imported inside tests (or in the subprocesses they start), so that a missing
feature does not stop the collection."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

if HERE not in sys.path:
    sys.path.insert(0, HERE)
