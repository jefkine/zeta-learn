# -*- coding: utf-8 -*-
"""Paths shared by the REFAC-003 acceptance tests (conftest.py puts this folder on sys.path)."""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
