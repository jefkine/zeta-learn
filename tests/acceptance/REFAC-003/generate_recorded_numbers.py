# -*- coding: utf-8 -*-
"""Generates recorded_cd5a1c6.npz, the expected values of AC-17.

This is the one place where expected values come from running existing code: the requirement of
REFAC-003 is "same results as before", so the numbers are recorded from the tree at commit cd5a1c6
(before the backend refactor) with the public interface of REFAC-002 only.

Run from the repository root, on the tree at cd5a1c6:
    .venv/bin/python tests/acceptance/REFAC-003/generate_recorded_numbers.py
"""

import os
import sys
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import refac003_scenarios as scenarios


def main():
    sha = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output = True, text = True, cwd = HERE).stdout.strip()
    if not sha.startswith('cd5a1c6'):
        sys.exit('refusing to record: HEAD is {!r}, expected cd5a1c6'.format(sha))

    data = {}
    data.update(scenarios.recorded_scenarios())
    data.update(scenarios.split_arrays())
    data['meta/git_sha'] = np.array(sha)

    out = os.path.join(HERE, 'recorded_cd5a1c6.npz')
    np.savez(out, **data)
    print('wrote {} ({} arrays) from {}'.format(out, len(data), sha))


if __name__ == '__main__':
    main()
