import os, subprocess, sys, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))


def run(env_extra):
    env = dict(os.environ, **env_extra)
    return subprocess.run([sys.executable, '-m', 'pytest', 'tests/unit', 'tests/regression', '-q', '-p', 'no:cacheprovider', '-rA'],
                          cwd = ROOT, env = env, capture_output = True, text = True)


def test_unit_suites_pass_on_torch_auto_with_exact_count():
    r = run({'ZTLEARN_BACKEND': 'torch', 'ZTLEARN_DIFF': 'auto'})
    assert r.returncode == 0
    assert re.search(r'368 passed', r.stdout)
    assert ' SKIPPED' not in r.stdout and ' XFAIL' not in r.stdout


def test_old_objectives_module_is_identical_to_commit_aba47bc():
    old = subprocess.run(['git', 'show', 'aba47bc:ztlearn/objectives.py'], cwd = ROOT, capture_output = True, text = True, check = True).stdout
    with open(os.path.join(ROOT, 'tests/regression/data/objectives_aba47bc.py')) as f:
        assert f.read() == old
