"""The smoke test of the repository as a slow test (about 6 minutes on one core): partial reruns of every scan and
the summary, table and figure scripts, compared with the stored data, tables and logs.  Run with `pytest -m slow`.
The fast tests below check its comparison of logs and records: round-off passes, a real change fails."""
import importlib.util
import os
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("smoke_test", os.path.join(REPO, "scripts", "checks", "smoke_test.py"))
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)


def test_log_comparison_tolerates_round_off():
    pairs = [("ln p_S^max = -2.630675405759074  p_S", "ln p_S^max = -2.6306754057590744  p_S"),
             ("residual 8.9e-16, deviation 0.0e+00, at most 0e+00", "residual 2.7e-15, deviation 8.9e-16, at most 3e-17"),
             ("theta = [-1.2238 -1.695 ]\n", "theta = [-1.2238 -1.6950]\n"),
             # a value on a rounding boundary (about 3.755e-04) prints with a last digit one apart (Apple Accelerate)
             ("distance from the n/eta start 3.75e-04", "distance from the n/eta start 3.76e-04")]
    for new, stored in pairs:
        assert smoke.log_differences(new, stored) == []


def test_log_comparison_detects_changes():
    stored = "p_S^max = 0.0720297964666862, X* = (0.2627, 0.3158), 6 steps, 5/5 starts, converged = True\n"
    assert smoke.log_differences(stored.replace("0.0720297964666862", repr(0.0720297964666862 * (1 + 1e-4))), stored)
    assert smoke.log_differences(stored.replace("0.3158", "0.3160"), stored)    # two units in the last digit
    assert smoke.log_differences(stored.replace("6 steps", "7 steps"), stored)  # counts must agree exactly
    assert smoke.log_differences(stored.replace("5/5", "4/5"), stored)
    assert smoke.log_differences(stored.replace("True", "False"), stored)
    assert smoke.log_differences(stored + "one more line 1.0\n", stored)


def test_record_comparison():
    old = {"maxima": [{"theta": [-1.2, -1.7], "lnp": -4.0}, {"theta": [-1.7, -1.2], "lnp": -4.0}], "p": 0.5}
    swapped = {"maxima": old["maxima"][::-1], "p": 0.5}
    assert smoke.compare(swapped, old) == []
    assert smoke.compare(dict(old, p=0.5 * (1 + 1e-4)), old)


@pytest.mark.slow
def test_smoke():
    r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "checks", "smoke_test.py")], cwd=REPO,
                       capture_output=True, text=True)
    print(r.stdout[-20000:])
    assert r.returncode == 0, r.stdout[-5000:] + r.stderr[-5000:]
