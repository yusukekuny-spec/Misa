"""Misa test runner. Usage: python tests/run_tests.py [path/to/misa.py] [test_x.py ...]
Runs every test file against the given misa.py (default: ../misa.py). Exit code 0 = all passed.
Misa's self-update runs this on a new version before it replaces the old one."""
import os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
target = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(here, "..", "misa.py")
env = dict(os.environ, MISA_TARGET=target, MISA_NO_DEBUG_LOG="1", NO_COLOR="1")
env.setdefault("OPENBLAS_NUM_THREADS", "1")   # small matrices: several test files at once otherwise fight over the cores
only = set(sys.argv[2:])
# Keep -I isolation and import only the checkout beside these trusted tests.
bootstrap = ("import sys, unittest; sys.path.insert(0, sys.argv.pop(1)); "
             "unittest.main(module=None)")
bad = 0
failures = []
for name in sorted(f for f in os.listdir(here) if f.startswith("test_") and f.endswith(".py") and (not only or f in only)):
    r = subprocess.run([sys.executable, "-I", "-W", "ignore", "-c", bootstrap, os.path.dirname(here), "discover", "-s", here, "-p", name],
                       capture_output=True, text=True, timeout=1200, env=env)
    last = (r.stderr.strip().splitlines() or ["?"])[-1]
    ran = next((ln for ln in r.stderr.splitlines() if ln.startswith("Ran ")), "")
    print(("PASS " if r.returncode == 0 else "FAIL ") + f"{name}: {ran} {last}")
    if r.returncode:
        bad += 1
        cases = [ln.split()[1] for ln in r.stderr.splitlines()
                 if ln.startswith(("FAIL: ", "ERROR: ")) and len(ln.split()) > 1]
        failures.append(name + (": " + ", ".join(dict.fromkeys(cases)) if cases else ""))
        print((r.stdout + r.stderr)[-3000:])
# Older updaters only show the last 800 characters of output.
if failures:
    print("Failed tests (first 700 characters):\n" + "\n".join(failures)[:700])
print("ALL TESTS PASSED" if not bad else f"{bad} TEST FILE(S) FAILED")
sys.exit(1 if bad else 0)
