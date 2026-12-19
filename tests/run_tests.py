"""Misa test runner. Usage: python tests/run_tests.py [path/to/misa.py] [test_x.py ...]
Runs every test file against the given misa.py (default: ../misa.py). Exit code 0 = all passed.
Misa's self-update runs this on a new version before it replaces the old one."""
import os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
target = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(here, "..", "misa.py")
env = dict(os.environ, MISA_TARGET=target, MISA_NO_DEBUG_LOG="1", NO_COLOR="1")
only = set(sys.argv[2:])
bad = 0
for name in sorted(f for f in os.listdir(here) if f.startswith("test_") and f.endswith(".py") and (not only or f in only)):
    r = subprocess.run([sys.executable, "-I", "-W", "ignore", "-m", "unittest", "discover", "-s", here, "-p", name],
                       capture_output=True, text=True, timeout=1200, env=env)
    last = (r.stderr.strip().splitlines() or ["?"])[-1]
    ran = next((ln for ln in r.stderr.splitlines() if ln.startswith("Ran ")), "")
    print(("PASS " if r.returncode == 0 else "FAIL ") + f"{name}: {ran} {last}")
    if r.returncode:
        bad += 1
        print((r.stdout + r.stderr)[-3000:])
print("ALL TESTS PASSED" if not bad else f"{bad} TEST FILE(S) FAILED")
sys.exit(1 if bad else 0)
