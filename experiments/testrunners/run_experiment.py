"""Master runner: runs each copula module in sequence, each in its own process.

A crash in one module is reported and the others still run. Extra arguments are
passed to every module, e.g.  python run_experiment.py --N 100 --reps 100
Use --only clayton gaussian to run a subset.
"""
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULES = ["clayton", "gumbel", "gaussian", "frank"]


def main():
    args = sys.argv[1:]
    modules = MODULES
    if "--only" in args:
        i = args.index("--only")
        j = i + 1
        while j < len(args) and not args[j].startswith("--"):
            j += 1
        modules, args = args[i + 1:j], args[:i] + args[j:]
    t0 = time.perf_counter()
    print(f"runner start {dt.datetime.now():%Y-%m-%d %H:%M:%S}  modules={modules}  args={args}", flush=True)
    status = {}
    for name in modules:
        t = time.perf_counter()
        print(f"--- starting {name}", flush=True)
        code = subprocess.run([sys.executable, str(HERE / f"run_{name}.py"), *args]).returncode
        status[name] = "OK" if code == 0 else f"FAILED (exit {code})"
        print(f"--- finished {name}: {status[name]} in {time.perf_counter() - t:.0f}s", flush=True)
    print(f"runner end {dt.datetime.now():%Y-%m-%d %H:%M:%S}  elapsed {time.perf_counter() - t0:.0f}s", flush=True)
    for name, st in status.items():
        print(f"  {name:<9} {st}", flush=True)
    sys.exit(0 if all(s == "OK" for s in status.values()) else 1)


if __name__ == "__main__":
    main()
