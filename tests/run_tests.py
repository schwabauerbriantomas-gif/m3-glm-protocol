#!/usr/bin/env python3
"""Stdlib test runner — discovers every tests/test_*.py module and its
test_* functions. Zero dependencies: CI runs this directly, no pip install."""
import importlib
import inspect
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    tests = []
    for path in sorted(Path(__file__).resolve().parent.glob("test_*.py")):
        mod = importlib.import_module(f"tests.{path.stem}")
        tests += [(f"{path.stem}.{name}", fn) for name, fn in
                  inspect.getmembers(mod, inspect.isfunction)
                  if name.startswith("test_") and fn.__module__ == mod.__name__]
    passed = failed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"  PASS {name}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL {name}: {e}")
        except Exception as e:  # noqa: BLE001 — a test harness reports, never crashes
            failed += 1
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
            traceback.print_exc()
    print(f"\n{passed} passed, {failed} failed ({len(tests)} total)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
