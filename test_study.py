"""study.censored_quantile on hand-made cases: an unsolved run is a rank, never a value.

Run:  python test_study.py
"""
from study import censored_quantile

BUDGET = 100
U = BUDGET + 1      # how study.py enters an unsolved run
FAILED = 0

for name, runs, q, want in (
        ("all solved, plain median", [10, 20, 30, 40], 50, (25.0, None)),
        ("3 of 4 solved, median still between solved runs", [10, 20, 30, U], 50, (25.0, None)),
        ("3 of 4 solved, upper quartile touches the unsolved run", [10, 20, 30, U], 75, (None, 30.0)),
        ("half solved: at least the slowest solved run", [40, U, 20, U], 50, (None, 40.0)),
        ("odd count, middle run solved", [10, 20, U], 50, (20.0, None)),
        ("none solved: at least the budget", [U, U], 50, (None, 100.0))):
    got = censored_quantile(runs, BUDGET, q)
    ok = got == want
    FAILED += not ok
    print(f"  {'PASS' if ok else 'FAIL'}  {name}   got {got}, want {want}")

print(f"\n{FAILED} FAILED" if FAILED else "\nall passed")
raise SystemExit(1 if FAILED else 0)
