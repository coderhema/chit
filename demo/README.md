# Demo: one failing test

`calc.py` has a deliberate bug in `add`, so `test_calc.py` fails. In the demo, Chit clones this
repo, runs `cd demo && python3 -m unittest -q`, finds the bug, fixes it, re-runs the test and
sends a diff card to approve.
