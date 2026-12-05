# Verified baseline repository

Per the hackathon rules the pipeline is built on a verified clone of one of the
three designated repositories.

| Field | Value |
|---|---|
| Repository | https://github.com/pallets/click |
| Release tag | `8.5.1` |
| Commit | `cf19179e8e2fd54c601378cec9e0d21bb12b6fb1` |
| Commit date | 2026-11-05 |
| Working tree | clean |
| Installed Click | 8.5.1 |

## Verification evidence

```
$ git -C repository/click rev-parse HEAD
cf19179e8e2fd54c601378cec9e0d21bb12b6fb1

$ git -C repository/click describe --tags --exact-match
8.5.1

$ git -C repository/click status --porcelain
(empty)

$ python -c "from importlib.metadata import version; print(version('click'))"
8.5.1
```

## Test suite at the baseline commit

```
$ python -m pytest -q
24 failed, 2410 passed, 24 skipped, 31000 deselected, 1 xfailed
```

All 24 failures are in `tests/test_utils/test_echo_via_pager.py`, which requires
a TTY and a pager binary. The sandbox used to build this submission is headless,
so those tests cannot run. Excluding that file:

```
$ python -m pytest -q --ignore=tests/test_utils/test_echo_via_pager.py
2373 passed, 24 skipped, 30000 deselected, 1 xfailed
```

The baseline is therefore stable and its test suite passes outside the
TTY-dependent module. No tracked file in the clone was modified; the pipeline
imports Click as a library and records the commit hash in every generated
`task.toml` under `[metadata] base_commit`.
