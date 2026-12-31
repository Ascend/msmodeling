# scripts/ — CI and test orchestration

Shell entry points for local runs, PR incremental gate, nightly, and `test_map` maintenance. Python logic lives in `scripts/helpers/`; `scripts/lib/common.sh` bootstraps env, optional `uv sync --frozen --group ci`, and invokes helpers.

**Department unified entry:** repo-root [`build.py`](../build.py). Prefer:

```bash
python build.py                              # build wheel (bootstraps tools)
python build.py test                         # full pytest tests/ (default --suite full)
python build.py test --suite ci_gate         # PR incremental CI gate
python build.py test --suite full            # same as default
python build.py test --suite smoke           # tests/smoke
python build.py test --suite regression      # tests/regression
python build.py test --suite benchmark       # tests/benchmark
```

`build.py` is fully non-interactive (CI-safe). It **strongly depends on `uv`**: if `uv` is missing it logs a WARNING and installs `uv` non-interactively via `pip` (default index; configure `PIP_INDEX_URL` yourself if download is slow), then runs `uv sync --frozen` for the mode's dependency group (`build` or `ci`). Network/permission failures exit with no venv/pip build fallback. On Python < 3.11, `tomli` comes from the `build` group (build mode) or `ci` group (test mode).

Test case layout, markers, and authoring rules: see [tests/README.md](../tests/README.md).

## Layout

```bash
scripts/
├── defaults.env             # unpublished defaults (UV/HF/base branch/cache/test_map URL)
├── run_*.sh                 # entry scripts
├── lib/common.sh            # shell bootstrap: env + uv sync --frozen --group ci + invoke helpers
├── helpers/
│   ├── defaults.py          # loads defaults.env (Python SSOT consumer)
│   ├── _config.py           # Env → Config (pydantic-settings)
│   ├── build/               # build.py: argv, bootstrap, suites, test_map download
│   ├── ci_gate/             # PR incremental gate + test_map sync
│   ├── nightly/             # Scheduled nightly phases + report
│   └── common/              # test_map build, pytest runner, coverage
├── prefetch_model_configs.py
└── build.sh
```

## Unified entry (`build.py`)

| Mode | Sync | Delegates to |
|------|------|--------------|
| `python build.py` | `uv sync --frozen --group build` | `bash scripts/build.sh` → wheel under `artifacts/` |
| `python build.py test` | `uv sync --frozen --group ci` | full suite (`--suite full`, default) |
| `python build.py test --suite ci_gate` | same | CI gate (downloads `test_map` when unset) |
| `python build.py test --suite full` | same | `uv run pytest tests -n auto --dist worksteal` (markers from `pyproject.toml` `addopts`) |
| `python build.py test --suite smoke` | same | `bash scripts/run_smoke.sh` |
| `python build.py test --suite regression` | same | `bash scripts/run_regression.sh` |
| `python build.py test --suite benchmark` | same | `bash scripts/run_benchmark.sh` |

- **`build` group**: build-time helpers only (e.g. `tomli` on Python < 3.11). Does not pull CI/test packages.
- **`ci` group**: gate/test dependencies (pytest, pydantic, `tomli`, …).

`local` is accepted for spec compatibility but is a no-op in this pure-Python repo (same behavior as omitting it).

`-e` / `--extra` is **test-only**. Allowed keys: `test_map_path`, `base_branch`, `offline`, `weights_prune`. Build mode rejects any `-e`.

`--suite` is **test-only**. Default: `full`. Choices: `ci_gate`, `full`, `smoke`, `regression`, `benchmark`. CI / PR incremental jobs must pass `--suite ci_gate` explicitly.

`-v` / `--version` temporarily writes `project.version` in `pyproject.toml` via `uv version --frozen` for the wheel build, then restores the original version. Prefer `python build.py -v <ver>`. If you wrap with `uv run`, use `uv run -- python build.py -v <ver>` so uv does not consume `-v`.

### CI gate test_map resolution

1. `TEST_MAP_GATE_FORMAT` in `scripts/helpers/defaults.py` controls downloads, cache names
   and gate input validation. Set `MSMODELING_TEST_MAP_PATH` or `-e test_map_path=...`
   for a local file. The direct shell command requires an existing gate input.
   - `json` uses JSON by default and accepts explicit SQLite. A missing SQLite artifact
     can fall back to JSON unless a custom endpoint or SQLite digest is configured.
   - `sqlite` accepts only SQLite, including for explicit paths and custom URLs.
     No JSON cache, download or baseline is used in this mode.
2. The build wrapper checks `{MSMODELING_CACHE}/test_map/{MSMODELING_TEST_BASE_BRANCH}/`
   for the selected filename, then downloads it from `test-map/{branch}`.
   Override the repository with `MSMODELING_TEST_MAP_REPOSITORY` (`owner/repo`) or set
   `MSMODELING_TEST_MAP_URL_TEMPLATE` to an allowed URL with one `{branch}` placeholder.
   The template path selects the format before branch substitution. Use a literal
   `.sqlite` suffix for SQLite. In JSON mode, `.json` and extensionless paths such as
   `/maps/{branch}` or `/download?ref={branch}` return JSON, even for dotted branch names.
   SQLite-only mode and pinned digests reject these JSON endpoints.
   Configure additional trusted hosts with `MSMODELING_TEST_MAP_ALLOWED_HOSTS`.
   Only GitCode hosts receive the GitCode token.
3. Downloads use a 30 second socket timeout, a unique temporary file and atomic replacement.
   SQLite integrity and references are checked before replacement. Reused files get a version and
   metadata check. The gate checks commit freshness and holds one read snapshot while planning.
   On POSIX, generated SQLite maps and downloaded JSON or SQLite maps are set to
   0640 after validation and before atomic replacement. The owner can read and
   write, the group can read, and other users have no access. Use a trusted group
   and check directory access and inherited ACLs. In-place updates and cache hits
   preserve the existing file mode. Re-download older 0600 cache files to apply
   the new mode. Locally generated JSON still follows the process umask.
   Cache entries have no TTL. Remove the branch cache to force a refresh.
4. `build.py test --suite ci_gate` syncs the CI dependency group once before resolving
   the map. It runs the resolver in the project interpreter via `uv run --no-sync`.
   Download failures and invalid artifacts still fall back to the full suite.
   Environment, dependency and policy initialization errors fail the job.
   The direct shell entry point requires a local artifact.

### When to refresh the map

Run the sync job separately from PR tests. Trigger `--once` after a target branch update
or run `--watch` in a dedicated checkout. Neither command publishes files. Publish a
verified artifact for the target commit before refreshing the branch cache. A PR gate
reads a snapshot and checks freshness. It does not regenerate the map.

Each sync updates one artifact, either `test_map.sqlite` or `test_map.json`, as selected
by the output suffix. Offline comparison supports both formats. Renaming a file does
not convert its contents. SQLite checks the names of test nodes, product sources and
symbols before indexed selection, without loading all dependency rows into memory.

### Validate and publish a test map

Generate the SQLite and JSON artifacts from the same collection. Run the following from the
repository root. The comparison tool creates the SQLite file from JSON only when the file is
absent. An existing database is checked without modification. Pass a merge base for a PR
selection comparison on the checked-out tree.

```bash
python -m scripts.helpers.ci_gate.compare_test_maps ./test_map.json ./test_map.sqlite --base-ref origin/master
MSMODELING_TEST_MAP_PATH=./test_map.sqlite bash scripts/run_test_map_sync.sh --once
MSMODELING_TEST_MAP_PATH=./test_map.sqlite bash scripts/run_ci_gate.sh
```

The tool compares commit, node dependencies, source/symbol watchers and execution plans.
Timing is the median of five warm in-process map initializations, excluding policy and pytest.
JSON lines and SQLite edge rows count different representations. An edge stores one symbol in
original order, or a NULL for a file-only dependency. Storage version 6 records dictionary and
edge counts in the same transaction as the mapping. Sync rebuilds v5 and older databases.
Rebuild before rolling out v6 readers. A matching commit alone cannot validate an older file.

Row counts catch missing records, but equal counts do not prove equal contents. For published
SQLite artifacts, set `MSMODELING_TEST_MAP_SQLITE_SHA256` on the consumer from a trusted CI
manifest. Compute the digest after publication checks on the producer and distribute it separately.
The reader rejects mismatches. Leave this variable unset on sync writers.

Before enabling SQLite-only selection, verify that the publisher provides a valid
`test_map.sqlite` for every target branch and the CI job can stage that file.
Change `TEST_MAP_GATE_FORMAT` and both workflow paths together in a separate PR.
To roll back, revert that switch and clear the SQLite digest from consumers.
The sync writer and offline comparison tool are independent of the gate format.

### Zero-config expectation

With no env vars set, `python build.py test` runs the **full** suite (`uv run pytest tests ...`).

For the PR incremental gate:

```bash
python build.py test --suite ci_gate
```

With no env vars, that path should:

1. Apply defaults from `scripts/defaults.env` into the child process env dict (setdefault; does not mutate the calling process `os.environ`).
2. Run cheap fail-fast checks (Python ≥3.10, pyproject.toml, uv.lock, defaults.env) **before** any `test_map` download.
3. Use the branch cache. On a cache miss, download the map if a publisher is configured.
4. Run the CI gate.

If the map cannot be downloaded, `--suite ci_gate` logs the reason and runs the full suite with the cgroup worker cap.

## Entry scripts

| Script | Role |
|--------|------|
| `run_smoke.sh` | Full `tests/smoke/` (also: `python build.py test --suite smoke`) |
| `run_regression.sh` | Full `tests/regression/` |
| `run_benchmark.sh` | Full `tests/benchmark/` |
| `run_ci_gate.sh` | PR incremental gate (also: `python build.py test --suite ci_gate`) |
| `run_nightly.sh` | Scheduled: parallel pytest waves, attribution, optional Feishu |
| `run_test_map_sync.sh` | Incremental/full `test_map` update (`--once`/`--watch`) |
| `build.sh` | Build `msmodeling` wheel via `uv build --wheel` |

## build.sh

Produces a wheel under `dist/` by default (or `MSMODELING_WHEEL_OUTPUT_DIR`). After build, prints the path to the latest `msmodeling-*.whl` in the output directory.

```bash
bash scripts/build.sh
MSMODELING_WHEEL_OUTPUT_DIR=/tmp/wheels bash scripts/build.sh
```

## ci_gate (`run_ci_gate.sh`)

- **Read-only** `MSMODELING_TEST_MAP_PATH`; stale/broken map → block or warn (no self-heal).
- Pre-run hard block: deleted tests, sole-coverage deleted source, invalid `gate_policy.yaml`, **stale test exemptions** (deleted/renamed test paths). Source exemptions that point at missing files fail at **policy load** (single check — not re-checked in drift).
- `exemptions.sources` symbols validated at load: must be `path::symbol` with file present and symbol present in source AST; **coverage omit paths cannot be exempted**.
- Duplicate function defs in changed product files: identical mangled symbol → last-wins for mapping; **non-blocking** GitCode PR comment when `GITCODE_*` set.
- Symbol mangling applies to **functions and methods** (`foo@deco`, `Foo::run@staticmethod`); class-level decorators gate via `Class::%`, not `Class@decorator`.
- Execution waves:
  - Changed-test wave: **no `-m`**, skip via `exemptions.tests`.
  - Mapped/guard wave: `-m "not npu and not nightly and not network"`.
  - Config change → full `tests/` with regression marker.
- Marker policy rationale: [tests/README.md](../tests/README.md) § ci_gate marker policy.
- Best-effort GitCode PR comments if `GITCODE_*` env set.

## test_map sync (`run_test_map_sync.sh`)

- **Read/write** `MSMODELING_TEST_MAP_PATH`.
- `--once` reads `built_from_commit` and the target HEAD before `uv sync`. A match exits without installing dependencies. `--watch`, an unreadable map, or a moved HEAD still installs dependencies and runs `sync.py`.
- If the lightweight SQLite check cannot read the simple leading `roots` block of
  `gate_policy.yaml`, it warns on stderr and defers to normal sync for full policy parsing.
- Missing file, invalid SQLite or JSON, missing `built_from_commit`, broken ancestry → **full rebuild** (self-heal).
- A transient database lock does not trigger a rebuild. SQLite allows up to two seconds per lock wait.
  Writes retry the transaction up to three times with 100, 200 and 400 ms backoff, without rerunning
  pytest. After exhaustion, `--once` fails and `--watch` retries on the next interval.
- Else incremental merge: run changed test files plus old-map watchers of changed product sources, then merge only git-touched product/test paths.
- Collection/config changes and still-existing product sources without an old-map watcher fall back to a full rebuild; map-irrelevant changes only advance `built_from_commit`.
- Pytest collection is reused by execution and coverage conversion; sync does not run a second full `--collect-only`.
- Pid-scoped temp branch `msmodeling-sync/<pid>`; restored & deleted on exit, SIGINT/SIGTERM, `--watch`, and `atexit`.
- **Artifact upload is separate**: sync writes the local file only. The external publisher pushes `test-map/{branch}`; compile jobs download before `run_ci_gate.sh`. Freshness via `built_from_commit`.
- Configure the publisher through the CI environment. `MSMODELING_TEST_MAP_URL_TEMPLATE` may select another HTTP(S) URL with one `{branch}`, no credentials, and a host on the allowlist.

## nightly (`run_nightly.sh`)

**Not recommended locally.** Nightly targets CI: parallel `tests/` waves, shared self-timeout, failure attribution, and optional Feishu. For local runs use `build.py test` / smoke / regression.

- **Parallel waves** (shared `MSMODELING_NIGHTLY_TIMEOUT_SECONDS` budget):
  - Non-benchmark / non-network: `pytest tests/ -m "not npu and not benchmark and not network"` with xdist (`-n` capped at `MSMODELING_NIGHTLY_XDIST_WORKERS`, default 128, or remaining resume items; `--dist worksteal`) + coverage + `-vv --tb=line`.
  - Benchmark or network: `pytest tests/ -m "not npu and (benchmark or network)"` serially (no xdist; Hub cache-safe); separate coverage data files are combined after both waves finish.
- **Resume**: set `MSMODELING_NIGHTLY_RESUME=1` to skip completed node ids in `.pytest_cache/nightly/progress.*.jsonl` when the session fingerprint still matches.
- **Slow-first**: move the historically slowest `MSMODELING_NIGHTLY_SLOW_FIRST` (default 16) node ids to the front using `.pytest_cache/nightly/duration-history.json`. A new host falls back to `scripts/helpers/nightly/slow_first_seed.txt`. `0` disables.
- **Attribution**: Asia/Shanghai calendar day-walk (up to 7 days) to find good; linear oldest→newest when `good..bad` ≤16 commits, else bisect; shares the same process deadline; per-node conclusion; lookback miss / incomplete attribution → exit 3.
- **Self-timeout**: default 3000s via `MSMODELING_NIGHTLY_TIMEOUT_SECONDS`; skip Hub drift when already timed out; partial Feishu report on timeout.
- Optional Feishu (`FEISHU_WEBHOOK_URL`); pipeline log URL via `MSMODELING_PIPELINE_LOG_URL` (not PR links).

## Environment variables

Boolean: `0`/`1`/`true`/`false`/`yes`/`no`/`on`/`off` (case-insensitive).

Defaults below come from [`scripts/defaults.env`](defaults.env) (not shipped in the wheel). Changing the file updates both `build.py` and `run_*.sh` (via `common.sh`). **Exporting a variable always wins** over the default.

| Variable | Required | Default | Used by | Description |
|----------|----------|---------|---------|-------------|
| `MSMODELING_TEST_MAP_PATH` | ci_gate (auto-download if missing) | `{MSMODELING_CACHE}/test_map/{base_branch}/test_map.<format>` | gate, nightly, sync, `build.py test` | Gate format applies to selection only |
| `MSMODELING_TEST_MAP_SQLITE_SHA256` | Optional | unset | SQLite consumer | Trusted producer digest for a published file |
| `MSMODELING_TEST_MAP_REPOSITORY` | Optional | unset | build.py test | GitCode owner/repo override |
| `MSMODELING_TEST_MAP_URL_TEMPLATE` | Optional | unset | build.py test | HTTP(S) URL with one `{branch}` |
| `MSMODELING_TEST_MAP_TARGET_BRANCH` | Optional | `MSMODELING_TEST_BASE_BRANCH` | sync | Sync target (e.g. `develop`) |
| `MSMODELING_TEST_MAP_SYNC_INTERVAL` | Optional | `60` | sync `--watch` | Poll interval (seconds) |
| `MSMODELING_TEST_BASE_BRANCH` | Optional | `master` | ci_gate, sync, download URL | Merge-base branch; `test-map/{branch}` ref and cache subdirectory for test_map |
| `MSMODELING_TEST_LINE_THRESHOLD` | Optional | `80` | nightly | Whole-repository line coverage threshold (%) |
| `MSMODELING_TEST_DIFF_LINE_THRESHOLD` | Optional | `80` | ci_gate | Added/modified executable function-body coverage threshold (%); `except` branches are included |
| `MSMODELING_TEST_BRANCH_THRESHOLD` | Optional | `40` | nightly | Branch coverage threshold (%) |
| `MSMODELING_TEST_WEIGHTS_PRUNE` | Optional | `0` | all `run_*.sh` | Prune Hub weights after session |
| `MSMODELING_BENCHMARK_PARALLEL` | Optional | `0` | benchmark, nightly | `1` → pytest xdist |
| `MSMODELING_CACHE` | Optional | `.msmodeling_cache` | all | Repo-local Hub cache + test_map download root |
| `MSMODELING_OFFLINE` | Optional | `0` | all `run_*.sh` | Hub offline mode |
| `FEISHU_WEBHOOK_URL` | Optional | — | nightly | Feishu notification webhook |
| `MSMODELING_PIPELINE_LOG_URL` | Optional | — | nightly | CI pipeline log URL shown in Feishu (not PR links) |
| `MSMODELING_NIGHTLY_TIMEOUT_SECONDS` | Optional | `3000` | nightly | Self-timeout seconds; on timeout kill pytest then Feishu partial results |
| `MSMODELING_NIGHTLY_RESUME` | Optional | `0` | nightly | `1` → skip completed progress-journal node ids when the session fingerprint still matches |
| `MSMODELING_NIGHTLY_SLOW_FIRST` | Optional | `16` | nightly | how many historically slow tests to start first; `0` keeps collection order |
| `MSMODELING_NIGHTLY_XDIST_WORKERS` | Optional | `128` | nightly | Wave A xdist cap; resume uses `min(cap, remaining)` |
| `GITCODE_OWNER` | Optional | — | ci_gate | GitCode repo owner (PR comments) |
| `GITCODE_REPO` | Optional | — | ci_gate | GitCode repo name |
| `GITCODE_PR_NUMBER` | Optional | — | ci_gate | PR number for comment API |
| `GITCODE_PAT` | Optional | — | ci_gate | PAT for GitCode comment API |
| `MSMODELING_WHEEL_OUTPUT_DIR` | Optional | `dist` | `build.sh` | Wheel output directory |
| `PYTHON` | Optional | — | `common.sh` | Python interpreter override |
| `UV_INDEX_URL` | Optional | Huawei Cloud PyPI | `common.sh`, `build.py` | UV package index |
| `HF_ENDPOINT` | Optional | `https://hf-mirror.com` | `common.sh`, `build.py` | Hugging Face mirror |

### Override consequences

| Change | Effect |
|--------|--------|
| Wrong `MSMODELING_TEST_BASE_BRANCH` | Merge-base against wrong ref; test_map download 404 → gate aborts |
| Point `MSMODELING_TEST_MAP_PATH` at stale/missing/corrupt file | Invalid artifacts trigger branch-scoped resolution. Stale commits follow the gate freshness policy |
| Keep an old file under `test_map/{branch}/` after the published map changes | Reused until you delete that cache path (no TTL) |
| Unset `UV_INDEX_URL` / `HF_ENDPOINT` | Uses `defaults.env`; slow or broken mirrors → sync / Hub failures |
| `--suite ci_gate` when you meant full | Incremental vs base branch only; empty local diffs schedule no pytest |
| `--suite full` when you meant gate | Runs entire `tests/` (still excludes npu/nightly/network via addopts) — much slower |

## CI / CodeArts triggers

| Trigger | Preferred command |
|---------|-------------------|
| PR `compile` | `python build.py test --suite ci_gate` (or `MSMODELING_TEST_MAP_PATH=<path> python build.py test --suite ci_gate`) |
| `/run_tests smoke` | `python build.py test --suite smoke` |
| `/run_tests regression` | `python build.py test --suite regression` |
| `/run_tests benchmark` | `python build.py test --suite benchmark` |
| Scheduled nightly | `MSMODELING_TEST_MAP_PATH=<path> bash scripts/run_nightly.sh` |
| Sync once | `MSMODELING_TEST_MAP_PATH=<path> bash scripts/run_test_map_sync.sh --once` |
| Sync watch | `MSMODELING_TEST_MAP_PATH=<path> bash scripts/run_test_map_sync.sh --watch` |

### Examples

```bash
# default local full suite
uv run python build.py test

# CI gate using the branch cache or the publisher configured in CI
uv run python build.py test --suite ci_gate

# PR into a non-master base
MSMODELING_TEST_BASE_BRANCH=poc/AiClusterHub uv run python build.py test --suite ci_gate

# explicit local map
uv run python build.py test --suite ci_gate -e test_map_path=./test_map.sqlite

# full suite / smoke / regression / benchmark
uv run python build.py test --suite full
uv run python build.py test --suite smoke
uv run python build.py test --suite regression
uv run python build.py test --suite benchmark

# build wheel
uv run python build.py
```
