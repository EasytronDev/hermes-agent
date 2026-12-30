#!/usr/bin/env bash
# gate-runtime-pr.sh — the LOCAL gate for the Hermes runtime fork.
#
# WHY THIS EXISTS
#   The GitHub Actions allowance of the org is exhausted (steps=0, runner_name=""),
#   so no CI run can prove a PR of EasytronDev/hermes-agent. This script is the
#   substitute: it reproduces the CI LANES the PR touches, in an ISOLATED venv,
#   and publishes the verdict as a commit status with the context `gate-local`.
#
# WHAT IT DOES
#   1. resolves the PR (number) against the fork;
#   2. builds the MERGED TREE (fork/main + PR head) with `git merge-tree`
#      and materialises it in an isolated worktree — the tree under test is
#      what would actually merge, not the PR head alone;
#   3. classifies the changed files with the repo's OWN classifier
#      (scripts/ci/classify_changes.py) — the same code CI runs, so the
#      lane selection is not a second opinion;
#   4. runs the lanes the classifier selected:
#        python      -> pytest over the test files the PR's diff touches
#                       (+ the repo's own `scripts/check` lint gate)
#        scan        -> the supply-chain critical-pattern scanner
#        frontend    -> npm test / typecheck (only when the diff touches TS)
#        rust        -> cargo test (only when the diff touches a crate)
#        site        -> the docs site (only when the diff touches the docs)
#      every lane that cannot run on this host is reported as SKIPPED with
#      its reason — a skipped lane is never counted as a pass;
#   5. publishes the verdict as a commit status (context `gate-local`) and
#      prints a machine-readable summary.
#
# THE HARD RULES
#   * NEVER touches /opt/hermes/.venv — that is the LIVE runtime; the script
#     refuses to start if its interpreter resolves there.
#   * the venv is ISOLATED: its own directory, its own site-packages, and
#     `include-system-site-packages = false`.
#   * PYTHONPATH is cleared: the launcher of the live runtime puts
#     /opt/hermes on sys.path[0], which would make the suite import the
#     INSTALLED runtime instead of the tree under test and report a green
#     that measures nothing.
#   * the HERMES_KANBAN_* pins are cleared: they point at the LIVE board,
#     and a test that reads them writes into it. GitHub Actions carries
#     none of them, so inheriting them makes this gate LESS faithful to
#     the CI than a clean environment would be.
#
# USAGE
#   scripts/gate-runtime-pr.sh <PR_NUMBER> [--no-status] [--base <ref>]
#
# EXIT
#   0 = every selected lane passed; 1 = a lane failed; 2 = the gate could
#   not be set up at all (no verdict).

set -euo pipefail

# ── configuration ────────────────────────────────────────────────────────────
REPO="${GATE_REPO:-EasytronDev/hermes-agent}"
BASE_REF="${GATE_BASE_REF:-fork/main}"
CLONE="${GATE_CLONE:-/opt/data/patches/hermes-agent-runtime-6feb3b1140}"
WT_ROOT="${GATE_WT_ROOT:-/opt/data/patches/hermes-agent-runtime-6feb3b1140-wt}"
# The DEFAULT venv/log dir must be DURABLE, not inside the profile's scratch/:
# scratch/ is pruned after 24h idle, and a gate whose venv vanished re-creates it
# from scratch (slow) or fails outright. The runner also pins GATE_VENV/GATE_LOG_DIR.
VENV="${GATE_VENV:-/opt/data/scripts/gate-runtime/venv}"
UV_BIN="${GATE_UV:-/opt/data/tools/uv-0.13.5-linux-x64/uv}"
UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-/opt/data/profiles/devops/home/.local/share/uv/python}"
UV_CACHE_DIR="${UV_CACHE_DIR:-/opt/data/profiles/devops/home/.cache/uv}"
STATUS_CONTEXT="${GATE_STATUS_CONTEXT:-gate-local}"
LIVE_VENV="/opt/hermes/.venv"

PR=""
PUBLISH_STATUS=1
while [ $# -gt 0 ]; do
  case "$1" in
    --no-status) PUBLISH_STATUS=0; shift ;;
    --base) BASE_REF="$2"; shift 2 ;;
    --*) echo "unknown argument: $1" >&2; exit 2 ;;
    *) PR="$1"; shift ;;
  esac
done
[ -n "$PR" ] || { echo "usage: $0 <PR_NUMBER> [--no-status] [--base <ref>]" >&2; exit 2; }

log()  { printf '[gate] %s\n' "$*"; }
fail() { printf '[gate] FATAL: %s\n' "$*" >&2; exit 2; }

# ── 0. the live runtime is off limits ────────────────────────────────────────
# The live venv is the running agent. Touching it breaks the agent mid-run;
# a script that would install into it must refuse to run at all.
if [ -e "$LIVE_VENV" ]; then
  LIVE_MTIME_BEFORE="$(stat -c %Y "$LIVE_VENV")"
  LIVE_CFG_BEFORE="$(sha256sum "$LIVE_VENV/pyvenv.cfg" | cut -d' ' -f1)"
else
  LIVE_MTIME_BEFORE=""
  LIVE_CFG_BEFORE=""
fi
export GATE_LIVE_VENV="$LIVE_VENV"

# ── 1. resolve the PR ────────────────────────────────────────────────────────
GH_API() {
  # The PAT lives in the environment; the token never appears in a command line.
  # "$@" and NOT "$1": this helper is used both to READ (a bare URL) and to
  # WRITE (a method, headers and a body). Passing only "$1" silently DROPS
  # "-X POST", the Content-Type header and the JSON body, so a write turns
  # into a malformed request that fails for the wrong reason.
  #
  # --fail-with-body is LOAD-BEARING: without it curl exits 0 on an HTTP 4xx
  # and the caller reads a REFUSED request as a SUCCESS. MEASURED on this
  # host: POST /statuses/<sha> answers 403 ("Resource not accessible by
  # personal access token" — the PAT has no `statuses:write` scope), and
  # without --fail-with-body curl still exits 0. A gate that believed that
  # would publish a verdict it never published.
  curl -sS --fail-with-body \
       -H "Authorization: Bearer ${GITHUB_PERSONAL_ACCESS_TOKEN}" \
       -H "Accept: application/vnd.github+json" "$@"
}

PR_JSON="$(GH_API "https://api.github.com/repos/${REPO}/pulls/${PR}")" \
  || fail "cannot read PR ${PR} from ${REPO}"

read -r PR_HEAD PR_BASE PR_MERGEABLE PR_STATE <<EOF
$(printf '%s' "$PR_JSON" | /usr/local/bin/python3 -c '
import json,sys
d=json.load(sys.stdin)
print(d["head"]["sha"], d["base"]["sha"], d.get("mergeable"), d["state"])
')
EOF
[ -n "$PR_HEAD" ] || fail "PR ${PR} has no head sha (does it exist?)"

log "PR #${PR} state=${PR_STATE} head=${PR_HEAD:0:12} base=${PR_BASE:0:12} mergeable=${PR_MERGEABLE}"

# The files the PR touched: the compare API, exactly what CI's detect step reads.
CHANGED_FILES="$(GH_API "https://api.github.com/repos/${REPO}/compare/${PR_BASE}...${PR_HEAD}" \
  | /usr/local/bin/python3 -c '
import json,sys
d=json.load(sys.stdin)
for f in d.get("files") or []:
    n=f.get("filename")
    if n: print(n)
')"
[ -n "$CHANGED_FILES" ] || fail "compare API returned no files for PR ${PR}"
log "changed files: $(printf '%s\n' "$CHANGED_FILES" | grep -c .)"

# ── 2. build the MERGED TREE and materialise it ──────────────────────────────
cd "$CLONE" || fail "clone not found: $CLONE"

# The BASE is refreshed together with the head. The merged tree is computed
# against the BASE, and `BASE_REF` is a REMOTE-TRACKING ref: fetching only
# the head leaves it where it was, so a clone whose `fork/main` is behind
# merges the PR against a base that is no longer the PR's base — and the
# verdict changes in silence.
case "$BASE_REF" in
  fork/*)
    BASE_BRANCH="${BASE_REF#fork/}"
    if git fetch --quiet fork "+refs/heads/${BASE_BRANCH}:refs/remotes/fork/${BASE_BRANCH}" 2>/dev/null; then
      log "base: refreshed ${BASE_REF} from the fork"
    else
      log "WARNING: could not refresh ${BASE_REF} from the fork (the local ref is used as it is)"
    fi
    ;;
esac
git fetch --quiet fork "$PR_HEAD" 2>/dev/null || true
git fetch --quiet fork "$PR_BASE" 2>/dev/null || true

# The base the merge is computed against must be the PR's base, or newer. A
# base that is STALE (or divergent) changes the verdict in silence, so it is
# a hard failure and never a warning. The PR's own base sha comes from the
# API (the same value the scanner lane already reads), so the comparison is
# against the authority and not against a second guess.
BASE_SHA="$(git rev-parse --verify "${BASE_REF}^{commit}" 2>/dev/null || true)"
[ -n "$BASE_SHA" ] || fail "the base ref ${BASE_REF} does not resolve to a commit"
log "base: ${BASE_REF} @ ${BASE_SHA:0:12} (the PR's base is ${PR_BASE:0:12})"
# The guard covers the REMOTE-TRACKING base — the one that goes stale in
# silence, with nobody noticing. A base the operator chose explicitly (a sha,
# another remote) is immutable and is measured as it is: the `--base` escape
# hatch must not be turned into a refusal.
case "$BASE_REF" in
  fork/*)
    git cat-file -e "${PR_BASE}^{commit}" 2>/dev/null \
      || fail "the PR's base ${PR_BASE:0:12} is not in this clone and could not be fetched"
    if ! git merge-base --is-ancestor "$PR_BASE" "$BASE_SHA" 2>/dev/null; then
      fail "the base ${BASE_REF} (${BASE_SHA:0:12}) is stale or divergent: the PR's base is ${PR_BASE:0:12}. A stale base changes the verdict in silence — fetch the base and retry."
    fi
    ;;
esac

# The merge itself. `git merge-tree --write-tree` PRINTS A TREE even when the
# merge CONFLICTS — that tree holds the conflict markers, not a clean merge —
# so the FIRST LINE IS NOT THE VERDICT: the EXIT CODE is (rc=0 clean, rc=1 a
# conflict, rc>1 an error). Reading the shape of the first token instead of
# the rc is how a PR that GitHub reports as `mergeable=false` read as
# "merge-tree: clean".
MERGE_OUT=""
MERGE_RC=0
MERGE_OUT="$(git merge-tree --write-tree --messages "$BASE_REF" "$PR_HEAD" 2>&1)" || MERGE_RC=$?
MERGED_TREE="$(printf '%s\n' "$MERGE_OUT" | head -1)"
if [ "$MERGE_RC" -ne 0 ]; then
  fail "merge-tree reports a CONFLICT between ${BASE_REF} (${BASE_SHA:0:12}) and ${PR_HEAD:0:12} (rc=${MERGE_RC}) — the merge is NOT clean:
${MERGE_OUT}"
fi
if ! printf '%s' "$MERGED_TREE" | grep -Eq '^[0-9a-f]{40}$'; then
  fail "merge-tree did not produce a tree for ${BASE_REF} + ${PR_HEAD}:
${MERGE_OUT}"
fi
log "merge-tree: clean (tree ${MERGED_TREE:0:12})"

MERGED_COMMIT="$(git commit-tree "$MERGED_TREE" -p "$BASE_REF" -p "$PR_HEAD" \
  -m "gate-runtime: merged tree of ${BASE_REF} + PR#${PR}")"

WT="$WT_ROOT/gate-pr${PR}"
if [ -d "$WT" ]; then
  git worktree remove --force "$WT" 2>/dev/null || true
fi
git worktree add --detach "$WT" "$MERGED_COMMIT" >/dev/null 2>&1 \
  || fail "cannot create the isolated worktree at $WT"
log "worktree: $WT (commit ${MERGED_COMMIT:0:12})"

# A checkout of the BASE tree, used ONLY to answer one question: which of the
# selected test files exist on the base (a test the PR ADDED cannot be
# compared — it is judged on its own). It is not used to run the base suite
# here; that runs in the base worktree created by the lane itself.
BASE_REF_DIR="$WT_ROOT/gate-pr${PR}-basetree"
if [ -d "$BASE_REF_DIR" ]; then
  git worktree remove --force "$BASE_REF_DIR" 2>/dev/null || true
fi
git worktree add --detach "$BASE_REF_DIR" "$BASE_REF" >/dev/null 2>&1 || true
[ -d "$BASE_REF_DIR" ] || fail "cannot create the base-tree worktree at $BASE_REF_DIR"

# ── 3. the isolated venv ─────────────────────────────────────────────────────
# The interpreter must NOT be the live one. If it is, this script would install
# into the running agent's environment — refuse before that can happen.
if [ ! -x "$VENV/bin/python3" ]; then
  log "creating the isolated venv at $VENV"
  export UV_PYTHON_INSTALL_DIR UV_CACHE_DIR
  "$UV_BIN" venv --python 3.14 "$VENV" >/dev/null 2>&1 \
    || fail "cannot create the isolated venv at $VENV"
fi
VENV_PREFIX="$("$VENV/bin/python3" -c 'import sys;print(sys.prefix)')"
case "$VENV_PREFIX" in
  "$LIVE_VENV"|"$LIVE_VENV"/*) fail "the venv resolves to the LIVE runtime ($LIVE_VENV)" ;;
esac
[ "$("$VENV/bin/python3" -c 'import sys;print(sys.base_prefix)')" != "$LIVE_VENV" ] \
  || fail "the venv inherits the live runtime's site-packages"

cd "$WT" || fail "cannot enter $WT"
log "venv: $VENV (base $("$VENV/bin/python3" -c 'import sys;print(sys.base_prefix)'))"

# The dependency set must exist. `--locked` reproduces the exact set from uv.lock.
# The guard checks MORE than pytest: `aiohttp` is an `--extra all` member, and a venv
# that has pytest but NOT aiohttp makes the gateway tests die on IMPORT — which the
# gate's own summary parse reads as "0 failed" (the FALSE GREEN this gate exists to
# catch). Probing a module from the extra set is what forces the full sync.
if ! "$VENV/bin/python3" -c 'import pytest, aiohttp' >/dev/null 2>&1; then
  log "installing the locked dependency set (pytest included) into the isolated venv"
  export UV_PYTHON_INSTALL_DIR UV_CACHE_DIR
  export UV_PROJECT_ENVIRONMENT="$VENV"
  # The dependency set MUST match CI's (tests.yml:389): CI installs
  # `--extra all --group dev --extra anthropic --extra mistral --extra fal
  #  --extra modal --extra daytona --extra parallel-web --extra keychain`.
  # Installing ONLY `--group dev` left `aiohttp` (an `all` extra member) out of the
  # venv, so tests/gateway/test_kanban_notifier_served_apiserver_wake.py died on
  # IMPORT — which the gate's own parse reported as "0 failed" (a FALSE GREEN).
  "$UV_BIN" sync --locked --python 3.14 --extra all --group dev --extra anthropic \
    --extra mistral --extra fal --extra modal --extra daytona --extra parallel-web \
    --extra keychain --no-install-project \
    >/dev/null 2>&1 || fail "uv sync --locked failed"
fi
"$VENV/bin/python3" -c 'import pytest' >/dev/null 2>&1 \
  || fail "pytest is still missing from the isolated venv"
PYTEST_VERSION="$("$VENV/bin/python3" -c 'import pytest;print(pytest.__version__)')"
log "pytest: ${PYTEST_VERSION} (isolated)"

# ── 4. classify the lanes with the repo's own classifier ─────────────────────
LANES="$(printf '%s\n' "$CHANGED_FILES" | /usr/local/bin/python3 scripts/ci/classify_changes.py 2>/dev/null)"
[ -n "$LANES" ] || fail "the change classifier produced no lanes"
log "lanes: $(printf '%s' "$LANES" | grep -c '=true') selected"
printf '%s\n' "$LANES" | grep '=true' | sed 's/^/[gate]   lane /'

lane_true() { printf '%s\n' "$LANES" | grep -q "^$1=true$"; }

# ── 5. run the lanes ─────────────────────────────────────────────────────────
CHECKS_PASSED=0
CHECKS_FAILED=0
CHECKS_SKIPPED=0
LANE_SUMMARY=""
LOG_DIR="${GATE_LOG_DIR:-/opt/data/scripts/gate-runtime/logs}"
mkdir -p "$LOG_DIR"

record() { # record <status> <lane> <detail>
  local st="$1" lane="$2" detail="$3"
  case "$st" in
    pass) CHECKS_PASSED=$((CHECKS_PASSED+1)) ;;
    fail) CHECKS_FAILED=$((CHECKS_FAILED+1)) ;;
    skip) CHECKS_SKIPPED=$((CHECKS_SKIPPED+1)) ;;
  esac
  LANE_SUMMARY="${LANE_SUMMARY}${lane}=${st} (${detail})"$'\n'
  printf '[gate] %-8s %s — %s\n' "$st" "$lane" "$detail"
}

# The vars every lane runs WITHOUT.
#
# PYTHONPATH: the live runtime's launcher puts /opt/hermes on sys.path[0],
# which would make the suite import the INSTALLED runtime instead of the tree
# under test.
# HERMES_KANBAN_*: the pins of the LIVE board (HERMES_KANBAN_DB -> the board
# this very run lives in). A test or a tool that reads them writes into the
# LIVE board — the incident of 2026-11-10, a board of 694 tasks for 1 — and
# GitHub Actions carries none of them, so inheriting them makes this local
# gate LESS faithful to the CI than a clean environment would be. The list is
# read from the environment itself, so a var added later is dropped too.
GATE_UNSET=(-u PYTHONPATH -u HERMES_PYTHONPATH)
while IFS= read -r _unset_name; do
  case "$_unset_name" in
    HERMES_KANBAN_*) GATE_UNSET+=(-u "$_unset_name") ;;
  esac
done < <(compgen -v)

# The environment every lane runs in: PYTHONPATH is CLEARED so the suite
# imports the tree under test and never the installed runtime.
gate_env() {
  env "${GATE_UNSET[@]}" \
      HOME="${GATE_HOME:-/opt/data/profiles/devops/home}" \
      TZ=UTC LANG=C.UTF-8 PYTHONHASHSEED=0 PYTHONUTF8=1 \
      "$@"
}

# ── lane: python ─────────────────────────────────────────────────────────────
if lane_true python; then
  # The test files this diff can possibly change the outcome of:
  #   * the test files the PR itself added or modified;
  #   * the test files that IMPORT a module the PR changed — a change to
  #     `hermes_cli/kanban_db_dispatch.py` is measured by the 45 test files
  #     that import it, not by the 7639 test files of the repository.
  # The count therefore DEPENDS ON THE DIFF (the gate reports it).
  PY_TEST_FILES="$(printf '%s\n' "$CHANGED_FILES" | grep -E '^tests/.*\.py$' || true)"
  PY_SRC_FILES="$(printf '%s\n' "$CHANGED_FILES" | grep -E '\.py$' | grep -v '^tests/' || true)"

  PY_IMPORTED=""
  for src in $PY_SRC_FILES; do
    mod="$(basename "$src" .py)"
    hit="$(grep -rlE "(^|[[:space:]])(from|import)[[:space:]].*${mod}" tests \
            --include='test_*.py' 2>/dev/null || true)"
    [ -n "$hit" ] && PY_IMPORTED="$PY_IMPORTED
$hit"
  done

  PY_SELECTION="$(printf '%s\n' $PY_TEST_FILES $PY_IMPORTED | sed '/^$/d' | sort -u)"
  if [ -z "$PY_SELECTION" ]; then
    record skip "python/tests" "no test file imports a module the diff changed (nothing to measure)"
  else
    N_PY="$(printf '%s\n' "$PY_SELECTION" | grep -c .)"
    log "python lane: ${N_PY} test file(s) selected from the diff"
    PY_LOG="$LOG_DIR/pr${PR}-python.log"

    # The repo's CANONICAL runner, not a raw `pytest` call.
    #
    # CI runs `scripts/run_tests.sh`, which spawns ONE subprocess PER TEST FILE
    # (`scripts/run_tests_parallel.py`). That per-file isolation is load-bearing:
    # a single-process `pytest` over many files leaks module state between them
    # and produces failures that do not exist under CI (MEASURED on this host:
    # the same 45 files give 19 failures in ONE process and 0 failures under
    # the canonical runner, on the SAME tree and the SAME interpreter).
    # A local gate that does not use the canonical runner therefore measures a
    # different thing than CI — and would report a red that CI never sees.
    #
    # `HERMES_PYTHON` is the runner's documented hook: it is honoured when the
    # interpreter it points at has pytest, which is exactly our isolated venv.
    run_python_lane() { # run_python_lane <worktree> <file-list> <log>
      local wtd="$1" files="$2" out="$3"
      # The same vars the other lanes drop: the suite must not import the
      # installed runtime, and it must not write into the LIVE board.
      ( cd "$wtd" && env "${GATE_UNSET[@]}" \
          HERMES_PYTHON="$VENV/bin/python3" \
          HERMES_TEST_WORKERS="${GATE_WORKERS:-16}" \
          bash scripts/run_tests.sh $files ) >"$out" 2>&1
    }
    # The SET of FILES that failed, as the runner itself reports it.
    #
    # The verdict must never come from a count of failed ASSERTIONS: a test
    # file that dies in the IMPORT produces ZERO failed assertions and is
    # still a failed file (MEASURED: 81 of the 89 files of a PR died in the
    # import and the lane still reported a green).
    #
    # The runner reports a failing file in four places, and the union of the
    # four IS the set:
    #   * the `--- <file> ---` block of its "Failure output" section;
    #   * its own `Failed: <file>` banner;
    #   * the "N files where no tests ran" list;
    #   * pytest's short summary (`FAILED <file>::<test>`).
    #
    # Every read is binary-safe: the log of a real run holds tens of
    # thousands of NUL bytes (a subprocess wrote binary output) and `grep`
    # treats such a file as binary and prints NOTHING at all.
    py_failed_files() { # py_failed_files <log> -> one failing FILE per line
      tr -d '\000' <"$1" 2>/dev/null | awk '
        /^--- [^ ]+\.py ---$/ { print $2; next }
        /^FAILED [^ ]+\.py::/ { p = $2; sub(/::.*$/, "", p); print p; next }
        /^=== [0-9]+ files where no tests ran/ { mode = "list"; next }
        /^=== .*FLAKY files/ { mode = "list"; next }
        /^=== / { mode = "" }
        mode == "list" {
          if ($0 ~ /^  [^ ]+\.py$/) { print substr($0, 3); next }
          if ($0 ~ /^[[:space:]]*$/) next
          mode = ""
        }
        {
          if (match($0, /Failed: [^ ]+\.py /)) {
            p = substr($0, RSTART + 8); sub(/ .*$/, "", p); print p
          }
        }
      ' | sort -u
    }

    run_python_lane "$WT" "$PY_SELECTION" "$PY_LOG" || true
    # The runner's log can contain tens of thousands of NUL bytes (a
    # subprocess wrote binary output), and `grep` treats such a file as
    # binary: it prints NOTHING on stdout. Every read of the log is
    # therefore binary-safe (`grep -a`, or the NULs stripped first) —
    # MEASURED: without it the summary AND the failing set came back EMPTY,
    # the differential compared an empty set with an empty set, and the lane
    # printed a PASS over 120 files that never ran.
    PY_SUMMARY="$(grep -aE '^=== Summary' "$PY_LOG" 2>/dev/null | tail -1)"
    PY_PASSED="$(printf '%s' "$PY_SUMMARY" | sed -n 's/.*[^0-9]\([0-9]\+\) tests passed.*/\1/p')"
    PY_PASSED="${PY_PASSED:-0}"
    # The runner's OWN count of failed FILES ("FAILED: 120 of 270 files").
    # It is NOT the verdict — the verdict is the SET below — but it is the
    # cross-check of that set: a set smaller than this count means the
    # parser missed failures, and that is a RED, never a green.
    PY_FAILED_FILES="$(grep -aE '^=== Summary' "$PY_LOG" 2>/dev/null \
      | sed -n 's/.*FAILED: \([0-9]\+\) of \([0-9]\+\) files.*/\1/p' | tail -1)"
    PY_FAILED_FILES="${PY_FAILED_FILES:-0}"
    log "python lane (canonical runner): ${PY_SUMMARY:-no summary}"

    # The SET of failing FILES — the runner's own report, never a count of
    # failed assertions.
    PY_HEAD_FAILS="$(py_failed_files "$PY_LOG")"
    N_HEAD_FAIL="$(printf '%s\n' "$PY_HEAD_FAILS" | grep -c . || true)"

    if [ -z "$PY_SUMMARY" ]; then
      # The lane could not be measured: there is no summary to read. A gate
      # that cannot measure must not report a green.
      record fail "python/tests" "the runner produced no summary — the lane could not be measured — see $PY_LOG"
      tail -25 "$PY_LOG" | sed 's/^/[gate]   | /'
    elif [ "${N_HEAD_FAIL}" -lt "${PY_FAILED_FILES}" ]; then
      # The runner says N files failed and the parsed set is smaller: the
      # parser lost failures. That is a red, not a green.
      record fail "python/tests" "the failing-file set (${N_HEAD_FAIL}) is smaller than the runner's own count of failed files (${PY_FAILED_FILES}) — the parser missed failures — see $PY_LOG"
      tail -25 "$PY_LOG" | sed 's/^/[gate]   | /'
    elif [ "${N_HEAD_FAIL}" -eq 0 ]; then
      record pass "python/tests" "${N_PY} file(s), ${PY_PASSED} test(s) passed, 0 file(s) failed"
    else
      # Red on the head side. Is it red on the base side too?
      #
      # The verdict is DIFFERENTIAL, never a raw count: a failure that also
      # fails on the base is PRE-EXISTING (a property of the base tree or of
      # this host), not of the diff under review. The comparison is by the SET
      # of failing FILES, never by the count, and the base side runs the
      # SAME files with the SAME interpreter and the SAME isolated venv — the
      # only difference is the tree.
      #
      # A test file the PR ADDED does not exist on the base: it cannot be
      # compared, so it is judged on its own (it must pass).
      PY_BASE_SELECTION="$(printf '%s\n' "$PY_SELECTION" | while read -r f; do
          [ -n "$f" ] || continue
          if [ -f "$BASE_REF_DIR/$f" ]; then printf '%s\n' "$f"; fi
        done)"
      # The test files the PR ADDED (they are not on the base, so the base
      # side never ran them): a failure in one of them is this PR's own.
      PY_OWN_FILES="$(printf '%s\n' "$PY_TEST_FILES" | while read -r f; do
          [ -n "$f" ] || continue
          if [ ! -f "$BASE_REF_DIR/$f" ]; then printf '%s\n' "$f"; fi
        done)"
      BASE_WT="$WT_ROOT/gate-pr${PR}-base"
      if [ -d "$BASE_WT" ]; then
        git worktree remove --force "$BASE_WT" 2>/dev/null || true
      fi
      git worktree add --detach "$BASE_WT" "$BASE_REF" >/dev/null 2>&1 || true
      PY_BASE_LOG="$LOG_DIR/pr${PR}-python-base.log"
      if [ -d "$BASE_WT" ] && [ -n "$PY_BASE_SELECTION" ]; then
        run_python_lane "$BASE_WT" "$PY_BASE_SELECTION" "$PY_BASE_LOG" || true
        git worktree remove --force "$BASE_WT" 2>/dev/null || true
        PY_BASE_FAILS="$(py_failed_files "$PY_BASE_LOG")"
        # REGRESSIONS = fail on the head side AND NOT on the base side.
        PY_REGRESSIONS="$(comm -23 <(printf '%s\n' "$PY_HEAD_FAILS") <(printf '%s\n' "$PY_BASE_FAILS") | grep -c . || true)"
        # The PR's OWN test files (the ones it added): a failure in one of
        # them is this PR's own regression.
        PY_OWN_FAILS="$(printf '%s\n' "$PY_HEAD_FAILS" | grep -F -x -f <(printf '%s\n' "$PY_OWN_FILES") | grep -c . || true)"
        # The union, so a file that is both a regression and one of the PR's
        # own test files is counted once.
        PY_NEW_FAILS="$(comm -23 <(printf '%s\n' "$PY_HEAD_FAILS") <(printf '%s\n' "$PY_BASE_FAILS") \
          | cat - <(printf '%s\n' "$PY_HEAD_FAILS" | grep -F -x -f <(printf '%s\n' "$PY_OWN_FILES")) | sort -u)"
        TOTAL_REG="$(printf '%s\n' "$PY_NEW_FAILS" | grep -c . || true)"
        if [ "${TOTAL_REG}" -eq 0 ]; then
          record pass "python/tests" "${N_PY} file(s): ${N_HEAD_FAIL} failing file(s), ALL pre-existing on the base (0 regressions)"
        else
          record fail "python/tests" "${N_PY} file(s): ${TOTAL_REG} regression(s) (${PY_REGRESSIONS} new + ${PY_OWN_FAILS} in the PR's own tests) — see $PY_LOG"
          printf '%s\n' "$PY_NEW_FAILS" | sed 's/^/[gate]   NEW  /'
        fi
      else
        record fail "python/tests" "${N_PY} file(s): ${N_HEAD_FAIL} failing file(s) and the base side could not be measured — see $PY_LOG"
        tail -25 "$PY_LOG" | sed 's/^/[gate]   | /'
      fi
    fi
  fi

  # The repo's own lint gate (the same command lint.yml runs).
  #
  # `scripts/check` judges the DIFF against --base, so its `health` ratchet is
  # already scoped to the PR. Its `ruff` half, however, runs over the WHOLE
  # tree: a red that lives in a file the PR never touched is PRE-EXISTING and
  # must not be reported as this PR's failure. The proof (the method the repo's
  # own reference documents) is to run the gate with the BASE's bytes of the
  # changed files in place and compare the finding LISTS — a finding present on
  # both sides is pre-existing; a finding only on the head side is the PR's.
  LINT_LOG="$LOG_DIR/pr${PR}-lint.log"
  BASE_LINT_LOG="$LOG_DIR/pr${PR}-lint-base.log"
  # The findings of EVERY check, keyed by CONTENT and not by LINE NUMBER.
  #
  # A `scripts/check` report prints a section per check that FAILED (plus one
  # for `health`, which always reports its advisories):
  #     === <name> (ok|failed) ===
  # Only the `ruff` section was parsed before, so the other fourteen checks
  # were INVISIBLE to the differential: a guard that fails only on the head
  # side (the `no-tmp` mutation, MEASURED) read as "0 new findings" — a
  # FALSE GREEN, the exact class this gate exists to catch.
  #
  # Two kinds of key come out of this:
  #     FAILED<TAB><check>   the checks that failed in this log
  #     <check><TAB><key>    one content key per finding
  # A finding's identity is the CHECK, the FILE and the MESSAGE: a LINE
  # NUMBER is not part of it (a finding that MOVES because the PR added
  # lines above it is the SAME finding), and neither is the absolute path
  # of the tree it was found in (the two sides are two different trees).
  #
  # Only a FAILED section carries findings. An `(ok)` section is the report
  # of a check that PASSED — the `health` advisories — and its content is
  # not a finding of this PR.
  lint_findings() { # lint_findings <log> <tree-root> -> one content key per finding
    local log="$1" root="$2" sect=0
    # A `scripts/check` report carries its findings inside a `=== ... ===`
    # section; a bare `ruff check` report carries them nowhere else. Which one
    # this is decides whether the log is parsed whole or by section.
    if grep -aqE '^=== ' "$log" 2>/dev/null; then sect=1; fi
    tr -d '\000' <"$log" 2>/dev/null | awk -v sect="$sect" -v root="$root" '
      function flush() {
        if (rule != "") print "ruff\t" rule "\t" msg "\t" code
        rule = ""; msg = ""; code = ""; want = ""
      }
      function generic() {
        # One finding line of a non-ruff check -> one content key.
        line = $0
        sub(/^[[:space:]]+/, "", line)
        sub(/[[:space:]]+$/, "", line)
        if (line == "") return
        if (line ~ /^(scripts\/check: [0-9]+ checks|advisory|warning|WARNING)/) return
        # the two sides are two different trees: the root is not a finding
        if (root != "") {
          p = index(line, root)
          while (p > 0) {
            line = substr(line, 1, p - 1) "<tree>" substr(line, p + length(root))
            p = index(line, root)
          }
        }
        # a line number is not part of the identity of a finding
        gsub(/:[0-9]+/, "", line)
        gsub(/[[:space:]]+/, " ", line)
        # a finding line starts with a file-like token; the footers of the
        # guards (prose, and a count of what was flagged) do not
        tok = line
        sub(/[[:space:]:].*$/, "", tok)
        if (tok !~ /[.\/]/) return
        if (tok ~ /^[0-9.]+$/) return
        print check "\t" line
      }
      BEGIN { if (sect == 0) { inruff = 1; parsing = 1 } }
      /^=== / {
        # a section header: `=== <name> (ok|failed) ===`
        check = $2
        label = $3
        gsub(/[()]/, "", label)
        parsing = (label == "failed")
        if (parsing) print "FAILED\t" check
        inruff = (check == "ruff" && parsing)
        flush()
        next
      }
      inruff == 1 && /^[A-Z][A-Z0-9]*[0-9]+ (\[(\*|unsafe)\])? / {
        flush()
        rule = $1
        msg = $0
        sub(/^[A-Z][A-Z0-9]*[0-9]+ (\[(\*|unsafe)\])? /, "", msg)
        next
      }
      inruff == 1 && /^ *--> [^:]+:[0-9]+:[0-9]+$/ {
        loc = $0
        sub(/^ *--> /, "", loc)
        n = split(loc, a, ":")
        want = a[n - 1]
        next
      }
      inruff == 1 && /^ *[0-9]+ [|] / {
        num = $1
        c = $0
        sub(/^ *[0-9]+ [|] /, "", c)
        sub(/^[/|] /, "", c)
        if (want != "" && num == want && code == "") code = c
        next
      }
      inruff == 1 { next }
      sect == 1 && parsing == 1 { generic(); next }
      END { flush() }
    ' | sort -u
  }

  if ! gate_env "$VENV/bin/python3" scripts/check --base "$BASE_REF" >"$LINT_LOG" 2>&1; then
    # Red on the head side: is it red on the base side too?
    BASE_WT="$WT_ROOT/gate-pr${PR}-base"
    if [ -d "$BASE_WT" ]; then
      git worktree remove --force "$BASE_WT" 2>/dev/null || true
    fi
    git worktree add --detach "$BASE_WT" "$BASE_REF" >/dev/null 2>&1 || true
    if [ -d "$BASE_WT" ]; then
      ( cd "$BASE_WT" && gate_env "$VENV/bin/python3" scripts/check --base "$BASE_REF" ) \
        >"$BASE_LINT_LOG" 2>&1 || true
      git worktree remove --force "$BASE_WT" 2>/dev/null || true
    fi
    HEAD_F="$(lint_findings "$LINT_LOG" "$WT")"
    BASE_F="$(lint_findings "$BASE_LINT_LOG" "$BASE_WT")"
    # The checks that FAILED on each side, and the findings of the failed
    # sections — the two halves of the differential.
    HEAD_FAILED="$(printf '%s\n' "$HEAD_F" | grep '^FAILED' | cut -f2 | grep . | sort -u)"
    BASE_FAILED="$(printf '%s\n' "$BASE_F" | grep '^FAILED' | cut -f2 | grep . | sort -u)"
    HEAD_KEYS="$(printf '%s\n' "$HEAD_F" | grep -v '^FAILED' | grep . | sort -u)"
    BASE_KEYS="$(printf '%s\n' "$BASE_F" | grep -v '^FAILED' | grep . | sort -u)"
    # A check that fails on the head side and NOT on the base side is this
    # PR's regression, whatever the check's own report format is.
    NEW_CHECKS="$(comm -23 <(printf '%s\n' "$HEAD_FAILED") <(printf '%s\n' "$BASE_FAILED") | grep -c . || true)"
    # A finding that is on the head side and not on the base side is this
    # PR's regression. A finding on BOTH sides is pre-existing.
    NEW_F="$(comm -23 <(printf '%s\n' "$HEAD_KEYS") <(printf '%s\n' "$BASE_KEYS") | grep -c . || true)"
    if ! grep -aqE '^scripts/check: [0-9]+ checks' "$LINT_LOG" 2>/dev/null; then
      # The head side did not complete: it was NOT measured, so no finding
      # can be called new. A green over an unmeasured lane is a false green.
      record fail "python/lint" "the head side could not be measured (scripts/check did not complete) — see $LINT_LOG"
      tail -20 "$LINT_LOG" | sed 's/^/[gate]   | /'
    elif ! grep -aqE '^scripts/check: [0-9]+ checks' "$BASE_LINT_LOG" 2>/dev/null; then
      # The base side did not complete: it was NOT measured. Reporting the
      # head findings as "new" would blame the PR for a failure of the
      # tooling — a FALSE red.
      record fail "python/lint" "the base side could not be measured (scripts/check did not complete on the base) — see $BASE_LINT_LOG"
      tail -20 "$BASE_LINT_LOG" | sed 's/^/[gate]   | /'
    elif [ "${NEW_CHECKS:-0}" -gt 0 ] || [ "${NEW_F:-0}" -gt 0 ]; then
      # Red on the head side and NOT (only) on the base side: this PR's
      # regression. The detail names BOTH the checks and the findings, so a
      # new lint regression can never read as "pre-existing".
      record fail "python/lint" "scripts/check: ${NEW_F} new finding(s); ${NEW_CHECKS} check(s) fail on the head and not on the base — see $LINT_LOG"
      comm -23 <(printf '%s\n' "$HEAD_FAILED") <(printf '%s\n' "$BASE_FAILED") | sed 's/^/[gate]   CHECK /'
      comm -23 <(printf '%s\n' "$HEAD_KEYS") <(printf '%s\n' "$BASE_KEYS") | sed 's/^/[gate]   NEW /'
    else
      record pass "python/lint" "scripts/check red on BOTH base and head (pre-existing, 0 new findings)"
    fi
  else
    record pass "python/lint" "scripts/check green"
  fi
else
  record skip "python/tests" "lane not selected by the classifier"
fi

# ── lane: scan (supply-chain critical patterns) ──────────────────────────────
if lane_true scan; then
  SCAN_SCRIPT=""
  for cand in scripts/ci/scan_supply_chain.py scripts/ci/supply_chain_scan.py \
               scripts/scan_supply_chain.py scripts/supply_chain_audit.py; do
    [ -f "$cand" ] && { SCAN_SCRIPT="$cand"; break; }
  done
  if [ -z "$SCAN_SCRIPT" ]; then
    record skip "scan" "no supply-chain scanner script found in the repo"
  else
    # The scanner judges the DIFF base...head and needs the two SHAs plus a
    # RUNNER_TEMP to write its reports into — the same contract CI gives it.
    SCAN_LOG="$LOG_DIR/pr${PR}-scan.log"
    export RUNNER_TEMP="$LOG_DIR/runner-temp"
    mkdir -p "$RUNNER_TEMP"
    export _HERMES_PR_BASE_SHA="$PR_BASE"
    export _HERMES_PR_HEAD_SHA="$PR_HEAD"
    export GITHUB_OUTPUT="$LOG_DIR/pr${PR}-scan-output.txt"
    : >"$GITHUB_OUTPUT"
    SCAN_RC=0
    for sub in patterns dependency-bounds; do
      if ! gate_env "$VENV/bin/python3" "$SCAN_SCRIPT" "$sub" >>"$SCAN_LOG" 2>&1; then
        SCAN_RC=1
      fi
    done
    if [ "$SCAN_RC" -eq 0 ]; then
      FOUND="$(grep -c 'found=true' "$GITHUB_OUTPUT" 2>/dev/null || true)"
      record pass "scan" "$SCAN_SCRIPT green (${FOUND} critical finding(s))"
    else
      record fail "scan" "$SCAN_SCRIPT reported a critical pattern — see $SCAN_LOG"
      tail -20 "$SCAN_LOG" | sed 's/^/[gate]   | /'
    fi
  fi
else
  record skip "scan" "lane not selected by the classifier"
fi

# ── lane: frontend ───────────────────────────────────────────────────────────
if lane_true frontend; then
  if ! command -v npm >/dev/null 2>&1; then
    record skip "frontend" "npm not available on this host"
  else
    record skip "frontend" "the JS lane needs a node install of the workspace (not built here)"
  fi
else
  record skip "frontend" "lane not selected by the classifier"
fi

# ── lane: rust ───────────────────────────────────────────────────────────────
if lane_true rust; then
  if ! command -v cargo >/dev/null 2>&1; then
    record skip "rust" "cargo not available on this host"
  else
    record skip "rust" "the rust lane needs a cargo toolchain build of the crate"
  fi
else
  record skip "rust" "lane not selected by the classifier"
fi

# ── lane: site (the docs site) ──────────────────────────────────────────────
if lane_true site; then
  # The CI job (`docs-site`) installs the website's npm toolchain and builds
  # Docusaurus. Neither the toolchain nor the build is on this host, and a
  # half-built site would measure something CI never measures — so the lane
  # is reported as SKIPPED, with its reason, and is never counted as a pass.
  record skip "site" "the docs-site job needs the website's npm toolchain and the Docusaurus build (not installed on this host)"
else
  record skip "site" "lane not selected by the classifier"
fi

# Every lane the classifier selected must be ACCOUNTED FOR. A lane that is
# selected and never recorded disappears from the summary, and the reader
# cannot tell "not applicable" from "not implemented here" — the `site` lane
# read as if the PR touched no docs at all. Every lane this gate does not
# implement is therefore reported as SKIPPED, with its reason.
for _lane in $(printf '%s\n' "$LANES" | grep '=true' | cut -d= -f1 | sort -u); do
  case "$_lane" in
    python|scan|frontend|rust|site) continue ;;
  esac
  record skip "$_lane" "the lane is selected by the classifier but this local gate does not implement it (the CI job for it is not reproduced here)"
done

# ── 6. the verdict ───────────────────────────────────────────────────────────
TOTAL_CHECKS=$((CHECKS_PASSED+CHECKS_FAILED))
if [ "$CHECKS_FAILED" -eq 0 ] && [ "$CHECKS_PASSED" -gt 0 ]; then
  VERDICT="success"; EXIT=0
elif [ "$CHECKS_PASSED" -eq 0 ]; then
  VERDICT="error";   EXIT=1
else
  VERDICT="failure"; EXIT=1
fi

SUMMARY="gate-local PR#${PR} head=${PR_HEAD:0:12}: ${CHECKS_PASSED} passed, ${CHECKS_FAILED} failed, ${CHECKS_SKIPPED} skipped (${TOTAL_CHECKS} checks ran)"
log "verdict: ${VERDICT} — ${SUMMARY}"

# ── 7. the live venv must be byte-identical ─────────────────────────────────
if [ -n "$LIVE_MTIME_BEFORE" ]; then
  LIVE_MTIME_AFTER="$(stat -c %Y "$LIVE_VENV")"
  LIVE_CFG_AFTER="$(sha256sum "$LIVE_VENV/pyvenv.cfg" | cut -d' ' -f1)"
  if [ "$LIVE_MTIME_BEFORE" != "$LIVE_MTIME_AFTER" ] || [ "$LIVE_CFG_BEFORE" != "$LIVE_CFG_AFTER" ]; then
    log "FATAL: the LIVE venv changed during the gate"
    VERDICT="error"; EXIT=2
  else
    log "live venv untouched (mtime ${LIVE_MTIME_AFTER}, pyvenv.cfg ${LIVE_CFG_AFTER:0:12})"
  fi
fi

# ── 8. publish the status ────────────────────────────────────────────────────
if [ "$PUBLISH_STATUS" -eq 1 ]; then
  STATUS_JSON="$(printf '%s' "$PR_JSON" | /usr/local/bin/python3 -c '
import json,sys
d=json.load(sys.stdin)
print(d["head"]["repo"]["full_name"], d["head"]["sha"])
')"
  STATUS_REPO="$(printf '%s' "$STATUS_JSON" | cut -d' ' -f1)"
  STATUS_SHA="$(printf '%s' "$STATUS_JSON" | cut -d' ' -f2)"
  log "publishing the status '${STATUS_CONTEXT}' on ${STATUS_REPO}@${STATUS_SHA:0:12}"
  if GH_API -X POST \
      -H "Content-Type: application/json" \
      -d "$(printf '%s' "$SUMMARY" | /usr/local/bin/python3 -c '
import json,sys
print(json.dumps({"state":sys.argv[1],"context":sys.argv[2],"description":sys.argv[3][:140]}))
' "$VERDICT" "$STATUS_CONTEXT" "$SUMMARY")" \
      "https://api.github.com/repos/${STATUS_REPO}/statuses/${STATUS_SHA}" \
      >/dev/null 2>&1; then
    log "status published"
  else
    # The commit-status endpoint needs the `statuses:write` scope. A PAT that
    # can open a PR but not write a status gets 403 there ("Resource not
    # accessible by personal access token"), while the PR-comment endpoint
    # works. The verdict must reach the PR either way, so fall back to a
    # comment and say which surface carried it.
    log "the commit status was refused (it needs the statuses:write scope); falling back to a PR comment"
    COMMENT_BODY="$(printf '%s\n' "$LANE_SUMMARY" | sed '/^$/d' | /usr/local/bin/python3 -c '
import sys
rows = [l.rstrip("\n") for l in sys.stdin if l.strip()]
if not rows:
    sys.exit(0)
print("**gate-local** — verdict: **%s** (%d check(s) ran)." % (sys.argv[1], len(rows)))
print()
print("| lane | detail |")
print("|---|---|")
for r in rows:
    lane, _, detail = r.partition("=")
    print("| `%s` | %s |" % (lane, detail.replace("|", "\\|")))
' "$VERDICT")"
    if GH_API -X POST \
        -H "Content-Type: application/json" \
        -d "$(printf '%s' "$COMMENT_BODY" | /usr/local/bin/python3 -c '
import json,sys
print(json.dumps({"body":sys.stdin.read()}))
')" \
        "https://api.github.com/repos/${STATUS_REPO}/issues/${PR}/comments" \
        >/dev/null 2>&1; then
      log "verdict published as a PR comment (context: ${STATUS_CONTEXT})"
    else
      log "WARNING: could not publish the verdict to the PR (the verdict above still stands)"
    fi
  fi
fi

# ── machine-readable summary ─────────────────────────────────────────────────
printf '\n'
printf 'GATE_RESULT pr=%s head=%s verdict=%s\n' "$PR" "$PR_HEAD" "$VERDICT"
printf 'GATE_CHECKS passed=%s failed=%s skipped=%s total=%s\n' \
  "$CHECKS_PASSED" "$CHECKS_FAILED" "$CHECKS_SKIPPED" "$TOTAL_CHECKS"
printf 'GATE_LIVE_VENV mtime=%s untouched=%s\n' \
  "${LIVE_MTIME_AFTER:-n/a}" "$([ "${LIVE_MTIME_BEFORE:-x}" = "${LIVE_MTIME_AFTER:-y}" ] && echo yes || echo no)"
printf 'GATE_LANES\n%s' "$LANE_SUMMARY"

exit "$EXIT"
