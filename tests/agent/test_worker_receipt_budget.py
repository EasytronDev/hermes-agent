"""The worker's receipt budget must outlast the owner's write patience.

The worker does NOT write the state.db: it asks the owner to, over RPC, and waits
for the receipt. The owner keeps retrying a contended write for its own patience
(``SessionDB._TRANSCRIPT_WRITE_PATIENCE_S`` -- 60 s -- for a transcript write,
``SessionDB._WRITE_PATIENCE_S`` -- 20 s -- for the generic one) -- a sibling
legitimately holds the lock for seconds (checkpoint at close, VACUUM, recovery,
FTS optimize). The worker used to wait 20 s for the receipt, so a foreign writer
holding the lock between the two turned a write the owner WOULD have completed into
a DEAD worker: ``worker_receipt_timeout`` -> ``finalize_turn: _persist_session
failed`` -> exit 1. The owner's write landed anyway; the turn was lost.

Both owner paths are covered, because both have the same shape: ``worker.persist``
lands in the owner's transcript write and ``worker.adopt`` -- which runs on EVERY
worker startup -- lands in the owner's generic write. A budget EQUAL to the owner's
patience is not enough either: the owner can land its write after its own deadline
(measured +0.79 s) and runs a tail before it replies.

These tests pin the relation and reproduce BOTH halves of it on the runtime's own
code: a real ``SessionDB``, the real owner write path
(``hermes_state_runtime.mutate_worker_execution`` -> ``apply_worker_receipt`` ->
``SessionDB._execute_write``, and ``hermes_state_runtime.adopt_worker_execution``
-> ``SessionDB._execute_write``) and the real ``agent.runtime_session_store.WorkerRPC``
over a real websocket. Only the gateway's ticket/claim/verify layer is left out --
it is not part of the defect.

The owner's patience is NOT scaled down: the owner's retry cycle (a 1 s busy-handler
timeout plus the jitter) does not scale, so a scaled patience would only make the
scenario unreliable. The scaled clock is the worker's PRE-FIX budget, which only has
to be shorter than the owner's completion: the owner completes about 6.5 s after
the lock is released, and the pre-fix budget is scaled to 5 s, well inside that.
"""

import json
import os
import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest

from agent import runtime_session_store as rss
from hermes_state import SessionDB
from hermes_state_runtime import (
    adopt_worker_execution, begin_runtime_epoch, mutate_worker_execution,
    register_worker_execution)

# The pre-fix worker budget (20 s), scaled down. It only has to be shorter than the
# owner's completion; the owner's own completion is measured inside the test.
_OLD_BUDGET_S = 5.0
# A foreign writer holds the write lock this long: past the pre-fix budget, well
# inside the owner's patience.
_HOLD_S = 6.0
# The pre-fix budgets, as literals: the invariant test asserts each one is NOT
# greater than the owner's patience for the write it covers. Equality is the defect.
_PRE_FIX_BUDGET_S = 20.0
_PRE_FIX_DEFAULT_BUDGET_S = 20.0
_ADOPTION_SECRET = 'receipt-budget-secret'


def _build_owner(path, monkeypatch, method='worker.persist'):
    """A real owner: a real SessionDB plus the real ``worker.persist`` write path."""
    from hermes_cli import gateway_client, gateway_runtime
    import hermes_cli.gateway_runtime_discovery as discovery
    from websockets.sync.server import serve

    db = SessionDB(path)
    db.create_session('s1', source='cli')
    epoch = begin_runtime_epoch(db, instance_id='receipt-budget')
    register_worker_execution(db, epoch=epoch, execution_id='w1', session_id='s1',
                              generation=0, kind='compute', adoption_secret=_ADOPTION_SECRET)
    state = {}

    def handler(ws):
        for raw in ws:
            request = json.loads(raw)
            if request.get('method') != method:
                ws.send(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': {'ok': True}}))
                continue
            params = request['params']
            try:
                if method == 'worker.persist':
                    result = mutate_worker_execution(
                        db, epoch=params['epoch'], execution_id=params['execution_id'],
                        session_id=params['session_id'], generation=params['generation'],
                        sequence=params['sequence'], operation=params['operation'],
                        payload=params['payload'])
                else:
                    # worker.adopt: the gateway uses the authority's epoch, not the
                    # worker's (the worker does not send one), and the adoption secret
                    # comes from the launch ticket -- both are the owner's here.
                    result = adopt_worker_execution(
                        db, epoch=epoch, execution_id=params['execution_id'],
                        session_id=params['session_id'], generation=params['generation'],
                        adoption_secret=_ADOPTION_SECRET)
            except Exception as exc:
                try:
                    ws.send(json.dumps({'jsonrpc': '2.0', 'id': request['id'],
                                        'error': {'code': -32000, 'message': str(exc)}}))
                except Exception:
                    pass
                state['owner_error'] = f'{type(exc).__name__}: {exc}'
                continue
            state['wrote_at'] = time.monotonic()
            try:
                ws.send(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': result}))
            except Exception:
                pass  # the worker already gave up and dropped the link
            state['replied_at'] = time.monotonic()

    server = serve(handler, '127.0.0.1', 0, subprotocols=['hermes-gateway-v1'])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.socket.getsockname()[1]
    endpoint = SimpleNamespace(api_origin=f'http://127.0.0.1:{port}', control_home=None)
    monkeypatch.setattr(gateway_runtime, 'discover_gateway_endpoint',
                        lambda home, timeout: SimpleNamespace(state='ready', endpoint=endpoint))
    monkeypatch.setattr(discovery, 'query_identify', lambda home, timeout: {'pid': -1})
    monkeypatch.setattr(gateway_client, '_session_ticket',
                        lambda home, endpoint, purpose: 'receipt-budget-ticket')
    return SimpleNamespace(db=db, epoch=epoch, state=state, server=server, path=path)


def _close(owner):
    owner.server.shutdown()
    owner.db.close()


def _hold_write_lock(db_path, hold_s, started):
    """A foreign writer holding the SQLite write lock, exactly like the retention job."""
    conn = sqlite3.connect(str(db_path), timeout=1.0, isolation_level=None)
    try:
        conn.execute('BEGIN IMMEDIATE')
        started.set()
        time.sleep(hold_s)  # health: allow HX013 -- the hold IS the behaviour: a foreign writer keeps the write lock
        conn.execute('COMMIT')
    finally:
        conn.close()


def _persist(rpc, owner):
    return rpc('worker.persist', epoch=owner.epoch, execution_id='w1', session_id='s1',
                generation=0, pid=os.getpid(), birth=1, sequence=1,
                operation='transcript.append',
                payload={'messages': [{'role': 'user', 'content': 'survived the lock'}]})


def _adopt(rpc):
    """The adopt call the worker makes on startup, on the scope the owner expects."""
    return rpc('worker.adopt', execution_id='w1', session_id='s1', generation=0,
                pid=os.getpid(), birth=1)


def _worker_status(db_path, execution_id='w1'):
    """The durable effect of the adopt write: the row's status goes registered -> running.

    Read on its own connection (the owner holds its own); WAL lets a reader see the
    committed write without taking the write lock.
    """
    conn = sqlite3.connect(str(db_path), timeout=1.0)
    try:
        row = conn.execute('SELECT status FROM worker_executions WHERE execution_id=?',
                           (execution_id,)).fetchone()
        return row[0] if row else None
    finally:
        conn.close()


@pytest.fixture
def owner(tmp_path, monkeypatch):
    built = _build_owner(tmp_path / 'state.db', monkeypatch)
    try:
        yield built
    finally:
        _close(built)


def test_the_receipt_budget_outlasts_the_owners_transcript_patience():
    """The invariant the fix is: the worker waits LONGER than the owner retries.

    A budget at or below the owner's patience still abandons writes the owner
    completes, so the relation itself is what is pinned here (and the constants
    cannot drift apart).
    """
    # The mirrored owner constants ARE the owner's live ones.
    assert rss._OWNER_TRANSCRIPT_WRITE_PATIENCE_S == SessionDB._TRANSCRIPT_WRITE_PATIENCE_S
    assert rss._OWNER_GENERIC_WRITE_PATIENCE_S == SessionDB._WRITE_PATIENCE_S
    # worker.persist lands in the owner's TRANSCRIPT write.
    assert rss._RECEIPT_BUDGET_S > SessionDB._TRANSCRIPT_WRITE_PATIENCE_S
    # The margin covers what the owner does around the write: the request hop, the
    # post-commit WAL checkpoint (0.34 s) and the bounded FTS merge (3.2 s), the
    # write landing after the owner's own deadline (+0.79 s), and the reply hop.
    assert rss._RECEIPT_BUDGET_S - SessionDB._TRANSCRIPT_WRITE_PATIENCE_S >= 5.0
    # worker.register and worker.adopt land in the owner's GENERIC write. EQUAL to
    # that patience is NOT enough -- the owner can land its write after its own
    # deadline and runs a tail before it replies -- so the relation is STRICT here.
    assert rss._RECEIPT_BUDGET_DEFAULT_S > SessionDB._WRITE_PATIENCE_S
    assert rss._RECEIPT_BUDGET_DEFAULT_S - SessionDB._WRITE_PATIENCE_S >= 5.0
    # The pre-fix budgets were not: one was SHORTER than the owner's patience and
    # the other was EQUAL to it. Both abandoned writes the owner completed.
    assert _PRE_FIX_BUDGET_S <= SessionDB._TRANSCRIPT_WRITE_PATIENCE_S
    assert _PRE_FIX_DEFAULT_BUDGET_S <= SessionDB._WRITE_PATIENCE_S


def test_the_worker_no_longer_abandons_a_write_the_owner_completes(tmp_path, monkeypatch):
    """BOTH halves of the defect, on the same scenario.

    With the OLD budget the worker raised ``worker_receipt_timeout`` and the turn
    died -- while the owner's write landed anyway, which is the whole defect: a
    write that WAS going to succeed killed the worker. With the budget the fix
    installs, the same write is RECEIVED.
    """
    real_budget = rss._RECEIPT_BUDGET_S

    def scenario(name, budget_s):
        built = _build_owner(tmp_path / name / 'state.db', monkeypatch)
        try:
            started = threading.Event()
            holder = threading.Thread(target=_hold_write_lock,
                                      args=(built.path, _HOLD_S, started), daemon=True)
            holder.start()
            assert started.wait(10.0), 'the foreign writer never took the lock'
            rpc = rss.WorkerRPC(tmp_path / name)
            monkeypatch.setattr(rss, '_RECEIPT_BUDGET_S', budget_s)
            try:
                result = _persist(rpc, built)
                outcome = ('RECEIPT', result)
            except TimeoutError as exc:
                outcome = ('TIMEOUT', str(exc))
            holder.join(timeout=20.0)
            # Did the owner's write land, even though the worker had given up?
            deadline = time.monotonic() + 30.0
            landed = []
            while time.monotonic() < deadline and not landed:
                try:
                    landed = [m.get('content') for m in built.db.get_messages('s1')]
                except Exception:
                    landed = []
                if not landed:
                    time.sleep(0.1)
            return outcome, landed, built.state
        finally:
            _close(built)

    (old_kind, old_detail), old_landed, old_state = scenario('old', _OLD_BUDGET_S)
    assert old_kind == 'TIMEOUT', f'the old budget must still abandon the write: {old_detail}'
    assert 'worker_receipt_timeout' in old_detail
    assert old_state.get('owner_error') is None, 'the owner must have completed the write'
    assert old_landed == ['survived the lock'], 'the owner write landed even though the worker died'

    (new_kind, new_detail), new_landed, new_state = scenario('new', real_budget)
    assert new_kind == 'RECEIPT', f'the fixed budget must receive the receipt: {new_detail}'
    assert new_detail['count'] == 1
    assert new_state.get('owner_error') is None
    assert new_landed == ['survived the lock']


def test_the_default_path_does_not_abandon_a_write_the_owner_completes(tmp_path, monkeypatch):
    """The SAME defect on the OTHER owner write path, with BOTH halves.

    ``worker.adopt`` -- which runs on EVERY worker startup -- lands in the owner's
    GENERIC write (20 s patience), and the pre-fix default budget was exactly 20 s.
    A budget EQUAL to the owner's patience is not enough: the owner can land its
    write after its own deadline (+0.79 s measured) and runs a tail before it
    replies, so the receipt arrives past the worker's budget and the worker dies
    on a write that SUCCEEDED.

    With the pre-fix budget the worker raises ``worker_receipt_timeout`` and the
    turn dies -- while the owner's write lands anyway. With the budget the fix
    installs, the same write is RECEIVED.
    """
    real_budget = rss._RECEIPT_BUDGET_DEFAULT_S
    # A successful adopt marks this process as a worker process (the runtime's
    # ``_worker_process`` global). That is the runtime's own behaviour, not the
    # defect under test, but it must not leak into the rest of the session.
    monkeypatch.setattr(rss, '_worker_process', False)

    def scenario(name, budget_s):
        built = _build_owner(tmp_path / f'{name}.db', monkeypatch, method='worker.adopt')
        try:
            started = threading.Event()
            holder = threading.Thread(target=_hold_write_lock,
                                      args=(built.path, _HOLD_S, started), daemon=True)
            holder.start()
            assert started.wait(10.0), 'the foreign writer never took the lock'
            rpc = rss.WorkerRPC(tmp_path)
            monkeypatch.setattr(rss, '_RECEIPT_BUDGET_DEFAULT_S', budget_s)
            try:
                result = _adopt(rpc)
                outcome = ('RECEIPT', result)
            except TimeoutError as exc:
                outcome = ('TIMEOUT', str(exc))
            finally:
                rpc.close()
            holder.join(timeout=20.0)
            # Did the owner's write land, even though the worker had given up? The
            # adopt write is the row's status going registered -> running.
            deadline = time.monotonic() + 30.0
            landed = None
            while time.monotonic() < deadline and landed != 'running':
                try:
                    landed = _worker_status(built.path)
                except Exception:
                    landed = None
                if landed != 'running':
                    time.sleep(0.1)
            return outcome, landed, built.state
        finally:
            _close(built)

    (old_kind, old_detail), old_landed, old_state = scenario('old', _OLD_BUDGET_S)
    assert old_kind == 'TIMEOUT', f'the old budget must still abandon the write: {old_detail}'
    assert 'worker_receipt_timeout' in old_detail
    assert old_state.get('owner_error') is None, 'the owner must have completed the write'
    assert old_landed == 'running', 'the owner write landed even though the worker died'

    (new_kind, new_detail), new_landed, new_state = scenario('new', real_budget)
    assert new_kind == 'RECEIPT', f'the fixed budget must receive the receipt: {new_detail}'
    assert new_state.get('owner_error') is None
    assert new_landed == 'running', 'the owner write landed'


def test_the_happy_path_still_answers_inside_the_budget(owner, monkeypatch):
    """An uncontended write is unaffected: same result, no stall."""
    rpc = rss.WorkerRPC(owner.path.parent)
    started = time.monotonic()
    result = _persist(rpc, owner)
    assert result['count'] == 1
    assert result['annotations'][0]['_row_id']
    assert time.monotonic() - started < _OLD_BUDGET_S, 'the uncontended write must not wait'
    assert [m['content'] for m in owner.db.get_messages('s1')] == ['survived the lock']


def test_a_dead_owner_is_still_detected_without_waiting_for_the_budget(tmp_path, monkeypatch):
    """A bigger budget must NOT delay the detection of an owner that is GONE.

    The closed socket is what tells the worker the owner died; the budget is only
    the backstop for an owner that stays connected and silent. The detection is
    measured, not assumed -- and it is measured with the REAL budget (75 s).
    """
    from websockets.sync.server import serve
    from hermes_cli import gateway_client, gateway_runtime
    import hermes_cli.gateway_runtime_discovery as discovery

    def handler(ws):
        for raw in ws:
            json.loads(raw)
            ws.close()  # the owner dies mid-call: no reply, the socket closes
            return

    server = serve(handler, '127.0.0.1', 0, subprotocols=['hermes-gateway-v1'])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.socket.getsockname()[1]
    endpoint = SimpleNamespace(api_origin=f'http://127.0.0.1:{port}', control_home=None)
    monkeypatch.setattr(gateway_runtime, 'discover_gateway_endpoint',
                        lambda home, timeout: SimpleNamespace(state='ready', endpoint=endpoint))
    monkeypatch.setattr(discovery, 'query_identify', lambda home, timeout: {'pid': -1})
    monkeypatch.setattr(gateway_client, '_session_ticket',
                        lambda home, endpoint, purpose: 'receipt-budget-ticket')
    try:
        rpc = rss.WorkerRPC(tmp_path)
        started = time.monotonic()
        with pytest.raises(Exception) as excinfo:
            _persist(rpc, SimpleNamespace(epoch=1))
        elapsed = time.monotonic() - started
        assert 'worker_receipt_timeout' not in str(excinfo.value)
        assert elapsed < _OLD_BUDGET_S, f'the closed socket must be detected at once, took {elapsed:.2f}s'
    finally:
        server.shutdown()
