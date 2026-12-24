"""The runtime epoch fences writers out of a store: only the profile's owner may advance it.

A peer that advanced the epoch of a LIVE profile fenced the live owner out of its own
``state.db``, and every one of the owner's writes then failed with ``stale_epoch`` (47 lane
crashes, 30 hours to diagnose).  These are the two directions of the guard: the peer is
refused and cannot bump at all, and the owner still advances the epoch and writes normally.
"""
import json
import os

import pytest

from hermes_state import SessionDB
import hermes_state_runtime as rt
from hermes_state_ownership import OWNERSHIP_LOCK_NAME


def _start_time(pid):
    """The fingerprint the gateway writes into its lock record: the same producer, so the
    same units the guard compares with."""
    from gateway.status import get_process_start_time
    return get_process_start_time(pid)


def _write_lock_record(home, pid):
    """The holder record a profile's owner publishes while it holds the lock."""
    record = {'pid': pid, 'kind': 'hermes-gateway', 'argv': ['hermes', 'gateway', 'run'],
              'start_time': _start_time(pid), 'hermes_home': str(home)}
    (home / OWNERSHIP_LOCK_NAME).write_text(json.dumps(record), encoding='utf-8')


@pytest.fixture
def live_peer():
    """The pid of a live process that is not this one: the peer that tried to bump the epoch.

    The test runner's own parent is a live foreign process by construction (the same
    idiom ``tests/hermes_cli/test_auth_lock_timeout_diagnosis.py`` uses), so no child
    is spawned and nothing has to be signalled: the guard reads the pid, never kills it.
    """
    pid = os.getppid()
    assert pid > 0 and pid != os.getpid()
    return pid


def _epoch_row(db):
    row = db._conn.execute('SELECT epoch, instance_id FROM runtime_epoch WHERE singleton=1').fetchone()
    return tuple(row) if row is not None else None


def test_a_peer_cannot_advance_a_live_profile_epoch(tmp_path, live_peer):
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('s', source='test')
        epoch = rt.begin_runtime_epoch(db, instance_id='owner')
        _write_lock_record(tmp_path, live_peer)  # ... and now a live process holds the profile
        with pytest.raises(rt.RuntimeStoreError) as exc:
            rt.begin_runtime_epoch(db, instance_id='fixture')
        assert exc.value.reason == 'permission_denied'
        assert exc.value.field == 'runtime_epoch'
        assert 'owned by pid' in exc.value.detail
        assert _epoch_row(db) == (epoch, 'owner')  # the bump is impossible: nothing moved
    finally:
        db.close()


def test_a_peer_cannot_bypass_the_guard_with_the_owners_instance_id(tmp_path, live_peer):
    db = SessionDB(tmp_path / 'state.db')
    try:
        epoch = rt.begin_runtime_epoch(db, instance_id='owner')
        _write_lock_record(tmp_path, live_peer)
        with pytest.raises(rt.RuntimeStoreError) as exc:
            rt.begin_runtime_epoch(db, instance_id='owner')  # the known instance id buys nothing
        assert exc.value.reason == 'permission_denied'
        assert _epoch_row(db) == (epoch, 'owner')
    finally:
        db.close()


def test_the_owner_advances_the_epoch_and_writes_normally(tmp_path):
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('s', source='test')
        _write_lock_record(tmp_path, os.getpid())  # this process holds the profile's lock
        epoch = rt.begin_runtime_epoch(db, instance_id='live-owner')
        assert epoch == 1
        assert _epoch_row(db) == (1, 'live-owner')
        admitted = rt.admit_session_input(db, epoch=epoch, principal_id='human', session_id='s',
                                          request_id='r', payload={'text': 'next'})
        assert admitted['status'] == 'queued'
    finally:
        db.close()


def test_a_stale_write_names_the_instance_that_bumped_the_epoch(tmp_path):
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('s', source='test')
        epoch = rt.begin_runtime_epoch(db, instance_id='owner')
        # The incident, reproduced: a peer bumped the epoch of a live profile.
        db._execute_write(lambda conn: conn.execute(
            'UPDATE runtime_epoch SET epoch=epoch+1, instance_id=? WHERE singleton=1', ('fixture',)))
        with pytest.raises(rt.RuntimeStoreError) as exc:
            rt.admit_session_input(db, epoch=epoch, principal_id='human', session_id='s',
                                   request_id='r', payload={'text': 'next'})
        assert exc.value.reason == 'stale_epoch'
        assert exc.value.field == 'runtime_epoch'
        assert 'fixture' in exc.value.detail  # WHO bumped the epoch
        assert str(epoch) in exc.value.detail  # and what this write expected
    finally:
        db.close()


def test_the_refusal_reaches_the_operator_through_the_wire(tmp_path, live_peer):
    """The detail must survive the wire, or the operator still reads a bare code.

    A refusal that only reaches the gateway's log leaves the worker that hit it with
    nothing: the worker's client prints ``Kanban owner refused: <reason>``, so the
    detail has to travel in the RPC frame's ``error.data`` and be printed beside it.
    """
    from gateway.session_controls import _refusal_data
    from hermes_cli.gateway_client import rpc_error

    db = SessionDB(tmp_path / 'state.db')
    try:
        epoch = rt.begin_runtime_epoch(db, instance_id='owner')
        _write_lock_record(tmp_path, live_peer)
        with pytest.raises(rt.RuntimeStoreError) as exc:
            rt.begin_runtime_epoch(db, instance_id='fixture')
        # The owner refuses: the frame carries the reason, the field and the detail.
        frame = {'code': 4001, 'message': exc.value.reason, 'data': _refusal_data(exc.value)}
        client_exc = rpc_error(frame)
        assert client_exc.data.get('reason') == 'permission_denied'
        assert client_exc.data.get('field') == 'runtime_epoch'
        assert 'owned by pid' in client_exc.data.get('detail', '')
        # And the client prints it beside the reason code.
        detail = client_exc.data.get('detail') if isinstance(getattr(client_exc, 'data', None), dict) else None
        printed = f'Kanban owner refused: {client_exc}' + (f': {detail}' if detail else '')
        assert 'permission_denied' in printed
        assert 'owned by pid' in printed
        assert _epoch_row(db) == (epoch, 'owner')  # and the bump still did not happen
    finally:
        db.close()
