"""A finished execution's read receipts are dead: the terminal fence closes on the marker.

A read receipt keeps a ``{read, op}`` marker instead of the payload it read -- the payload is
a pure projection of durable state, so it can be re-derived and does not have to be stored.
That marker has to follow the payload it replaced when the execution goes terminal, or the
fence opens: a late replay of a finished execution's read would be answered with a payload
instead of being refused ``stale_generation``.

A MUTATION receipt is the other half of the contract: its result is an acknowledgement, not a
projection, so it is never compacted and a finished execution still returns it.
"""
import json

import pytest

from hermes_state import SessionDB
from hermes_state_runtime import (RuntimeStoreError, begin_runtime_epoch,
                                  mutate_worker_execution, register_worker_execution)

MARKER = '{"read": true, "op": "compression.context"}'


def _worker_scope(db, session_id, execution_id='worker'):
    epoch = begin_runtime_epoch(db, instance_id='fixture')
    scope = {'epoch': epoch, 'execution_id': execution_id, 'session_id': session_id, 'generation': 0}
    register_worker_execution(db, epoch=epoch, execution_id=execution_id, session_id=session_id,
                              generation=0, kind='compute', adoption_secret='secret')
    return scope


def test_a_late_replay_of_a_read_receipt_is_refused_after_the_execution_finished(tmp_path):
    """The fence: a finished execution's read is not re-derivable, so the replay is refused."""
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('s', 'cli', system_prompt='P' * 5000)
        scope = _worker_scope(db, 's')

        mutate_worker_execution(db, **scope, sequence=1, operation='compression.context',
                                payload={'target': 's'})
        mutate_worker_execution(db, **scope, sequence=2, operation='execution.finish', payload={})

        with pytest.raises(RuntimeStoreError) as refused:
            mutate_worker_execution(db, **scope, sequence=1, operation='compression.context',
                                    payload={'target': 's'})
        assert 'stale_generation' in str(refused.value)
    finally:
        db.close()


def test_the_terminal_transition_retires_the_read_marker(tmp_path):
    """The marker follows the retirement of the payload it replaced."""
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('s', 'cli', system_prompt='P' * 5000)
        scope = _worker_scope(db, 's')

        mutate_worker_execution(db, **scope, sequence=1, operation='compression.context',
                                payload={'target': 's'})
        stored = db._read_all('SELECT result_json FROM worker_receipts WHERE sequence=1')
        assert json.loads(stored[0][0]) == {'read': True, 'op': 'compression.context'}

        mutate_worker_execution(db, **scope, sequence=2, operation='execution.finish', payload={})
        retired = db._read_all('SELECT result_json FROM worker_receipts WHERE sequence=1')
        assert json.loads(retired[0][0]) == {'retired': True}
    finally:
        db.close()


def test_a_finished_execution_refuses_its_read_even_when_the_marker_survived(tmp_path):
    """The fence does not rest on the retirement alone: an execution finished by an older
    server leaves the marker standing, and the read is still refused."""
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('s', 'cli', system_prompt='P' * 5000)
        scope = _worker_scope(db, 's')

        mutate_worker_execution(db, **scope, sequence=1, operation='compression.context',
                                payload={'target': 's'})
        mutate_worker_execution(db, **scope, sequence=2, operation='execution.finish', payload={})
        db._execute_write(lambda conn: conn.execute(
            'UPDATE worker_receipts SET result_json=? WHERE sequence=1', (MARKER,)))

        with pytest.raises(RuntimeStoreError) as refused:
            mutate_worker_execution(db, **scope, sequence=1, operation='compression.context',
                                    payload={'target': 's'})
        assert 'stale_generation' in str(refused.value)
    finally:
        db.close()


def test_a_mutation_receipt_stays_replayable_after_the_execution_finished(tmp_path):
    """An acknowledgement is not a projection: the finished execution still returns it."""
    db = SessionDB(tmp_path / 'state.db')
    try:
        db.create_session('s', 'cli')
        scope = _worker_scope(db, 's')
        activity = {'ts': None, 'description': 'working', 'provenance': 'test'}

        first = mutate_worker_execution(db, **scope, sequence=1, operation='session.activity',
                                        payload=activity)
        mutate_worker_execution(db, **scope, sequence=2, operation='execution.finish', payload={})
        replay = mutate_worker_execution(db, **scope, sequence=1, operation='session.activity',
                                         payload=activity)
        assert replay == first
    finally:
        db.close()
