"""Behavior tests for durable /v1/runs idempotency reservations."""

from concurrent.futures import ThreadPoolExecutor
import sqlite3

import pytest

from gateway.platforms.run_idempotency import (
    InvalidRunIdempotencyKey,
    RunIdempotencyConflict,
    RunIdempotencyStore,
)


def _store(tmp_path):
    return RunIdempotencyStore(
        home=tmp_path,
        profile="default",
        api_key_fingerprint="api-key-fingerprint",
    )


def test_same_key_and_request_replays_same_run(tmp_path):
    store = _store(tmp_path)

    first = store.reserve(key="share-item-1", request_fingerprint="request-a")
    replay = store.reserve(key="share-item-1", request_fingerprint="request-a")

    assert first.created is True
    assert replay.created is False
    assert replay.run_id == first.run_id


def test_same_key_and_different_request_conflicts(tmp_path):
    store = _store(tmp_path)
    store.reserve(key="share-item-1", request_fingerprint="request-a")

    with pytest.raises(RunIdempotencyConflict):
        store.reserve(key="share-item-1", request_fingerprint="request-b")


def test_reservation_survives_store_reopen(tmp_path):
    first_store = _store(tmp_path)
    first = first_store.reserve(key="share-item-1", request_fingerprint="request-a")

    reopened = _store(tmp_path)
    replay = reopened.reserve(key="share-item-1", request_fingerprint="request-a")

    assert replay.created is False
    assert replay.run_id == first.run_id


def test_replay_does_not_expire_after_legacy_five_minute_window(tmp_path, monkeypatch):
    store = _store(tmp_path)
    monkeypatch.setattr("gateway.platforms.run_idempotency.time.time", lambda: 100.0)
    first = store.reserve(key="share-item-1", request_fingerprint="request-a")

    monkeypatch.setattr("gateway.platforms.run_idempotency.time.time", lambda: 10_000.0)
    replay = store.reserve(key="share-item-1", request_fingerprint="request-a")

    assert replay.created is False
    assert replay.run_id == first.run_id


def test_concurrent_reservations_have_one_owner(tmp_path):
    store = _store(tmp_path)

    def reserve():
        return store.reserve(key="share-item-1", request_fingerprint="request-a")

    with ThreadPoolExecutor(max_workers=20) as pool:
        reservations = list(pool.map(lambda _index: reserve(), range(20)))

    assert len({item.run_id for item in reservations}) == 1
    assert sum(item.created for item in reservations) == 1


def test_same_key_isolated_by_profile_and_api_key(tmp_path):
    default_store = _store(tmp_path)
    other_profile = RunIdempotencyStore(
        home=tmp_path,
        profile="work",
        api_key_fingerprint="api-key-fingerprint",
    )
    rotated_key = RunIdempotencyStore(
        home=tmp_path,
        profile="default",
        api_key_fingerprint="rotated-api-key-fingerprint",
    )

    reservations = [
        default_store.reserve(key="same-client-key", request_fingerprint="request-a"),
        other_profile.reserve(key="same-client-key", request_fingerprint="request-a"),
        rotated_key.reserve(key="same-client-key", request_fingerprint="request-a"),
    ]

    assert len({item.run_id for item in reservations}) == 3
    assert all(item.created for item in reservations)


def test_raw_key_is_not_persisted(tmp_path):
    store = _store(tmp_path)
    raw_key = "sensitive-client-submission-identity"
    store.reserve(key=raw_key, request_fingerprint="request-a")

    connection = sqlite3.connect(str(store.db_path))
    try:
        persisted = connection.execute(
            "SELECT idempotency_key_fingerprint FROM run_idempotency"
        ).fetchone()[0]
    finally:
        connection.close()

    assert persisted != raw_key
    assert raw_key not in store.db_path.read_bytes().decode("latin-1")


@pytest.mark.parametrize("key", ["", "   ", "x" * 257])
def test_invalid_keys_are_rejected(tmp_path, key):
    with pytest.raises(InvalidRunIdempotencyKey):
        _store(tmp_path).reserve(key=key, request_fingerprint="request-a")
