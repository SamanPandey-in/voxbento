from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import delete, select
from sqlalchemy.exc import OperationalError

import portal.database as db
import portal.tasks as tasks
import portal.transcription.aggregator as aggregation
from portal.models import DBBooth, Event, Room
from portal.transcription.aggregator import CaptionAggregator


async def drain_pipeline():
    """Wait for caption persistence and translation tasks before checking their output."""
    while tasks._tasks:
        await asyncio.gather(*list(tasks._tasks))


@pytest.fixture
async def sequence_db(tmp_path, monkeypatch):
    monkeypatch.setattr("portal.meeting_analysis.auto.schedule_auto_report", lambda *args: None)
    url = f"sqlite+aiosqlite:///{(tmp_path / 'booth-sequence.db').as_posix()}"
    db.configure(url)
    await db.init_db()
    try:
        yield url
    finally:
        await drain_pipeline()
        await db.dispose()


async def seed_room(slug: str, *codes: str, caption_seq: int = 0):
    async with db.get_session() as session:
        event = Event(slug=slug, display_name=slug.title())
        session.add(event)
        await session.flush()
        room = Room(event_id=event.id, display_name="Hall")
        session.add(room)
        await session.flush()
        for code in codes:
            session.add(
                DBBooth(
                    event_id=event.id,
                    room_id=room.id,
                    language_code=code,
                    language_name=code.upper(),
                    caption_seq=caption_seq,
                )
            )
    return event.slug, room.id


def finals(callback: AsyncMock, booth_id: str | None = None) -> list[int | None]:
    return [
        call.args[1].get("seq")
        for call in callback.await_args_list
        if call.args[1].get("status") == "final" and (booth_id is None or call.args[0] == booth_id)
    ]


@pytest.mark.anyio
async def test_booth_sequence_continues_across_stream_connections(sequence_db):
    """A handover or Stop/Go Live starts a new aggregator; the booth's sequence must not restart (#1365)."""
    slug, room_id = await seed_room("handover", "de")
    booth_id = f"{slug}-{room_id}-de"
    callback = AsyncMock()
    for connection in range(2):
        aggregator = CaptionAggregator(callback, room_id)
        for n in range(3):
            await aggregator.handle_final(booth_id, f"Satz {connection}.{n}")
    await drain_pipeline()
    assert finals(callback) == [1, 2, 3, 4, 5, 6]


@pytest.mark.anyio
async def test_booth_sequence_survives_database_reopen(sequence_db):
    """The counter is stored, so a portal restart continues the booth's sequence."""
    slug, room_id = await seed_room("restart", "fr", caption_seq=40)
    booth_id = f"{slug}-{room_id}-fr"
    callback = AsyncMock()
    await CaptionAggregator(callback, room_id).handle_final(booth_id, "Avant")
    await drain_pipeline()
    await db.dispose()
    db.configure(sequence_db)
    await CaptionAggregator(callback, room_id).handle_final(booth_id, "Apres")
    await drain_pipeline()
    assert finals(callback) == [41, 42]


@pytest.mark.anyio
async def test_booths_and_floor_advance_independently(sequence_db):
    slug, room_id = await seed_room("independent", "de", "fr")
    callback = AsyncMock()
    aggregator = CaptionAggregator(callback, room_id)
    for booth in ("de", "fr", "floor", "de"):
        await aggregator.handle_final(f"{slug}-{room_id}-{booth}", f"Line for {booth}")
    await drain_pipeline()
    assert finals(callback, f"{slug}-{room_id}-de") == [1, 2]
    assert finals(callback, f"{slug}-{room_id}-fr") == [1]
    assert finals(callback, f"{slug}-{room_id}-floor") == [1]


@pytest.mark.anyio
async def test_concurrent_booth_aggregators_allocate_distinct_sequences(sequence_db):
    """The outgoing and incoming streams of a handover can overlap; each final still gets its own number."""
    slug, room_id = await seed_room("overlap", "es")
    booth_id = f"{slug}-{room_id}-es"
    callback = AsyncMock()
    outgoing, incoming = CaptionAggregator(callback, room_id), CaptionAggregator(callback, room_id)
    await asyncio.gather(
        *(outgoing.handle_final(booth_id, f"Saliente {n}") for n in range(3)),
        *(incoming.handle_final(booth_id, f"Entrante {n}") for n in range(3)),
    )
    await drain_pipeline()
    assert sorted(finals(callback)) == [1, 2, 3, 4, 5, 6]
    assert finals(callback) == sorted(finals(callback))


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["update", "commit"])
async def test_booth_counter_outage_delivers_original_text_and_recovers(sequence_db, monkeypatch, failure):
    slug, room_id = await seed_room("outage", "it", caption_seq=10)
    booth_id = f"{slug}-{room_id}-it"
    callback = AsyncMock()
    aggregator = CaptionAggregator(callback, room_id)
    await aggregator.handle_final(booth_id, "Connesso")
    await drain_pipeline()
    original_get_session = aggregation.get_session

    @asynccontextmanager
    async def failing_session():
        async with original_get_session() as session:
            original_scalar = session.scalar

            async def scalar(statement):
                if failure == "update":
                    raise OperationalError("counter query", {}, ConnectionError("Simulated database outage"))
                return await original_scalar(statement)

            session.scalar = scalar
            yield session
            if failure == "commit":
                raise OperationalError("commit", {}, ConnectionError("Simulated commit failure"))

    with monkeypatch.context() as context:
        context.setattr(aggregation, "get_session", failing_session)
        await aggregator.handle_final(booth_id, "Ancora leggibile")
    fallback = callback.await_args.args[1]
    assert fallback["text"] == "Ancora leggibile"
    assert "seq" not in fallback
    assert not tasks._tasks  # No storage or translation for a caption without a sequence.
    await aggregator.handle_final(booth_id, "Ripristinato")
    await drain_pipeline()
    assert finals(callback) == [11, None, 12]


@pytest.mark.anyio
async def test_missing_booth_discards_late_finals(sequence_db):
    slug, room_id = await seed_room("unstored")
    booth_id = f"{slug}-{room_id}-pt"
    callback = AsyncMock()
    aggregator = CaptionAggregator(callback, room_id)
    await aggregator.handle_final(booth_id, "Um")
    await aggregator.handle_final(booth_id, "Dois")
    await drain_pipeline()
    callback.assert_not_awaited()
    assert not tasks._tasks


@pytest.mark.anyio
async def test_roomless_demo_keeps_local_counter_without_database(monkeypatch):
    get_session = AsyncMock(side_effect=AssertionError("Roomless captions must not access the database"))
    monkeypatch.setattr(aggregation, "get_session", get_session)
    callback = AsyncMock()
    aggregator = CaptionAggregator(callback)
    await aggregator.handle_final("demo", "First")
    await aggregator.handle_final("demo", "Second")
    assert finals(callback) == [1, 2]
    get_session.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize("identity", ["malformed", "event", "room", "language"])
async def test_mismatched_booth_identity_does_not_advance_counter(sequence_db, identity):
    slug, room_id = await seed_room("identity-with-hyphens", "de")
    booth_id = {
        "malformed": "legacy-de",
        "event": f"other-{room_id}-de",
        "room": f"{slug}-{room_id + 1}-de",
        "language": f"{slug}-{room_id}-fr",
    }[identity]
    callback = AsyncMock()
    await CaptionAggregator(callback, room_id).handle_final(booth_id, "Wrong channel")
    callback.assert_not_awaited()
    async with db.get_session() as session:
        assert await session.scalar(select(DBBooth.caption_seq)) == 0


@pytest.mark.anyio
async def test_deleted_booth_discards_pending_partial(sequence_db):
    slug, room_id = await seed_room("deleted", "de")
    booth_id = f"{slug}-{room_id}-de"
    callback = AsyncMock()
    aggregator = CaptionAggregator(callback, room_id)
    await aggregator.handle_partial(booth_id, "Pending text")
    callback.reset_mock()
    async with db.get_session() as session:
        await session.execute(delete(DBBooth).where(DBBooth.room_id == room_id))
    await aggregator.handle_clear(booth_id)
    callback.assert_not_awaited()
    assert aggregator.states[booth_id].current_utterance == ""
    assert not tasks._tasks


@pytest.mark.anyio
async def test_database_allocation_is_atomic_without_publication_lock(sequence_db):
    slug, room_id = await seed_room("atomic", "de")
    booth_id = f"{slug}-{room_id}-de"
    allocated = await asyncio.gather(
        *(CaptionAggregator(AsyncMock(), room_id)._allocate_booth_sequence(booth_id) for _ in range(6))
    )
    assert sorted(allocated) == [1, 2, 3, 4, 5, 6]
    async with db.get_session() as session:
        assert await session.scalar(select(DBBooth.caption_seq)) == 6


@pytest.mark.anyio
async def test_booth_publication_holds_lock_without_blocking_other_booths(sequence_db):
    slug, room_id = await seed_room("ordered", "de", "fr")
    booth_id = f"{slug}-{room_id}-de"
    entered, release, waiting = asyncio.Event(), asyncio.Event(), asyncio.Event()
    delivered = []

    async def callback(booth, payload):
        if booth == booth_id and payload["seq"] == 1:
            entered.set()
            await release.wait()
        delivered.append((booth, payload["seq"]))

    async def second_final():
        waiting.set()
        await CaptionAggregator(callback, room_id).handle_final(booth_id, "Second")

    first = asyncio.create_task(CaptionAggregator(callback, room_id).handle_final(booth_id, "First"))
    second = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        second = asyncio.create_task(second_final())
        await asyncio.wait_for(waiting.wait(), 5)
        await asyncio.wait_for(
            CaptionAggregator(callback, room_id).handle_final(f"{slug}-{room_id}-fr", "Independent"), 5
        )
        async with db.get_session() as session:
            assert await session.scalar(select(DBBooth.caption_seq).where(DBBooth.language_code == "de")) == 1
        assert delivered == [(f"{slug}-{room_id}-fr", 1)]
    finally:
        release.set()
        await asyncio.gather(first, *([second] if second is not None else []))
    await drain_pipeline()
    assert [seq for booth, seq in delivered if booth == booth_id] == [1, 2]
