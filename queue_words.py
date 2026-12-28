"""Read pending newWords docs and finalize a word after Cosmos confirms it.

Same rules as gector's wordtable/new_words_queue.py:
  - Cosmos newWords is the source of truth
  - delete only after the main word is complete
The Railway cron talks to Redis directly on the private network.
Env: cosmos_* plus cosmos_container2, REDIS_URL or REDIS_HOST.
Values are never logged.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

from azure.cosmos.exceptions import CosmosResourceExistsError, CosmosResourceNotFoundError

import cosmos_store

REDIS_KEY = "new_words:pending"
_new_container = None
_redis = None


def _env(name):
    return (
        os.getenv(name) or os.getenv(name.replace("_", "-")) or os.getenv(name.upper()) or ""
    ).strip()


def get_new_container():
    global _new_container
    if _new_container is None:
        from azure.cosmos import CosmosClient

        uri, key = _env("cosmos_uri"), _env("cosmos_key")
        database, container = _env("cosmos_database_name"), _env("cosmos_container2")
        if not (uri and key and database and container):
            raise RuntimeError("cosmos newWords settings are incomplete")
        client = CosmosClient(uri, credential=key)
        _new_container = client.get_database_client(database).get_container_client(container)
    return _new_container


def get_redis():
    """Redis client for the cron. Prefer REDIS_URL; otherwise host/port/user/password."""
    global _redis
    if _redis is not None:
        return _redis
    import redis

    url = _env("REDIS_URL")
    common = {
        "socket_timeout": 5,
        "socket_connect_timeout": 5,
        "decode_responses": True,
    }
    if url:
        _redis = redis.from_url(url, **common)
        return _redis

    host = _env("REDIS_HOST") or _env("REDISHOST")
    if not host:
        raise RuntimeError("REDIS_URL or REDIS_HOST must be set")
    port = int(_env("REDIS_PORT") or _env("REDISPORT") or "6379")
    username = _env("REDIS_USERNAME") or _env("REDIS_USER") or None
    password = _env("REDIS_PASSWORD") or _env("REDISPASSWORD") or None
    _redis = redis.Redis(
        host=host,
        port=port,
        username=username,
        password=password,
        ssl=not host.endswith(".railway.internal") and host not in ("localhost", "127.0.0.1"),
        **common,
    )
    return _redis


def redis_pending_members():
    """Pending lemmas from the Redis sorted set."""
    members = []
    for item in get_redis().zrange(REDIS_KEY, 0, -1) or []:
        lemma = str(item or "").lower().strip()
        if lemma:
            members.append(lemma)
    return list(dict.fromkeys(members))


def redis_remove_pending(lemma):
    """Drop one lemma from the Redis queue. Failures are ignored; Cosmos already won."""
    lemma = str(lemma or "").lower().strip()
    if not lemma:
        return
    get_redis().zrem(REDIS_KEY, lemma)


def redis_add_pending(lemma, count=1):
    """Put one lemma on the Redis queue if it is missing."""
    lemma = str(lemma or "").lower().strip()
    if not lemma:
        return
    score = float(count or 1)
    get_redis().zadd(REDIS_KEY, {lemma: score})


def _lemma_from_row(row):
    return str(
        (row or {}).get("content") or (row or {}).get("lemma") or (row or {}).get("id") or ""
    ).lower().strip()


def _cosmos_pending_docs():
    """Pending newWords docs from Cosmos. Cosmos is the source of truth."""
    rows = get_new_container().query_items(
        query="SELECT c.content, c.lemma, c.id, c.status, c.count FROM c WHERE c.status = @status",
        parameters=[{"name": "@status", "value": "pending"}],
        enable_cross_partition_query=True,
    )
    docs = []
    seen = set()
    for row in rows:
        lemma = _lemma_from_row(row)
        if not lemma or lemma in seen:
            continue
        seen.add(lemma)
        docs.append(row)
    return docs


def _cosmos_pending():
    """Pending lemmas from Cosmos newWords. Cosmos is the source of truth."""
    return [_lemma_from_row(row) for row in _cosmos_pending_docs()]


def _now():
    return datetime.now(timezone.utc).isoformat()


def _in_main_container(lemma):
    """True when the built word document already exists in the main words container."""
    try:
        cosmos_store.get_container().read_item(item=lemma, partition_key=lemma)
        return True
    except CosmosResourceNotFoundError:
        return False


def _create_pending_doc(lemma, count=1):
    """Create a Cosmos newWords pending doc for a Redis-only lemma."""
    now = _now()
    doc = {
        "id": lemma,
        "lemma": lemma,
        "content": lemma,  # Cosmos partition key /content
        "pos": [],
        "count": int(count or 1),
        "status": "pending",
        "first_seen": now,
        "last_seen": now,
        "examples": [],
        "reasons": ["queue_sync"],
    }
    try:
        get_new_container().create_item(doc)
        return doc
    except CosmosResourceExistsError:
        return _new_word_doc(lemma)


def sync_pending_queues():
    """Add missing pending lemmas on either side before any build calls.

    Redis-only lemmas are written into Cosmos newWords. Cosmos-only pending
    lemmas are written into Redis. Returns the combined pending lemma list.
    """
    redis_lemmas = None
    redis_scores = {}
    try:
        client = get_redis()
        redis_lemmas = []
        for item, score in client.zrange(REDIS_KEY, 0, -1, withscores=True) or []:
            lemma = str(item or "").lower().strip()
            if not lemma:
                continue
            redis_lemmas.append(lemma)
            redis_scores[lemma] = score
        redis_lemmas = list(dict.fromkeys(redis_lemmas))
    except Exception as exc:
        print(f"queue sync: Redis read failed ({exc}); using Cosmos pending only")
        redis_lemmas = None

    cosmos_docs = _cosmos_pending_docs()
    cosmos_pending = {}
    for row in cosmos_docs:
        lemma = _lemma_from_row(row)
        cosmos_pending[lemma] = int(row.get("count") or 1)

    added_cosmos = []
    added_redis = []

    if redis_lemmas is not None:
        for lemma in redis_lemmas:
            if lemma in cosmos_pending:
                continue
            existing = _new_word_doc(lemma)
            if existing is not None:
                if str(existing.get("status") or "") == "pending":
                    cosmos_pending[lemma] = int(existing.get("count") or 1)
                continue
            if _in_main_container(lemma):
                # Already built. Leave Redis for finalize; do not re-queue Cosmos.
                continue
            count = int(redis_scores.get(lemma) or 1)
            try:
                created = _create_pending_doc(lemma, count=count)
            except Exception as exc:
                print(f"queue sync: could not add {lemma} to Cosmos ({exc})")
                continue
            if created and str(created.get("status") or "") == "pending":
                cosmos_pending[lemma] = int(created.get("count") or count)
                added_cosmos.append(lemma)

        redis_set = set(redis_lemmas)
        for lemma, count in cosmos_pending.items():
            if lemma in redis_set:
                continue
            try:
                redis_add_pending(lemma, count=count)
                added_redis.append(lemma)
            except Exception as exc:
                print(f"queue sync: could not add {lemma} to Redis ({exc})")
    else:
        # Redis was unreachable on read. Still try to refill it from Cosmos.
        for lemma, count in cosmos_pending.items():
            try:
                redis_add_pending(lemma, count=count)
                added_redis.append(lemma)
            except Exception:
                break

    if added_cosmos or added_redis:
        print(
            "queue sync: added "
            f"{len(added_cosmos)} to Cosmos"
            + (f" ({', '.join(added_cosmos)})" if added_cosmos else "")
            + f", {len(added_redis)} to Redis"
            + (f" ({', '.join(added_redis)})" if added_redis else "")
        )
    else:
        print("queue sync: Redis and Cosmos pending queues already match")

    confirmed = []
    if redis_lemmas is not None:
        for lemma in redis_lemmas:
            if lemma in cosmos_pending or _in_main_container(lemma):
                confirmed.append(lemma)
    for lemma in cosmos_pending:
        if lemma not in confirmed:
            confirmed.append(lemma)
    return confirmed


def _new_word_doc(lemma):
    """Point-read one newWords doc. None if it is missing."""
    try:
        return get_new_container().read_item(item=lemma, partition_key=lemma)
    except CosmosResourceNotFoundError:
        return None


def pending_words():
    """Pending lemmas after Redis and Cosmos newWords have been repaired.

    Missing words are added on whichever side lacks them, then the combined
    pending list is returned. If Redis is unreachable, Cosmos pending is used.
    """
    return sync_pending_queues()


PHRASE_POS = {"v", "a", "s", "r"}


def word_is_complete(doc) -> bool:
    """Complete = senses with vectors, and phrases on verb/adj/adv senses."""
    senses = (doc or {}).get("Senses") or []
    if not senses:
        return False
    for sense in senses:
        if sense.get("Blocked"):
            continue
        if sense.get("Vector") is None:
            return False
        if sense.get("POS") in PHRASE_POS and not sense.get("PhraseStatus"):
            return False
    return True


def finalize_new_word(lemma) -> bool:
    """Drop a queue entry only after the main word document is complete."""
    lemma = str(lemma or "").lower().strip()
    if not lemma:
        return False
    try:
        doc = cosmos_store.get_container().read_item(item=lemma, partition_key=lemma)
    except CosmosResourceNotFoundError:
        return False
    if not word_is_complete(doc):
        return False
    try:
        get_new_container().delete_item(item=lemma, partition_key=lemma)
    except CosmosResourceNotFoundError:
        pass
    except Exception:
        return False
    try:
        redis_remove_pending(lemma)
    except Exception:
        pass
    return True
