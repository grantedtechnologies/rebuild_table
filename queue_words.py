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

from azure.cosmos.exceptions import CosmosResourceNotFoundError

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


def _cosmos_pending():
    """Pending lemmas from Cosmos newWords. Cosmos is the source of truth."""
    rows = get_new_container().query_items(
        query="SELECT c.content, c.lemma, c.id, c.status FROM c WHERE c.status = @status",
        parameters=[{"name": "@status", "value": "pending"}],
        enable_cross_partition_query=True,
    )
    words = []
    for row in rows:
        lemma = str(row.get("content") or row.get("lemma") or row.get("id") or "").lower().strip()
        if lemma:
            words.append(lemma)
    return list(dict.fromkeys(words))


def _new_word_doc(lemma):
    """Point-read one newWords doc. None if it is missing."""
    try:
        return get_new_container().read_item(item=lemma, partition_key=lemma)
    except CosmosResourceNotFoundError:
        return None


def pending_words():
    """Pending lemmas: Redis queue first, then confirm each one in Cosmos newWords.

    Redis is the queue cache. A Redis member is kept only when Cosmos still marks
    that lemma pending. Cosmos-only pending lemmas are included too, because
    Cosmos wins if the cache is stale. If Redis is unreachable, the Cosmos
    pending query is used alone.
    """
    cosmos_pending = None
    redis_lemmas = []
    try:
        redis_lemmas = redis_pending_members()
    except Exception:
        redis_lemmas = None

    if redis_lemmas is None:
        return _cosmos_pending()

    confirmed = []
    for lemma in redis_lemmas:
        doc = _new_word_doc(lemma)
        if doc and str(doc.get("status") or "") == "pending":
            confirmed.append(lemma)

    # Cosmos is the source of truth: pick up pending docs Redis missed.
    if cosmos_pending is None:
        cosmos_pending = _cosmos_pending()
    for lemma in cosmos_pending:
        if lemma not in confirmed:
            confirmed.append(lemma)
    return confirmed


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
