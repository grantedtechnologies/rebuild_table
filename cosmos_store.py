"""Write the synonym table to Cosmos DB (one document per word) and read it back.

gector's adjust service reads these documents at request time
(gector wordtable/cosmos_words.py); if the shape below changes, change both.

Document shape (container partition key: /word, id == word):
  {
    "id": "endure", "word": "endure",
    "WordGrade": 7,
    "EmbeddingModel": "distilbert-base-uncased",
    "WordMean": [768 floats] | null,
    "Senses": [ {...same fields as synonyms.json, but "Vector": [768 floats] | null
                 instead of the global "VectorRow" index...} ]
  }

Env: cosmos_database_name, cosmos_container_name, AZURE_TENANT_ID,
AZURE_CLIENT_ID, AZURE_CLIENT_SECRET. Cosmos auth uses the Entra service
principal via DefaultAzureCredential. Callers load their .env first.
"""

import os

import numpy as np

import gector_api
from table_files import sense_entries

_container = None
_client = None
COSMOS_ACCOUNT_URI = "https://wordobjects.documents.azure.com:443/"
AZURE_AUTH_VARS = ("AZURE_TENANT_ID", "AZURE_CLIENT_ID", "AZURE_CLIENT_SECRET")


def _load_env():
    # Callers usually load .env first. Do it here too so generate_sentences
    # and other builder scripts can load the Cosmos table without extra setup.
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    here = os.path.dirname(os.path.abspath(__file__))
    load_dotenv(os.path.join(here, ".env"))
    load_dotenv(os.path.join(os.path.dirname(here), "gector", ".env"), override=False)


def _env(name):
    # .env underscore names first, then the old hyphen names and UPPER_CASE.
    return (
        os.getenv(name) or os.getenv(name.replace("_", "-")) or os.getenv(name.upper()) or ""
    ).strip()


def container_name():
    """Words-container name from the environment. Never logs credentials."""
    return _env("cosmos_container_name")


def cosmos_credential():
    """Entra service-principal credential for Cosmos. Never logs secrets."""
    _load_env()
    missing = [name for name in AZURE_AUTH_VARS if not (os.getenv(name) or "").strip()]
    if missing:
        raise RuntimeError(
            "Missing required environment variable(s): " + ", ".join(missing)
        )
    from azure.identity import DefaultAzureCredential

    return DefaultAzureCredential()


def get_cosmos_client():
    """Shared Cosmos client. Auth is the service principal, not the master key."""
    global _client
    if _client is None:
        from azure.cosmos import CosmosClient

        credential = cosmos_credential()
        _client = CosmosClient(COSMOS_ACCOUNT_URI, credential=credential)
    return _client


def get_container():
    """Connect once and reuse the container client."""
    global _container
    if _container is None:
        _load_env()
        database, container = _env("cosmos_database_name"), _env("cosmos_container_name")
        if not (database and container):
            raise RuntimeError(
                "cosmos_database_name and cosmos_container_name must be set "
                "in the environment"
            )
        client = get_cosmos_client()
        _container = client.get_database_client(database).get_container_client(container)
    return _container


def word_to_document(word, word_data, matrix, word_means):
    """Turn one synonyms.json entry into a self-contained Cosmos document."""
    senses = []
    for entry in sense_entries(word_data):
        sense = {k: v for k, v in entry.items() if k != "VectorRow"}
        row = entry.get("VectorRow")
        sense["Vector"] = None if row is None else np.asarray(matrix[int(row)]).tolist()
        senses.append(sense)
    mean = word_means.get(word)
    return {
        "id": word,
        "word": word,
        "WordGrade": word_data.get("WordGrade"),
        "EmbeddingModel": gector_api.embedding_model(),
        "WordMean": None if mean is None else np.asarray(mean, dtype=np.float32).tolist(),
        "Senses": senses,
    }


def upsert_words(table, matrix, word_means, words=None):
    """Upsert the given words (default: all); returns how many were written."""
    container = get_container()
    words = list(table) if words is None else words
    for word in words:
        container.upsert_item(word_to_document(word, table[word], matrix, word_means))
    return len(words)


def documents_to_store(documents):
    """Rebuild (table, matrix, word_means) from Cosmos documents.

    Same shape gector wordtable/cosmos_words.documents_to_store uses, so the
    builder and the runtime see the same fields.
    """
    table = {}
    rows = []
    word_means = {}
    for doc in documents:
        word = doc["word"]
        entries = []
        for sense in doc.get("Senses") or []:
            entry = {k: v for k, v in sense.items() if k != "Vector"}
            vector = sense.get("Vector")
            if vector is None:
                entry["VectorRow"] = None
            else:
                entry["VectorRow"] = len(rows)
                rows.append(vector)
            entries.append(entry)
        table[word] = {"WordGrade": doc.get("WordGrade"), "Senses": entries}
        if doc.get("WordMean") is not None:
            word_means[word] = np.asarray(doc["WordMean"], dtype=np.float32)
    dim = 768
    if rows:
        dim = len(rows[0])
    matrix = (
        np.asarray(rows, dtype=np.float32)
        if rows
        else np.zeros((0, dim), dtype=np.float32)
    )
    return table, matrix, word_means


def fetch_all_words():
    """Read every word document in the Cosmos words container."""
    container = get_container()
    return list(container.query_items(
        query="SELECT * FROM c",
        enable_cross_partition_query=True,
    ))


def load_table():
    """Load the live synonym table from Cosmos. Local JSON/npy files are not read."""
    return documents_to_store(fetch_all_words())


def load_words(words):
    """Load only the requested word documents. Missing lemmas are left out."""
    docs, _missing = fetch_words(words)
    return documents_to_store(docs)


def table_fingerprint():
    """Document count and latest _ts in the words container."""
    container = get_container()
    count = list(container.query_items(
        query="SELECT VALUE COUNT(1) FROM c",
        enable_cross_partition_query=True,
    ))[0]
    latest = list(container.query_items(
        query="SELECT TOP 1 c._ts FROM c ORDER BY c._ts DESC",
        enable_cross_partition_query=True,
    ))
    ts = latest[0]["_ts"] if latest else None
    return {"count": int(count), "latest_ts": ts}


def fetch_words(words):
    """Point-read the requested words. Returns (found_documents, missing_words)."""
    words = list(dict.fromkeys(w.lower().strip() for w in words if w))
    if not words:
        return [], []
    container = get_container()
    found = container.read_items(items=[(w, w) for w in words])
    found_words = {doc["word"] for doc in found}
    missing = [w for w in words if w not in found_words]
    return list(found), missing
