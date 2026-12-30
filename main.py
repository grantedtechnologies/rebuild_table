"""Single pipeline: Redis/Cosmos queue in, Cosmos word documents out.

Default run (no arguments) is the live job:
  python rebuild.py

It first repairs Redis and Cosmos newWords so a lemma missing from either
side is added, then pulls pending lemmas, builds senses, sentences, vectors,
synonyms and phrases, upserts Cosmos, reads the documents back, and
finalizes queue entries that are complete.

The pending run builds at most `words_picked` queued words. Set that in the
environment (Railway or `.env`). If it is unset, the job builds the whole
pending pile.

Optional:
  python rebuild.py words endure terminate
  python rebuild.py pending
  python rebuild.py file words.txt
  python rebuild.py --no-llm

Credentials come only from the environment. gector must be running.
"""

import argparse
import os
import sys
import time

from dotenv import load_dotenv

HERE = os.path.dirname(os.path.abspath(__file__))
# Load this project's .env first. Sibling gector .env is only a laptop fallback.
load_dotenv(os.path.join(HERE, ".env"))
load_dotenv(os.path.join(os.path.dirname(HERE), "gector", ".env"), override=False)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ensure_synonyms  # noqa: E402
import cosmos_store  # noqa: E402
import gector_api  # noqa: E402
import phrases  # noqa: E402
import queue_words  # noqa: E402
from table_files import sense_entries  # noqa: E402


def words_picked_limit():
    """How many pending lemmas this run may build. None means the whole pile."""
    raw = (os.getenv("words_picked") or "").strip()
    if not raw:
        return None
    try:
        limit = int(raw)
    except ValueError as exc:
        raise RuntimeError("words_picked must be a positive integer") from exc
    if limit < 1:
        raise RuntimeError("words_picked must be a positive integer")
    return limit


def _load_words(words):
    # Point-read only the lemmas this job is building. The full Cosmos
    # table is large and is not needed to add queued words.
    return cosmos_store.load_words(words)


def _phrase_count(doc):
    """How many kept phrase substitutes are on this word document."""
    total = 0
    for sense in (doc or {}).get("Senses") or []:
        buckets = sense.get("PhraseSynonyms") or {}
        if isinstance(buckets, dict):
            for rows in buckets.values():
                total += len(rows or [])
    return total


def _describe(doc):
    """One line per Cosmos doc: senses, vectors, phrases, and the word mean."""
    senses = doc.get("Senses") or []
    vectors = [s["Vector"] for s in senses if s.get("Vector") is not None]
    full = all(len(v) == gector_api.vector_dim() for v in vectors)
    mean = doc.get("WordMean")
    return (
        f"{doc['word']}: grade {doc.get('WordGrade')}, {len(senses)} sense(s), "
        f"{len(vectors)} with {gector_api.vector_dim()}-d vectors (all full length: {full}), "
        f"word mean: {'yes' if mean and len(mean) == gector_api.vector_dim() else 'no'}, "
        f"phrases: {_phrase_count(doc)}, model: {doc.get('EmbeddingModel')}"
    )


def _needs_phrases(word_data):
    """True when a verb/adj/adv sense still has no PhraseStatus."""
    for entry in sense_entries(word_data):
        if entry.get("POS") in queue_words.PHRASE_POS and not entry.get("Blocked"):
            if not entry.get("PhraseStatus"):
                return True
    return False


def build_words(words, use_llm=True):
    """Build the given lemmas, upsert Cosmos, read back, finalize complete queue rows."""
    words = [w.lower().strip() for w in words if w.strip()]
    words = list(dict.fromkeys(words))
    if not words:
        print("no words to build")
        return []

    gector_api.check()
    print(f"loading {len(words)} word(s) from Cosmos", flush=True)
    existing_docs, _missing = cosmos_store.fetch_words(words)
    table, _matrix, _means = cosmos_store.documents_to_store(existing_docs)
    existing = {doc["word"]: doc for doc in existing_docs}

    already_complete = []
    to_build = []
    for word in words:
        doc = existing.get(word)
        if doc and queue_words.word_is_complete(doc):
            already_complete.append(word)
            continue
        to_build.append(word)

    if already_complete:
        print(f"already complete in Cosmos: {', '.join(already_complete)}")

    new_words = [w for w in to_build if w not in table]
    if new_words:
        ensure_synonyms.add_words(new_words, use_ollama=use_llm)

    table, matrix, word_means = _load_words(to_build)
    phrase_words = [word for word in to_build if word in table and _needs_phrases(table[word])]

    if use_llm and phrase_words:
        semcor_index, extra = ensure_synonyms._load_semcor_extra()
        for word in phrase_words:
            kept = phrases.build_phrases_for_word(word, table[word], extra, semcor_index)
            for entry in sense_entries(table[word]):
                from build_synonyms import set_can_swap

                set_can_swap(entry, sense_entries(table[word]))
            print(f"  phrases for {word}: kept {kept}")
        ensure_synonyms._save_store(table, matrix, word_means, words=phrase_words)
        table, matrix, word_means = _load_words(to_build)

    built = [w for w in to_build if w in table]
    started = time.perf_counter()
    if built:
        cosmos_store.upsert_words(table, matrix, word_means, words=built)
        print(f"upserted {len(built)} word(s) to Cosmos in {time.perf_counter() - started:.1f}s")

    read_back = list(dict.fromkeys(built + already_complete))
    docs, missing = cosmos_store.fetch_words(read_back)
    for doc in docs:
        print("  " + _describe(doc))
        if queue_words.word_is_complete(doc):
            if queue_words.finalize_new_word(doc["word"]):
                print(f"  finalized {doc['word']}")
        else:
            print(f"  not complete, left in the queue: {doc['word']}")
    not_built = [w for w in to_build if w not in built]
    if not_built or missing:
        print(f"not built: {not_built or 'none'}; missing after upsert: {missing or 'none'}")
    return docs


def run_pipeline(use_llm=True, words=None):
    """Queue in, Cosmos words out. words=None means Redis/Cosmos pending."""
    if words is None:
        # Repair both queues before gector, LLM, or Cosmos word-table calls.
        words = queue_words.pending_words()
        print(f"pending lemmas: {len(words)}" + (f" ({', '.join(words)})" if words else ""))
        limit = words_picked_limit()
        if limit is not None and len(words) > limit:
            words = words[:limit]
            print(
                f"words_picked={limit}: building {len(words)} of the pending pile "
                f"({', '.join(words)})"
            )
        elif limit is not None:
            print(f"words_picked={limit}: building {len(words)} pending lemma(s)")
    return build_words(words, use_llm=use_llm)


def main():
    parser = argparse.ArgumentParser(description="Build queued words and write them to Cosmos")
    parser.add_argument("command", nargs="?", default="pending", choices=["pending", "words", "file"])
    parser.add_argument("rest", nargs="*")
    parser.add_argument("--no-llm", action="store_true", help="skip LLM sentence and phrase generation")
    args = parser.parse_args()
    use_llm = not args.no_llm

    if args.command == "pending":
        if args.rest:
            parser.error("pending takes no extra arguments")
        run_pipeline(use_llm=use_llm)
        return
    if args.command == "words":
        if not args.rest:
            parser.error("words needs at least one lemma")
        build_words(args.rest, use_llm=use_llm)
        return
    if not args.rest:
        parser.error("file needs a path")
    with open(args.rest[0], encoding="utf-8") as handle:
        lemmas = [line.strip() for line in handle if line.strip() and not line.startswith("#")]
    build_words(lemmas, use_llm=use_llm)


if __name__ == "__main__":
    main()
