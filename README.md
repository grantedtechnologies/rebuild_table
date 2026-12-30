# rebuild_table

Table builder. Queue and Cosmos newWords in, Cosmos word documents out.

The GECToR adjust service only reads the main Cosmos words container. This
folder builds missing lemmas: WordNet senses, SemCor/definition sentences,
LLM sentences and phrase substitutes for thin senses, and DistilBERT sense
vectors. Then it writes those documents to Cosmos and finalizes the queue.

This project is independent of the GrantedReading web app. Install its
packages with:

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

`requirements.txt` installs spaCy 3.8.21 and the `en_core_web_sm` 3.8.0 model
used by phrase POS checks. Confirm both with:

    python -c "import spacy; nlp = spacy.load('en_core_web_sm'); print(spacy.__version__, nlp.meta['version'])"

The default command is the live pipeline:

    python rebuild.py

It reads the Redis pending queue (`new_words:pending`), confirms each lemma in
Cosmos `newWords` (Cosmos is the source of truth), builds the words, upserts
them, reads them back, and deletes a queue entry only after the word is
complete. The Railway cron runs on the private network, so it talks to Redis
directly. Set `words_picked` in the Railway environment to cap how many
pending lemmas one run builds. If `words_picked` is unset, the run takes the
whole pending pile.

Helper modules stay here (`llm.py`, `phrases.py`, `cosmos_store.py`,
`queue_words.py`, `ensure_synonyms.py`). Callers do not need to chain
`build_synonyms.py` → `generate_sentences.py` → `merge_senses.py` for this job.

Embedding, centering, word grades and phrase fit run on gector
(`gector_api.py` calls `/embed`, `/center`, `/word_grades` and `/fit`).
This folder never loads DistilBERT.

LLM calls go through `llm.py`. Set `LLM_BACKEND=ollama` or `LLM_BACKEND=runpod`.
`LLM_BACKEND=none` refuses every `generate()` call. Credentials come only
from the environment.

Env: Redis (`REDIS_URL` or `REDIS_HOST`), `gector_endpoint`, `ADJUST_API_KEY`
if gector requires it, `cosmos_database_name`, `cosmos_container_name`,
`cosmos_container2`, `AZURE_TENANT_ID`, `AZURE_CLIENT_ID`,
`AZURE_CLIENT_SECRET`, `words_picked`, and the LLM settings. Cosmos uses the
Entra service principal through `DefaultAzureCredential`. gector must be
running for any build. Copy `.env.example` to `.env` on a laptop, or into
the cron service environment.

Optional:

    python rebuild.py words endure terminate
    python rebuild.py file words.txt
    python rebuild.py --no-llm
