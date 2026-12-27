"""Build phrase substitutes for verb, adjective, and adverb senses.

Nouns are skipped for now. Each kept phrase is stored on the sense as
PhraseSynonyms plus PhraseStatus "built". A person later marks good ones "live".
"""

from __future__ import annotations

import re
import threading

from lemminflect import getInflection

import gector_api
import llm
from build_synonyms import AUTO_BLOCK_TERMS, get_sense_sentences, load_line_set
from build_synonyms import BLOCKED_WORDS_FILE

MIN_FIT = -1.0  # phrase fit floor; weaker fits are phrase_poor_fit
PHRASE_POS = {"v", "a", "s", "r"}
POS_LABEL = {"v": "verb", "a": "adjective", "s": "adjective", "r": "adverb"}
SPACY_POS = {"v": "VERB", "a": "ADJ", "s": "ADJ", "r": "ADV"}
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

_nlp = None
_NLP_LOCK = threading.Lock()


def _parser():
    global _nlp
    if _nlp is None:
        import spacy

        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def _phrase_prompt(word, entry, sentences):
    examples = "\n".join(f"- {s}" for s in sentences[:3]) or "- (none)"
    pos = POS_LABEL.get(entry.get("POS"), entry.get("POS"))
    return f"""You help young readers.

Lemma: {word}
Part of speech: {pos}
Sense definition: {entry.get("Definition") or ""}
Example sentences:
{examples}

Give up to 5 short phrases (1 to 4 words) a young reader would understand
that mean the same as this sense. Do not use the lemma itself.
Every word in the phrase must be simpler and more common than '{word}'.
Return ONLY JSON:
{{"phrases": [{{"phrase": "say sorry", "head": "say", "transitive_ok": false}}]}}
"head" is the one word in the phrase that should change tense.
"transitive_ok" is true only if the phrase still works when the original verb has a direct object.
"""


def _words(phrase):
    return [w.lower() for w in WORD_RE.findall(phrase or "")]


def _blocked_hit(phrase, blocked_words):
    low = phrase.lower()
    if any(term in low for term in AUTO_BLOCK_TERMS):
        return True
    return any(w in blocked_words for w in _words(phrase))


def _surface_forms(word):
    # Example sentences often use an inflected form, not the lemma.
    forms = {word.lower()}
    for tag in ("VB", "VBD", "VBG", "VBN", "VBZ", "VBP", "JJR", "JJS", "RBR", "RBS"):
        for form in getInflection(word, tag=tag) or []:
            forms.add(form.lower())
    return sorted(forms, key=len, reverse=True)


def _find_span(sentence, word):
    for form in _surface_forms(word):
        match = re.search(rf"\b{re.escape(form)}\b", sentence, flags=re.IGNORECASE)
        if match:
            return match.start(), match.end()
    return None


def _inflect_head(phrase, head, tag):
    forms = list(getInflection(head, tag=tag) or [])
    form = forms[0] if forms else head
    pattern = re.compile(rf"\b{re.escape(head)}\b", flags=re.IGNORECASE)
    if not pattern.search(phrase):
        return None
    return pattern.sub(form, phrase, count=1)


def _tag_for_pos(pos):
    return {"v": "VB", "a": "JJ", "s": "JJ", "r": "RB"}.get(pos, "VB")


def _head_pos_ok(sentence, span, inflected, head, pos):
    # Substitute the phrase and require the head to keep the original coarse POS.
    start, end = span
    new_text = sentence[:start] + inflected + sentence[end:]
    want = SPACY_POS.get(pos)
    with _NLP_LOCK:
        doc = _parser()(new_text)
    head_l = head.lower()
    for tok in doc:
        if tok.idx >= start and tok.idx < start + len(inflected):
            if tok.lemma_.lower() == head_l or tok.text.lower() == head_l:
                return tok.pos_ == want
    return False


def _meaning_examples(word, sentences):
    return [s for s in sentences if _find_span(s, word)][:2] or sentences[:1]


def _meaning_prompt(word, phrase, sentence):
    return (
        f"Sentence: {sentence}\n"
        f"In this sentence, does '{phrase}' mean the same as '{word}'? "
        "Answer only yes or no."
    )


def _meaning_ok(word, phrase, sentences):
    # Offline yes/no check on 1-2 example sentences. Keep only a clear yes.
    examples = _meaning_examples(word, sentences)
    if not examples:
        return False
    for sentence in examples:
        try:
            answer = llm.generate(
                _meaning_prompt(word, phrase, sentence),
                system="Answer only yes or no.",
                word=word,
                sense="meaning_check",
            )
        except Exception:
            return False
        cleaned = (answer or "").strip().lower()
        if not cleaned.startswith("yes"):
            return False
    return True


def _meaning_ok_many(word, rows):
    """Run the yes/no meaning check for many phrases at once.

    Same rule as _meaning_ok: every example sentence must answer yes.
    rows: list of (phrase, sentences). Returns a list of bools in that order.
    """
    jobs = []
    owners = []
    for index, (phrase, sentences) in enumerate(rows):
        examples = _meaning_examples(word, sentences)
        if not examples:
            owners.append((index, None))
            continue
        for sentence in examples:
            jobs.append({
                "prompt": _meaning_prompt(word, phrase, sentence),
                "system": "Answer only yes or no.",
                "word": word,
                "sense": "meaning_check",
            })
            owners.append((index, len(jobs) - 1))

    results = llm.generate_many(jobs) if jobs else []
    ok = [True] * len(rows)
    seen_fail = [False] * len(rows)
    empty = set()
    for index, job_i in owners:
        if job_i is None:
            ok[index] = False
            empty.add(index)
            continue
        if seen_fail[index]:
            continue
        result = results[job_i]
        if result.get("error"):
            ok[index] = False
            seen_fail[index] = True
            continue
        cleaned = (result.get("text") or "").strip().lower()
        if not cleaned.startswith("yes"):
            ok[index] = False
            seen_fail[index] = True
    return ok


def validate_phrase(item, word, word_grade, sentences, blocked_words, pos, *, check_meaning=True):
    """Return (kept_dict, None) or (None, reason)."""
    if not isinstance(item, dict):
        return None, "bad_shape"
    phrase = " ".join(str(item.get("phrase") or "").split())
    head = str(item.get("head") or "").strip().lower()
    words = _words(phrase)
    if not phrase or not (1 <= len(words) <= 4):
        return None, "bad_length"
    if head not in words:
        return None, "bad_head"
    if word.lower() in words:
        return None, "contains_lemma"
    if _blocked_hit(phrase, blocked_words):
        return None, "blocked"
    grades = gector_api.word_grades(words)
    for token in words:
        grade = grades.get(token)
        if grade is None or word_grade is None or grade >= word_grade:
            return None, "not_easier"

    fits = []
    tag = _tag_for_pos(pos)
    inflected = _inflect_head(phrase, head, tag) or phrase
    checked_pos = False
    for sentence in sentences[:3]:
        span = _find_span(sentence, word)
        if span is None:
            continue
        if not _head_pos_ok(sentence, span, inflected, head, pos):
            return None, "pos_mismatch"
        checked_pos = True
        fit = gector_api.fit_replacement(sentence, span[0], span[1], inflected)
        if fit is not None:
            fits.append(fit)
    if not checked_pos:
        return None, "pos_mismatch"
    if not fits:
        return None, "no_fit_sentence"
    average = sum(fits) / len(fits)
    if average < MIN_FIT:
        return None, "phrase_poor_fit"
    if check_meaning and not _meaning_ok(word, phrase, sentences):
        return None, "meaning_check_failed"
    hardest = max(grades[token] for token in words)
    return {
        "phrase": phrase,
        "head": head,
        "transitive_ok": bool(item.get("transitive_ok")),
        "fit": round(average, 3),
        "grade": hardest,
    }, None


def build_phrases_for_word(word, word_data, extra, semcor_index):
    """Fill PhraseSynonyms on verb/adj/adv senses. Returns how many phrases were kept."""
    blocked_words = load_line_set(BLOCKED_WORDS_FILE)
    word_grade = word_data.get("WordGrade")
    if word_grade is None:
        word_grade = gector_api.grade_for_word(word)
    kept_total = 0
    jobs = []
    for entry in word_data.get("Senses") or []:
        if entry.get("POS") not in PHRASE_POS or entry.get("Blocked"):
            continue
        try:
            from nltk.corpus import wordnet

            synset = wordnet.synset(entry["Synset"])
            sentences = get_sense_sentences(synset, extra, semcor_index)
        except Exception:
            sentences = []
        jobs.append({
            "prompt": _phrase_prompt(word, entry, sentences),
            "system": "Return only valid JSON. Do not explain.",
            "word": word,
            "sense": entry.get("Synset") or "",
            "entry": entry,
            "sentences": sentences,
        })

    if not jobs:
        return 0
    if not llm.ping():
        return 0

    results = llm.generate_many(jobs)
    parsed_jobs = []
    for job, result in zip(jobs, results):
        entry = job["entry"]
        if result.get("error"):
            entry["PhraseSynonyms"] = {}
            entry["PhraseStatus"] = "built"
            continue
        try:
            parsed = llm.parse_json(result["text"])
        except Exception:
            entry["PhraseSynonyms"] = {}
            entry["PhraseStatus"] = "built"
            continue
        raw = parsed.get("phrases") if isinstance(parsed, dict) else parsed
        if not isinstance(raw, list):
            raw = []
        ready = []
        for item in raw[:5]:
            kept, _reason = validate_phrase(
                item, word, word_grade, job["sentences"], blocked_words, entry.get("POS"),
                check_meaning=False,
            )
            if kept is None:
                continue
            ready.append(kept)
        parsed_jobs.append((job, ready))

    # Meaning checks are independent yes/no LLM calls, so run them together.
    meaning_rows = []
    meaning_index = []
    for job, ready in parsed_jobs:
        for kept in ready:
            meaning_rows.append((kept["phrase"], job["sentences"]))
            meaning_index.append((job, kept))
    meaning_ok = _meaning_ok_many(word, meaning_rows) if meaning_rows else []
    scored_by_entry = {}
    for (job, kept), passed in zip(meaning_index, meaning_ok):
        if not passed:
            continue
        scored_by_entry.setdefault(id(job["entry"]), []).append(kept)

    for job, _ready in parsed_jobs:
        entry = job["entry"]
        scored = scored_by_entry.get(id(entry), [])
        scored.sort(key=lambda row: row["fit"], reverse=True)
        top = scored[:3]
        buckets = {}
        for row in top:
            buckets.setdefault(str(row["grade"]), []).append({
                "phrase": row["phrase"],
                "head": row["head"],
                "transitive_ok": row["transitive_ok"],
            })
        entry["PhraseSynonyms"] = buckets
        entry["PhraseStatus"] = "built"
        kept_total += len(top)
    return kept_total
