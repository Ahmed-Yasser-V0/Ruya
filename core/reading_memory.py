"""Reading memory: Ru'ya remembers the text it read, so the user can ask about it later.

  "What was written on the medicine box?"   "كان مكتوب إيه على الورقة امبارح؟"

- Every text read aloud ("Read text" / "Summarize") is saved with its time in data/reading.db.
  Text only: no pictures are kept. Old reads are deleted after KEEP_DAYS.
- A question is answered from those saved reads only:
    1. the most likely reads are found (words in common, plus "today" / "yesterday" hints,
       plus the last few reads),
    2. the local language model (Ollama on this computer, the same one Raqib uses) answers in
       one or two short sentences and says when it was read,
    3. without Ollama, Ru'ya reads out the closest saved text instead.
- Nothing leaves the device. "Forget what I read" / "امسح اللي قريته" wipes the memory.
"""
import datetime as dt
import json
import os
import re
import sqlite3
import threading
import urllib.error
import urllib.request

from core.models import path

DATA_DIR = os.environ.get("RUYA_DATA") or path("data")
ENABLED = os.environ.get("RUYA_MEMORY", "1") != "0"
KEEP_DAYS = int(os.environ.get("RUYA_MEMORY_DAYS", "30"))
MAX_READS = 3000
OLLAMA = os.environ.get("RUYA_OLLAMA", "http://127.0.0.1:11434").rstrip("/")
MODEL = os.environ.get("RUYA_MODEL", "qwen3:4b")
_lock = threading.Lock()

STOP_WORDS = set("""
a an the is was were what which who where when how did do does i me my you it of on in at to for from and or
that this these those there any about read written write say said tell show last time ago today yesterday
كان كانت مكتوب مكتوبة ايه إيه اية ايش على علي في فى من عن اللي الي الذي التي ده دي دا هو هي انا أنا قريت قريته
قريتها قرأت اقرا اقرأ امتى إمتى النهارده النهاردة امبارح إمبارح افتكر فكرني قولي قول هل كام فين بتاع بتاعة
""".split())
TODAY_WORDS = ("today", "this morning", "tonight", "النهارده", "النهاردة", "انهارده", "الصبح", "اليوم")
YESTERDAY_WORDS = ("yesterday", "امبارح", "إمبارح", "أمس", "امس")


def set_data_dir(folder):
    global DATA_DIR
    DATA_DIR = folder


def _db():
    os.makedirs(DATA_DIR, exist_ok=True)
    con = sqlite3.connect(os.path.join(DATA_DIR, "reading.db"), timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("CREATE TABLE IF NOT EXISTS reads (id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, kind TEXT, "
                "lang TEXT, text TEXT)")
    con.execute("CREATE INDEX IF NOT EXISTS reads_at ON reads (at)")
    return con


def _now():
    return dt.datetime.now()


def _norm(text):
    """Lower-case, Arabic letters unified (أإآ→ا, ة→ه, ى→ي), Arabic digits → 0-9, no diacritics."""
    t = str(text or "").lower()
    t = re.sub(r"[ً-ْـ]", "", t)                       # tashkeel, tatweel
    t = t.translate(str.maketrans("أإآةى٠١٢٣٤٥٦٧٨٩", "اااهي0123456789"))
    return t


AR_PREFIXES = ("وال", "بال", "فال", "كال", "لل", "ال")


def _stem(word):
    """الشارع → شارع, والدوا → دوا: Arabic article prefixes don't change what a word is about."""
    for p in AR_PREFIXES:
        if word.startswith(p) and len(word) - len(p) >= 3:
            return word[len(p):]
    return word


def _words(text):
    return [_stem(w) for w in re.findall(r"[\w]+", _norm(text)) if len(w) > 1 and w not in STOP_WORDS]


# ---------------------------------------
# Saving
# ---------------------------------------
def save(text, kind="text", lang="en", now=None):
    """Remember a text that was just read aloud. Returns True if it was saved."""
    text = " ".join(str(text or "").split())
    if not ENABLED or len(text) < 3:
        return False
    now = now or _now()
    with _lock, _db() as con:
        last = con.execute("SELECT text, at FROM reads ORDER BY id DESC LIMIT 1").fetchone()
        if last and last["text"] == text and \
                (now - dt.datetime.fromisoformat(last["at"])).total_seconds() < 300:
            return False                                              # the same page read twice in a row
        con.execute("INSERT INTO reads (at, kind, lang, text) VALUES (?,?,?,?)",
                    (now.isoformat(timespec="seconds"), kind, lang, text[:4000]))
        cutoff = (now - dt.timedelta(days=KEEP_DAYS)).isoformat(timespec="seconds")
        con.execute("DELETE FROM reads WHERE at < ?", (cutoff,))
        con.execute(f"DELETE FROM reads WHERE id NOT IN (SELECT id FROM reads ORDER BY id DESC LIMIT {MAX_READS})")
    return True


def forget_all():
    with _lock, _db() as con:
        n = con.execute("SELECT COUNT(*) FROM reads").fetchone()[0]
        con.execute("DELETE FROM reads")
    return n


def recent(limit=10):
    with _db() as con:
        return [dict(r) for r in con.execute("SELECT * FROM reads ORDER BY id DESC LIMIT ?", (limit,))]


# ---------------------------------------
# Finding the reads a question is about
# ---------------------------------------
def _day_hint(question, now):
    q = _norm(question)
    if any(_norm(w) in q for w in YESTERDAY_WORDS):
        return (now - dt.timedelta(days=1)).date()
    if any(_norm(w) in q for w in TODAY_WORDS):
        return now.date()
    return None


def find(question, now=None, limit=6):
    """The saved reads most likely to hold the answer, best first."""
    now = now or _now()
    words = set(_words(question))
    day = _day_hint(question, now)
    with _db() as con:
        rows = [dict(r) for r in con.execute("SELECT * FROM reads ORDER BY id DESC LIMIT 500")]
    scored = []
    for i, r in enumerate(rows):                                      # i = 0 is the newest
        when = dt.datetime.fromisoformat(r["at"])
        if day and when.date() != day:
            continue
        text_words = set(_words(r["text"]))
        hits = len(words & text_words)
        partial = sum(1 for w in words if len(w) >= 4 and w not in text_words and w in _norm(r["text"]))
        score = hits * 3 + partial * 2 + max(0, 5 - i) * 0.3          # recent reads break ties
        if words and hits == 0 and partial == 0 and i >= 3:
            continue                                                  # unrelated and not recent
        scored.append((score, r))
    scored.sort(key=lambda s: -s[0])
    return [r for _, r in scored[:limit]]


# ---------------------------------------
# Answering
# ---------------------------------------
def when_text(at, lang, now=None):
    now = now or _now()
    t = dt.datetime.fromisoformat(at)
    hour = t.strftime("%I:%M").lstrip("0")
    ar = lang == "ar"
    if t.date() == now.date():
        day = "النهارده" if ar else "today"
    elif t.date() == (now - dt.timedelta(days=1)).date():
        day = "امبارح" if ar else "yesterday"
    else:
        days = (now.date() - t.date()).days
        day = f"من {days} أيام" if ar else f"{days} days ago"
    part = ("الصبح" if t.hour < 12 else "بالليل" if t.hour >= 18 else "الضهر") if ar else \
           ("in the morning" if t.hour < 12 else "in the evening" if t.hour >= 18 else "in the afternoon")
    return f"{day} الساعة {hour} {part}" if ar else f"{day} at {hour} {part}"


def _ollama_ready(timeout=2):
    try:
        with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=timeout) as r:
            names = {m.get("name", "") for m in json.loads(r.read().decode()).get("models", [])}
        return MODEL in names or f"{MODEL}:latest" in names
    except (urllib.error.URLError, OSError, ValueError):
        return False


def _chat(messages):
    body = json.dumps({"model": MODEL, "messages": messages, "stream": False, "think": False,
                       "options": {"temperature": 0.1, "num_predict": 160}}).encode()
    req = urllib.request.Request(OLLAMA + "/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        text = json.loads(r.read().decode()).get("message", {}).get("content", "")
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def _prompt(question, reads, lang, now):
    notes = "\n".join(f"[{i + 1}] read {when_text(r['at'], 'en', now)}: {r['text'][:700]}"
                      for i, r in enumerate(reads))
    style = ("Answer in short, simple Egyptian Arabic (عامية مصرية)." if lang == "ar"
             else "Answer in short, simple English.")
    system = ("You help a blind person remember text their smart glasses read aloud earlier. "
              "Use ONLY the saved reads below; never guess or add facts. "
              "Answer in at most two short sentences that are easy to hear, and say when it was read "
              "(for example 'today at 3:10'). Read out numbers, doses and dates exactly as written. "
              "If the reads don't contain the answer, say you didn't find it in what you read. " + style +
              "\n\nSaved reads, newest first:\n" + notes)
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def answer(question, lang="en", now=None):
    """Spoken answer to a question about something read earlier."""
    now = now or _now()
    ar = lang == "ar"
    if not ENABLED:
        return "ذاكرة القراية مقفولة." if ar else "Reading memory is turned off."
    if not recent(1):
        return "لسه ماقريتش حاجة أفتكرها." if ar else "I haven't read anything yet to remember."
    reads = find(question, now)
    if not reads:
        return "مالقيتش ده في الحاجات اللي قريتها." if ar else "I didn't find that in what I read."
    if _ollama_ready():
        try:
            reply = re.sub(r"<think>.*?</think>", "", _chat(_prompt(question, reads, lang, now)), flags=re.S).strip()
            if reply:
                return reply
        except (urllib.error.URLError, OSError, ValueError):
            pass
    best = reads[0]
    snippet = best["text"] if len(best["text"]) <= 220 else best["text"][:220].rsplit(" ", 1)[0] + "…"
    return (f"أقرب حاجة لقيتها، قريتها {when_text(best['at'], 'ar', now)}: {snippet}" if ar
            else f"The closest thing I read was {when_text(best['at'], 'en', now)}: {snippet}")


def summary(lang="en", now=None):
    """What has been read today, for "what did I read?"."""
    now = now or _now()
    ar = lang == "ar"
    today = [r for r in recent(50) if dt.datetime.fromisoformat(r["at"]).date() == now.date()]
    if not today:
        last = recent(1)
        if not last:
            return "لسه ماقريتش حاجة أفتكرها." if ar else "I haven't read anything yet to remember."
        r = last[0]
        return (f"النهارده ماقريتش حاجة. آخر حاجة كانت {when_text(r['at'], 'ar', now)}: {r['text'][:160]}" if ar
                else f"Nothing read today. The last read was {when_text(r['at'], 'en', now)}: {r['text'][:160]}")
    r = today[0]
    n = len(today)
    return (f"قريت {n} {'حاجة' if n == 1 else 'حاجات'} النهارده. آخرها {when_text(r['at'], 'ar', now)}: {r['text'][:160]}" if ar
            else f"I read {n} thing{'s' if n > 1 else ''} today. The last, {when_text(r['at'], 'en', now)}: {r['text'][:160]}")
