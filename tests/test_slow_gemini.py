"""Slow Gemini (1 Dec 2026): Bedtime retries a slow call on the backup model, never leaves a story stuck after
Page 1, and tries the backup model before the emergency Page 1. Story Worlds are untouched.
Run: python tests/test_slow_gemini.py <backend folder>"""
import asyncio, os, sys, random
sys.path.insert(0, os.path.dirname(__file__))
from harness import *
from app.services import story_service as S

Q._ALLOW_OLD_VERSIONS = False
fails = 0
def check(ok, what):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + what)

# Short limits so the test runs in seconds (servers keep 12 s / 25 s / 60 s / 18 s / 15 s).
S.BACKGROUND_PAGE_TIMEOUT_SECONDS = 0.4
Q.BEDTIME_SLOW_RETRY_TIMEOUT_SECONDS = 3.0
Q.BEDTIME_LAST_CHANCE_TIMEOUT_SECONDS = 3.0
S.FIRST_PAGE_SOFT_LIMIT_SECONDS = 0.4
Q.PAGE1_EXTRA_WAIT_SECONDS = 0.1
Q.BEDTIME_PAGE1_BACKUP_TIMEOUT_SECONDS = 3.0
import app.services.story_quality as _q2
for name in ("DRAFT_TIMEOUT_SECONDS", "DRAFT_TIMEOUT_SECONDS_SLOW"):
    if hasattr(_q2, name): setattr(_q2, name, 1.0)

def run(**kw):
    random.seed(42); CALLS.clear(); MODELS_USED.clear()
    repo = FakeRepo(); svc = StoryService(repo); req = make_request(**kw)
    d = asyncio.run(svc.generate_story_first_page(req, None))
    asyncio.run(svc.complete_story_background(request=req, user_id="u1", story_id="s1", title=d["title"], current_pages=d["pages"],
                                              companion=None, expected_pages=svc._intended_page_count(req)))
    final = [u for u in repo.updates if "pages" in u]
    pages = final[-1]["pages"] if final else d["pages"]
    traces = [u["generation_trace"] for u in repo.updates if "generation_trace" in u]
    return d, pages, (traces[-1] if traces else {})

check(Q.slow_backup_model() == "gemini-3.6-flash", "the backup model is gemini-3.6-flash")

# 1. Slow pages: the story still completes, on the backup model.
os.environ["FAKE_SLOW_PRIMARY"] = "1.5:continuation"
d, pages, tr = run(childName="Emily", age=8, theme="dragons", moral="kindness")
events = [e.get("event") for e in (tr.get("events") or [])]
check(len(pages) == 7, f"slow pages: the story still has all 7 pages (got {len(pages)})")
check("slow_backup" in events, "a slow page is retried on the backup model (trace event)")
check(any(h == "continuation" and m.startswith("backup:gemini-3.6-flash") for h, m in MODELS_USED), "the retry really used the backup model")
check(not any(h == "page1" and m != "primary" for h, m in MODELS_USED), "Page 1 (not slow) stayed on the main model")
check(Q.SLOW_BACKUP_MODEL_CTX.get() is None, "the backup setting does not leak out of the story")

# 2. Page 1 slow: the backup model writes Page 1 instead of the emergency page.
os.environ["FAKE_SLOW_PRIMARY"] = "1.5:page1"
d, pages, tr = run(childName="Emily", age=8, theme="princess", moral="patience")
check(d.get("first_page_generation_source") == "gemini_primary" and "Aifric" in (d["pages"] or [""])[0], "slow Page 1: written by the backup model, not the emergency page")
check(any(h == "page1" and m.startswith("backup:") for h, m in MODELS_USED), "Page 1 retry used the backup model")
check(tr.get("page1_source_backup") == "gemini-3.6-flash", "the trace records that Page 1 came from the backup model")

# 3. Everything slow, even the backup: the emergency page has no moral in it.
os.environ["FAKE_SLOW_PRIMARY"] = "4:page1"
_orig = Q.BEDTIME_PAGE1_BACKUP_TIMEOUT_SECONDS; Q.BEDTIME_PAGE1_BACKUP_TIMEOUT_SECONDS = 0.01
bad_words = ("promis", "listen before rushing", "be brave", "chose to share", "lesson", "patien")
seen_bad = []
for seed in range(12):
    random.seed(seed); CALLS.clear()
    svc = StoryService(FakeRepo()); req = make_request(childName="Emily", age=6, theme="princess", moral="patience")
    fb = svc._build_first_page_fallback(req, None)
    p = (fb.get("pages") or [""])[0].lower()
    import re as _re
    seen_bad += [w for w in bad_words if _re.search(r"\b" + _re.escape(w), p) and not _re.search(r"\b" + _re.escape(w) + r"ly\b", p)]
check(not seen_bad, f"the emergency Page 1 never states a moral or a promise (found: {sorted(set(seen_bad))})")
src = open(S.__file__).read()
check("promised to listen before rushing" not in src and "como una promesa" not in src and "comme une promesse" not in src
      and "wie ein Versprechen" not in src and "come una promessa" not in src, "no 'promise' lines left in any language's emergency page")
Q.BEDTIME_PAGE1_BACKUP_TIMEOUT_SECONDS = _orig

# 4. Never stuck: main model slow for every page and the normal retries all fail -> the last-chance try finishes it.
os.environ["FAKE_SLOW_PRIMARY"] = "1.5:continuation"
_orig_retry = Q.BEDTIME_SLOW_RETRY_TIMEOUT_SECONDS; Q.BEDTIME_SLOW_RETRY_TIMEOUT_SECONDS = 0.4  # the backup "times out" too...
os.environ["FAKE_BACKUP_SLOW_UNTIL_LAST"] = "1"
d, pages, tr = run(childName="Emily", age=8, theme="space", moral="kindness")
Q.BEDTIME_SLOW_RETRY_TIMEOUT_SECONDS = _orig_retry; os.environ.pop("FAKE_BACKUP_SLOW_UNTIL_LAST")
events = [e.get("event") for e in (tr.get("events") or [])]
check(len(pages) == 7, f"even when the quick retries fail, the story is finished, not left at Page 1 (got {len(pages)} pages)")
check("last_chance" in events, "the finish came from the last-chance try on the backup model")
os.environ.pop("FAKE_SLOW_PRIMARY")

# 5. Story Worlds-style requests are not affected (the backup logic is Bedtime only).
check("bedtime_slow_retry = self._v8_applies(request)" in src and "if not batch_pages and self._v8_applies(request):" in src
      and "if self._v8_applies(request):\n                    # Bedtime (1 Dec 2026): try the backup model once" in src,
      "the slow-backup logic is switched on only for Bedtime (v8) stories")

print(f"\nFAILURES: {fails}" if fails else "\nFAILURES: none")
sys.exit(1 if fails else 0)
