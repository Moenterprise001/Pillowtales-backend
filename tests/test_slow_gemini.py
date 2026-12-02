"""Slow Gemini (1 Dec 2026): Bedtime retries a slow call on the backup model, never leaves a story stuck after
Page 1, and tries the backup model before the emergency Page 1. Story Worlds are untouched.
Run: python tests/test_slow_gemini.py <backend folder>"""
import asyncio, os, sys, random, time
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

KEEP_WINDOW = False
def run(**kw):
    random.seed(42); CALLS.clear(); MODELS_USED.clear(); ROLES_USED.clear()
    if not KEEP_WINDOW: Q.reset_slow_window()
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

# 6. Slow plan (1 Dec evening, "Emily and the Pillow Harbour"): the plan is written on the backup model, not skipped.
_plan_orig = (Q.PLAN_TIMEOUT_SECONDS, Q.PLAN_FAST_TIMEOUT_SECONDS, Q.PLAN_BACKUP_TIMEOUT_SECONDS)
Q.PLAN_TIMEOUT_SECONDS, Q.PLAN_FAST_TIMEOUT_SECONDS, Q.PLAN_BACKUP_TIMEOUT_SECONDS = 0.4, 0.4, 3.0
os.environ["FAKE_SLOW_PRIMARY"] = "1.5:plan"
d, pages, tr = run(childName="Emily", age=6, theme="adventure", moral="kindness")
events = [e.get("event") for e in (tr.get("events") or [])]
check(tr.get("plan_status") == "ok", f"slow plan: the story still gets a plan (plan_status={tr.get('plan_status')})")
check("plan_slow_backup" in events, "the slow plan was retried on the backup model (trace event)")
check(any(h == "plan" and m.startswith("backup:gemini-3.6-flash") for h, m in MODELS_USED), "the plan retry really used the backup model")
_plan = tr.get("plan") if isinstance(tr.get("plan"), dict) else {}
if isinstance(tr.get("plan"), str):
    import json as _j; _plan = _j.loads(tr["plan"])
check(bool(_plan.get("final_image")), "the plan has its payoff (final_image), so the ending is planned")
check("slow_evening" in events, "the story remembers it is a slow evening")
check(len(pages) == 7, f"slow plan: all 7 pages (got {len(pages)})")
cont = [m for r, h, m in ROLES_USED if h == "continuation" and r != "draft"]
check(cont and all(m.startswith("backup:") for m in cont), f"after a slow plan, later pages go straight to the backup ({cont})")
check(not any(h == "plan_check" and m == "primary" for h, m in MODELS_USED), "after a slow plan, the plan check uses the backup model too")

# 7. Slow Page 1: Page 2 does not waste time on the slow model first.
os.environ["FAKE_SLOW_PRIMARY"] = "1.5:page1"
d, pages, tr = run(childName="Emily", age=8, theme="princess", moral="patience")
events = tr.get("events") or []
cont = [m for r, h, m in ROLES_USED if h == "continuation" and r != "draft"]
check(cont and all(m.startswith("backup:") for m in cont), f"after a slow Page 1, Pages 2+ start on the backup ({cont})")
check(not any(e.get("event") == "page_retry" and "timed out" in str(e.get("previous_rejection")) for e in events),
      "after a slow Page 1, no page times out on the slow model first")
check(any(e.get("event") == "slow_evening" and e.get("reason") == "page1" for e in events), "the trace says why: Page 1 was slow")

# 8. A normal evening: nothing changes (no backup anywhere, plan thinks as before).
os.environ.pop("FAKE_SLOW_PRIMARY")
d, pages, tr = run(childName="Emily", age=8, theme="dragons", moral="kindness")
events = [e.get("event") for e in (tr.get("events") or [])]
check(not any(m != "primary" for h, m in MODELS_USED), "normal evening: every call stays on the main models")
check("slow_evening" not in events and "plan_slow_backup" not in events, "normal evening: no slow-evening events")
check(tr.get("plan_status") == "ok" and len(pages) == 7, "normal evening: plan ok and 7 pages")
Q.PLAN_TIMEOUT_SECONDS, Q.PLAN_FAST_TIMEOUT_SECONDS, Q.PLAN_BACKUP_TIMEOUT_SECONDS = _plan_orig

# 9. The Pages 3-7 draft model is never switched to the backup by a slow evening.
os.environ["FAKE_SLOW_PRIMARY"] = "1.5:page1"
d, pages, tr = run(childName="Emily", age=8, theme="princess", moral="patience")
os.environ.pop("FAKE_SLOW_PRIMARY")
drafts = [m for r, h, m in ROLES_USED if r == "draft"]
check(drafts and all(m == "primary" for m in drafts), f"slow evening: the Pages 3-7 draft stays on its own model ({drafts})")
src = open(S.__file__).read()
check('gen_role != "draft" and _quality.slow_evening(request)' in src, "a slow evening never moves the Pages 3-7 draft to the backup")

# 10. 2 Dec: a timeout opens a 30-minute slow window: the NEXT story plans straight on the backup, with thinking.
_plan_orig = (Q.PLAN_TIMEOUT_SECONDS, Q.PLAN_FAST_TIMEOUT_SECONDS, Q.PLAN_BACKUP_TIMEOUT_SECONDS)
Q.PLAN_TIMEOUT_SECONDS, Q.PLAN_FAST_TIMEOUT_SECONDS, Q.PLAN_BACKUP_TIMEOUT_SECONDS = 0.4, 0.4, 3.0
os.environ["FAKE_SLOW_PRIMARY"] = "1.5:plan"
d, pages, tr = run(childName="Emily", age=6, theme="adventure", moral="kindness")
check(Q.slow_window_open(), "a slow plan opens the slow window for the next stories")
KEEP_WINDOW = True; THINKING.clear()
d, pages, tr = run(childName="Zoe", age=8, theme="space", moral="kindness")
KEEP_WINDOW = False
ev = tr.get("events") or []
check(any(e.get("event") == "slow_evening" and e.get("reason") == "recent" for e in ev), "the next story knows it is a slow window (reason: recent)")
check(not any(e.get("event") == "plan_thinking_timeout" for e in ev), "the next story does not waste 20 s on the slow model first")
plans = [m for r, h, m in ROLES_USED if h == "plan"]
check(plans and all(m.startswith("backup:") for m in plans), f"the next story's plan is on the backup ({plans})")
check(Q.PLAN_BACKUP_THINKING_BUDGET in THINKING and tr.get("plan_thinking_budget") == Q.PLAN_BACKUP_THINKING_BUDGET,
      f"the backup plan gets a short thinking budget ({THINKING})")
check(tr.get("plan_status") == "ok" and len(pages) == 7, "the next story: plan ok and 7 pages")
# the window closes after 30 minutes -> the main model is tried again
Q._SLOW_UNTIL = time.time() - 1
check(not Q.slow_window_open(), "after 30 minutes the window is closed")
os.environ.pop("FAKE_SLOW_PRIMARY")
KEEP_WINDOW = True
d, pages, tr = run(childName="Zoe", age=8, theme="space", moral="kindness")
KEEP_WINDOW = False
check(all(m == "primary" for r, h, m in ROLES_USED if h == "plan"), "after the window closes, plans go back to the main model")

# 11. The backup refuses thinking (an error, not a timeout): the plan is still written, without thinking.
_orig_gen = StoryService._generate_content_sync
def _no_thinking(self, prompt, schema=None, max_tokens=None, thinking=None):
    if Q.SLOW_BACKUP_MODEL_CTX.get() and thinking and prompt.startswith("You are the story editor"):
        raise ValueError("thinking not supported by this model")
    return _orig_gen(self, prompt, schema, max_tokens, thinking)
StoryService._generate_content_sync = _no_thinking
Q.mark_slow_evening(make_request(childName="X", age=6, theme="space", moral="kindness"), "test")
KEEP_WINDOW = True
d, pages, tr = run(childName="Emily", age=6, theme="space", moral="bravery")
KEEP_WINDOW = False
StoryService._generate_content_sync = _orig_gen
ev = [e.get("event") for e in (tr.get("events") or [])]
check("plan_backup_thinking_error" in ev and tr.get("plan_status") == "ok", "backup refuses thinking -> plan written without thinking")
Q.PLAN_TIMEOUT_SECONDS, Q.PLAN_FAST_TIMEOUT_SECONDS, Q.PLAN_BACKUP_TIMEOUT_SECONDS = _plan_orig
Q.reset_slow_window()

# 13. 2 Dec (c): the plan race. The main model is slow -> after PLAN_RACE_AFTER_SECONDS the backup starts (with thinking) and wins.
_pr = (Q.PLAN_TIMEOUT_SECONDS, Q.PLAN_RACE_AFTER_SECONDS)
Q.PLAN_TIMEOUT_SECONDS, Q.PLAN_RACE_AFTER_SECONDS = 5.0, 0.3
os.environ["FAKE_SLOW_PRIMARY"] = "2.0:plan"
THINKING.clear()
d, pages, tr = run(childName="Zoe", age=8, theme="space", moral="kindness")
os.environ.pop("FAKE_SLOW_PRIMARY")
ev = [e.get("event") for e in (tr.get("events") or [])]
check("plan_race_backup_started" in ev and "plan_slow_backup" in ev and "plan_thinking_timeout" not in ev, f"race: the backup starts early and wins ({ev[:4]})")
check(tr.get("plan_thinking_budget") == Q.PLAN_BACKUP_THINKING_BUDGET and (tr.get("plan_ms") or 99999) < 1900, f"race: the winning plan had thinking and came before the slow main model ({tr.get('plan_ms')} ms)")
check(Q.slow_window_open() and len(pages) == 7 and tr.get("plan_status") == "ok", "race: the slow window opens, plan ok, 7 pages")
Q.reset_slow_window()
d, pages, tr = run(childName="Zoe", age=8, theme="space", moral="kindness")
ev = [e.get("event") for e in (tr.get("events") or [])]
check(not any(e.startswith("plan_race") for e in ev) and tr.get("plan_thinking_budget") == Q.plan_thinking_budget(), "race: a fast main model never starts the backup")
Q.PLAN_TIMEOUT_SECONDS, Q.PLAN_RACE_AFTER_SECONDS = _pr
Q.reset_slow_window()

# 12. The scorer: on a slow day it scores on the backup; a slow main model gets one try on the backup.
_orig_gen = StoryService._generate_content_sync
SCORED = []
def _slow_scorer(self, prompt, *a, **k):
    ctx = Q.GEN_CTX.get()
    if ctx and ctx[0] == "scorer":
        SCORED.append(Q.SLOW_BACKUP_MODEL_CTX.get() or "primary")
        if not Q.SLOW_BACKUP_MODEL_CTX.get() and os.environ.get("SLOW_SCORER"):
            import time as _t; _t.sleep(1.5)
    return _orig_gen(self, prompt, *a, **k)
StoryService._generate_content_sync = _slow_scorer
_st = Q.SCORE_TIMEOUT_SECONDS; Q.SCORE_TIMEOUT_SECONDS = 0.5
os.environ["SLOW_SCORER"] = "1"
d, pages, tr = run(childName="Zoe", age=8, theme="space", moral="kindness")
check(SCORED[:2] == ["primary", "gemini-3.6-flash"] and (tr.get("score") or {}).get("overall") is not None and tr.get("score_model") == "gemini-3.6-flash",
      f"a slow scorer retries on the backup and the story is scored ({SCORED})")
os.environ.pop("SLOW_SCORER"); SCORED.clear()
os.environ["FAKE_SLOW_PRIMARY"] = "1.5:page1"
d, pages, tr = run(childName="Emily", age=6, theme="princess", moral="patience")
os.environ.pop("FAKE_SLOW_PRIMARY")
check(SCORED == ["gemini-3.6-flash"] and (tr.get("score") or {}).get("overall") is not None, f"on a slow day the scorer goes straight to the backup ({SCORED})")
SCORED.clear()
d, pages, tr = run(childName="Zoe", age=8, theme="space", moral="kindness")
check(SCORED == ["primary"] and "score_model" not in tr, f"a normal day: the scorer stays on the main model ({SCORED})")
Q.SCORE_TIMEOUT_SECONDS = _st; StoryService._generate_content_sync = _orig_gen
Q.reset_slow_window()

print(f"\nFAILURES: {fails}" if fails else "\nFAILURES: none")
sys.exit(1 if fails else 0)
