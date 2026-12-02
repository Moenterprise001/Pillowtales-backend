"""Page 3 early (2 Dec 2026): Page 3 goes live as soon as the Pages 3-7 draft arrives (after the instant checks),
so parents reading a short Page 1-2 (young children) or on a slow evening aren't kept waiting by the editor.
On a slow evening the editor and its page fixes run on the backup model. Bedtime only.
Run: python tests/test_page3_early.py <backend folder>"""
import asyncio, os, sys, random, json
sys.path.insert(0, os.path.dirname(__file__))
from harness import *
from app.services import story_service as S

Q._ALLOW_OLD_VERSIONS = False
fails = 0
def check(ok, what):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + what)

class Repo(FakeRepo):
    def update(self, sid, uid, values):
        self.updates.append(json.loads(json.dumps(values, default=str))); return values

S.BACKGROUND_PAGE_TIMEOUT_SECONDS = 0.4
Q.BEDTIME_SLOW_RETRY_TIMEOUT_SECONDS = 3.0
S.FIRST_PAGE_SOFT_LIMIT_SECONDS = 0.4
Q.PAGE1_EXTRA_WAIT_SECONDS = 0.1
Q.BEDTIME_PAGE1_BACKUP_TIMEOUT_SECONDS = 3.0

# Read-aloud check control: "real" (as shipped), "off" (every page passes), "p3_bad" (only the draft's Page 3 fails;
# the quick fix, which adds "She grinned at the result.", passes).
_real_read_aloud = S._v8mod.read_aloud_issue
READ = {"mode": "off"}
def _read_aloud(text, age):
    if READ["mode"] == "real":
        return _real_read_aloud(text, age)
    if READ["mode"] == "p3_bad" and text.startswith(AIFRIC[2][:40]) and "She grinned at the result." not in text:
        return "11 sentences (at most 8)"
    return None
S._v8mod.read_aloud_issue = _read_aloud

SEEN = {}
_orig_editor = StoryService._draft_editor_and_rewrite
async def _spy(self, *a, **k):
    repo = self.story_repository if hasattr(self, "story_repository") else None
    ups = getattr(repo, "updates", None)
    if ups is None:
        ups = next((v.updates for v in vars(self).values() if hasattr(v, "updates")), [])
    SEEN["pages_live_before_editor"] = max([len(u.get("pages") or []) for u in ups] or [0])
    return await _orig_editor(self, *a, **k)
StoryService._draft_editor_and_rewrite = _spy

def run(**kw):
    random.seed(42); CALLS.clear(); MODELS_USED.clear(); ROLES_USED.clear(); SEEN.clear(); Q.reset_slow_window()
    repo = Repo(); svc = StoryService(repo); req = make_request(**kw)
    d = asyncio.run(svc.generate_story_first_page(req, None))
    asyncio.run(svc.complete_story_background(request=req, user_id="u1", story_id="s1", title=d["title"], current_pages=d["pages"],
                                              companion=None, expected_pages=svc._intended_page_count(req)))
    done = [u for u in repo.updates if u.get("generation_status") == "complete"]
    tr = Q.get_trace(req)
    return repo, (done[-1]["pages"] if done else []), tr

def live3(repo):
    """The text of Page 3 the first time it was published."""
    for u in repo.updates:
        if len(u.get("pages") or []) >= 3:
            return u["pages"][2]
    return None

# 1. Normal evening, age 8: Page 3 is live before the editor starts; the editor still runs on Pages 4-7.
repo, pages, tr = run(childName="Emily", age=8, theme="dragons", moral="patience")
dr = tr.get("draft_revise") or {}
check(dr.get("page3_early") is True, "Page 3 goes live straight from the draft")
check(SEEN.get("pages_live_before_editor", 0) >= 3, f"Page 3 is already live when the editor starts ({SEEN.get('pages_live_before_editor')} pages live)")
check(any(h == "editor" for r, h, m in ROLES_USED) and 4 in (dr.get("rewritten_pages") or []), "the editor still reads the story and polishes Page 4")
check(len(pages) == 7 and pages[2] == live3(repo), "the final Page 3 is the one parents already saw")
check(all(m == "primary" for r, h, m in ROLES_USED if h in ("editor", "rewrite")), "normal evening: editor and fixes stay on the main model")
check("editor_model" not in dr, "normal evening: no backup editor recorded")

# 2. Youngest children (age 3): same, Page 3 early.
repo, pages, tr = run(childName="Esmy", age=3, theme="princess", moral="kindness")
check((tr.get("draft_revise") or {}).get("page3_early") is True and len(pages) == 7, "age 3: Page 3 goes live straight from the draft")

# 3. The editor asks to change Page 3: Page 3 is already live, so it is left as it is (Pages 4-7 still polished).
os.environ["FAKE_EDITOR_P3"] = "1"
repo, pages, tr = run(childName="Emily", age=6, theme="dragons", moral="patience")
os.environ.pop("FAKE_EDITOR_P3")
dr = tr.get("draft_revise") or {}
check(3 not in (dr.get("rewritten_pages") or []) and 3 not in [t["page"] for t in dr.get("rewrite_requested") or []],
      f"editor's Page 3 note dropped because Page 3 is live ({dr.get('rewrite_requested')})")
check(pages[2] == live3(repo) and 4 in [t["page"] for t in dr.get("rewrite_requested") or []], "Page 3 unchanged, Page 4 still sent for polishing")

# 3b. Page 3 hard to read aloud: it gets a quick fix of its own, then goes live before the editor.
READ["mode"] = "p3_bad"
repo, pages, tr = run(childName="Emily", age=8, theme="princess", moral="kindness")
dr = tr.get("draft_revise") or {}
check(dr.get("page3_early") is True and "Hard to read aloud" in (dr.get("page3_quick_fix") or ""), "Page 3 hard to read aloud -> quick fix, then live")
check(SEEN.get("pages_live_before_editor", 0) >= 3 and "She grinned at the result." in (live3(repo) or ""), "the fixed Page 3 is live before the editor starts")
check(3 in (dr.get("rewritten_pages") or []) and pages[2] == live3(repo), "Page 3 recorded as rewritten and never changed again")
check(any(e.get("event") == "page3_early" and e.get("fixed") for e in tr.get("events") or []), "trace: page3_early (fixed)")
# the quick fix doesn't help -> Page 3 is not shown early; it is fixed with the other pages, as before
READ["mode"] = "real"
repo, pages, tr = run(childName="Emily", age=8, theme="dragons", moral="patience")
dr = tr.get("draft_revise") or {}
check(not dr.get("page3_early") and dr.get("page3_quick_fix") and len(pages) == 7, "quick fix fails its check -> Page 3 waits for the normal rewrite, story completes")
READ["mode"] = "off"

# 4. Moral word on Page 3 in the draft: Page 3 waits and is fixed before anyone sees it (as before).
os.environ["FAKE_DRAFT_LEAK"] = "3"
repo, pages, tr = run(childName="Emily", age=8, theme="dragons", moral="patience")
os.environ.pop("FAKE_DRAFT_LEAK")
dr = tr.get("draft_revise") or {}
check(3 in (dr.get("rewritten_pages") or []) and "moral word" in (dr.get("page3_quick_fix") or ""), "moral word on Page 3 -> quick fix before it is shown")
check(not any("patience" in p.lower() for u in repo.updates for p in (u.get("pages") or [])), "the moral word is never published")

# 5. Slow evening (slow Page 1): the editor and its fixes run on the backup model; Page 3 still early.
os.environ["FAKE_SLOW_PRIMARY"] = "1.5:page1"
repo, pages, tr = run(childName="Emily", age=6, theme="princess", moral="kindness")
os.environ.pop("FAKE_SLOW_PRIMARY")
dr = tr.get("draft_revise") or {}
ed = [m for r, h, m in ROLES_USED if h == "editor"]; rw = [m for r, h, m in ROLES_USED if h == "rewrite"]
check(ed and all(m.startswith("backup:gemini-3.6-flash") for m in ed), f"slow evening: the editor runs on the backup ({ed})")
check(rw and all(m.startswith("backup:") for m in rw), f"slow evening: the page fixes run on the backup ({rw})")
check(dr.get("editor_model") == "gemini-3.6-flash" and dr.get("page3_early") is True and len(pages) == 7, "slow evening: recorded, Page 3 early, 7 pages")
drafts = [m for r, h, m in ROLES_USED if r == "draft"]
check(drafts and all(m == "primary" for m in drafts), f"slow evening: the Pages 3-7 draft stays on its own model ({drafts})")
check(Q.SLOW_BACKUP_MODEL_CTX.get() is None, "the backup setting does not leak out of the story")

# 6. Bedtime only.
src = open(S.__file__).read()
check("if (self._v8_applies(request) and first_new in (2, 3)" in src and "edit_backup = self._v8_applies(request) and" in src,
      "Page 3 early and the backup editor are switched on only for Bedtime (v8) stories")

print(f"\nFAILURES: {fails}" if fails else "\nFAILURES: none")
sys.exit(1 if fails else 0)
