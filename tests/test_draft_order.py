"""Draft page order (2 Dec 2026): in "The Cloud Dragon's Whistle" Pages 3-6 of the Pages 3-7 draft failed their checks
and were skipped, so the Page 7 ending (with "The End.") was published as Page 3. The draft now stops at the first page
that fails (the pages after it never move up), and a page before the last that ends with "The End" fails.
Run: python tests/test_draft_order.py <backend folder>"""
import asyncio, os, sys, random, json
sys.path.insert(0, os.path.dirname(__file__))
from harness import *
import harness as H
from app.services import story_service as S

Q._ALLOW_OLD_VERSIONS = False
fails = 0
def check(ok, what):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + what)

svc = StoryService(FakeRepo())
req = make_request(childName="Maura", age=8, theme="dragons", moral="sharing", gender="boy")
good = [AIFRIC[i] for i in range(2, 7)]          # fixture Pages 3-7 (all pass on their own)
bad = "Tiny page."                                # fails the length check

# 1. Unit: keep_order stops at the first failure; the old behaviour (other story types) is unchanged.
out = svc._valid_generated_pages([bad] + good[1:], 5, request=req, start_page_number=3, keep_order=True)
check(out == [], f"draft: a failed Page 3 stops the batch (nothing slides into Page 3) - got {len(out)} pages")
out = svc._valid_generated_pages(good[:2] + [bad] + good[3:], 5, request=req, start_page_number=3, keep_order=True)
check(len(out) == 2 and out[0].startswith(good[0][:30]) and out[1].startswith(good[1][:30]), "draft: Pages 3-4 kept in order, stops at the failed Page 5")
out_old = svc._valid_generated_pages([bad] + good[1:], 5, request=req, start_page_number=3)
check(len(out_old) == 4, "without keep_order (all other callers) nothing changes")

# 2. Unit: "The End" before the last page fails; on the last page it is fine.
ended = good[0].rstrip() + "\n\nThe End."
out = svc._valid_generated_pages([ended] + good[1:], 5, request=req, start_page_number=3, keep_order=True)
check(out == [], "a Page 3 ending in 'The End.' fails")
last = good[4].rstrip() + "\n\nThe End."
out = svc._valid_generated_pages(good[:4] + [last], 5, request=req, start_page_number=3, keep_order=True)
check(len(out) == 5, "'The End.' on Page 7 is fine")

# 3. End to end: the draft comes back with Page 3 too short -> the published Page 3 is never the ending.
_orig = S.StoryService._generate_content_sync
def _draft_bad_p3(self, prompt, *a, **k):
    ctx = Q.GEN_CTX.get()
    if ctx and ctx[0] == "draft":
        pages = [{"page": 3, "text": bad}] + [{"page": n, "text": AIFRIC[n - 1] + (" The End." if n == 7 else "")} for n in range(4, 8)]
        return H.Resp(json.dumps({"pages": [p["text"] for p in pages]}))
    return _orig(self, prompt, *a, **k)
S.StoryService._generate_content_sync = _draft_bad_p3
random.seed(42); CALLS.clear()
repo = FakeRepo(); svc2 = StoryService(repo); req2 = make_request(childName="Emily", age=8, theme="dragons", moral="kindness")
d = asyncio.run(svc2.generate_story_first_page(req2, None))
asyncio.run(svc2.complete_story_background(request=req2, user_id="u1", story_id="s1", title=d["title"], current_pages=d["pages"],
                                           companion=None, expected_pages=svc2._intended_page_count(req2)))
S.StoryService._generate_content_sync = _orig
published = [u.get("pages") for u in repo.updates if isinstance(u, dict) and u.get("pages")]
p3s = [p[2] for p in published if len(p) >= 3]
check(p3s and not any("The End" in p for p in p3s), "the published Page 3 is never an ending")
final = published[-1] if published else []
check(len(final) == 7 and not any("The End" in p for p in final[:-1]) and final[2] != final[-1], "the finished story has 7 pages, no early 'The End', and Page 3 is not the ending")

print(f"\nFAILURES: {fails}" if fails else "\nFAILURES: none")
sys.exit(1 if fails else 0)
