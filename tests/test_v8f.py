"""v8f (28 Nov 2026): the last page is a payoff (result + one last delight), never a quiet sit-and-watch, and a
last page under the age's length is sent back. Run: python tests/test_v8f.py <backend folder>"""
import asyncio, os, sys, random, json
sys.path.insert(0, os.path.dirname(__file__))
from harness import *
from app.services import story_v8 as V8

Q._ALLOW_OLD_VERSIONS = False  # as a server runs it
fails = 0
def check(ok, what):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + what)

def run(**kw):
    random.seed(42); CALLS.clear()
    repo = FakeRepo(); svc = StoryService(repo); req = make_request(**kw)
    d = asyncio.run(svc.generate_story_first_page(req, None))
    asyncio.run(svc.complete_story_background(request=req, user_id="u1", story_id="s1", title=d["title"], current_pages=d["pages"],
                                              companion=None, expected_pages=svc._intended_page_count(req)))
    traces = [u[2]["generation_trace"] for u in repo.updates if isinstance(u, tuple) and len(u) > 2 and isinstance(u[2], dict) and "generation_trace" in u[2]] \
        if repo.updates and isinstance(repo.updates[0], tuple) else []
    return [p for k, p in CALLS], CALLS[:], traces

# labels
check(V8.current_build() == "bedtime_v8f=20261201", "version label is bedtime_v8f=20261201")
check(V8.current_rubric() == "v8f-20261128", "rubric is v8f-20261128")

# the brief
eb = V8.ending_block(7)
check("PAYOFF page" in eb and "ONE LAST DELIGHT" in eb, "the last-page rule asks for the payoff and one last delight")
check("a warm image" not in eb, "the old 'a warm image' option is gone")
check("Never end on the child only sitting, resting or watching" in eb, "sit-and-watch endings are ruled out")
check("sharing a snack or warm drink" in eb, "the shared-snack ending is ruled out")
check("for example" in eb.lower() or "never reuse" in eb.lower(), "examples are marked as examples (not to be copied)")
check("has no last" in V8.editor_checklist() and "delight" in V8.editor_checklist(), "the editor checks the last page for a delight")
crit = dict(V8.score_criteria())
check("ONE LAST DELIGHT" in crit["satisfying_ending"] and "7 at most" in crit["satisfying_ending"], "the scorer rewards the payoff and caps sit-and-watch endings")
check(set(crit) == set(dict(V8.SCORE_CRITERIA_V8E)), "the scorer has the same criteria as v8e (only the wording changed)")

# the measured check
txt = lambda n: " ".join(["word"] * n) + ". The End."
check(V8.final_page_short(txt(81), 90) is not None, "an 81-word last page is short at age 8 (minimum 90)")
check(V8.final_page_short(txt(95), 90) is None, "a 95-word last page passes")
check(V8.final_page_short(txt(90), 90) is None, "'The End' is not counted, and exactly the minimum passes")
check(V8.final_page_short("", None) is None and V8.final_page_short(txt(10), 0) is None, "no minimum means no check")

# prompts in a real run
prompts, calls, _ = run(childName="Zoe", age=8, theme="space", moral="kindness")
plan = next(p for k, p in calls if k == "plan")
check("written as the actual moment, not a picture" in plan and "never a description of a scene" in plan, "the planner names the actual last laugh or twist, not a scene")
check("never reuse it" in plan, "the planner's example is a form only (never reused)")
check(any("Use the plan's" in p and "payoff if it names one" in p for k, p in calls if k == "continuation"), "the page writer is told to land the planned delight")
eb2 = V8.ending_block(7)
check("CLOSE THE STORY FIRST" in eb2 and eb2.index("CLOSE THE STORY FIRST") < eb2.index("ONE LAST DELIGHT"), "the last page closes the story before the delight")
check("never the same action" in eb2 and "has NOT happened before" in eb2, "the delight must be new, never a replay of an earlier action")
check("first the" in plan and "Page 1 want fulfilled" in plan and "never the same action replayed" in plan, "the planner plans closure first and a new twist")
check("replays an" in V8.editor_checklist() and "does not first show the Page 1 want fulfilled" in V8.editor_checklist(), "the editor flags replays and missing closure")
check("planned payoff is missing or reduced to a closing line" in V8.editor_checklist(), "the editor checks the planned delight was written")
check(any("PAYOFF page" in p for k, p in calls if k == "continuation"), "the page writer gets the payoff brief")

# a short last page is sent back with the payoff brief
os.environ["FAKE_DRAFT_FINAL_SHORT"] = "1"
prompts, calls, traces = run(childName="Zoe", age=8, theme="space", moral="kindness")
rw = [p for k, p in calls if k == "rewrite"]
check(any("the last page has 78 words; it needs at least 90" in p and "Make it the payoff page" in p for p in rw), "a short last page is rewritten as the payoff page")
p7 = [p[p.index("PAGE 7:"):].split("PAGE MAP:")[0] for p in rw if "PAGE 7:" in p]
check(bool(p7) and "Make it the payoff page" in p7[0] and "nothing new added" not in p7[0], "the page 7 rewrite gets one consistent brief (no 'nothing new added' clash)")
os.environ.pop("FAKE_DRAFT_FINAL_SHORT")

# ages 0-2 and Story Worlds don't get it
_, calls2, _ = run(childName="Ana", age=2, theme="animals", moral="")
check(not any("PAYOFF page" in p for k, p in calls2), "ages 0-2 are unchanged (no payoff brief)")

# switching v8f off gives v8e exactly (tests only)
Q._ALLOW_OLD_VERSIONS = True; os.environ["BEDTIME_V8"] = "1"; os.environ["BEDTIME_V8F"] = "0"
check(V8.current_build() == "bedtime_v8e=20261122" and "a warm image" in V8.ending_block(7), "BEDTIME_V8F=0 (tests only) gives back v8e")
os.environ.pop("BEDTIME_V8F"); Q._ALLOW_OLD_VERSIONS = False

print(f"\nFAILURES: {fails}" if fails else "\nFAILURES: none")
sys.exit(1 if fails else 0)
