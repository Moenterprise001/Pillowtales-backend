"""v8f (28 Nov 2026): the last page is a payoff (result + one last delight), never a quiet sit-and-watch, and a
last page under the age's length is sent back. Run: python tests/test_v8f.py <backend folder>"""
import os as _os; _os.environ["BEDTIME_V8G"] = "0"  # this file checks v8f/v8e (v8g is the default since 2 Dec)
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
check(V8.current_build() == "bedtime_v8f=20261202c", "version label is bedtime_v8f=20261202c")
check(V8.current_rubric() == "v8f-20261202c", "rubric is v8f-20261202c")

# the brief
eb = V8.ending_block(7)
check("BIG MOMENT" in eb and "IT WORKS" in eb and "ONE LAST DELIGHT" in eb, "the last page is the big moment (it works), then one last delight")
check("The page ends just before it works" in eb, "2 Dec: Page 6 ends just before the idea works")
check("the child is at the centre" in eb and "never takes it over" in eb, "2 Dec: the child is at the centre of the last page")
check("a warm image" not in eb, "the old 'a warm image' option is gone")
check("Never end on the child only sitting, resting or watching" in eb, "sit-and-watch endings are ruled out")
check("sharing a snack or warm drink" in eb, "the shared-snack ending is ruled out")
check("for example" in eb.lower() or "never reuse" in eb.lower(), "examples are marked as examples (not to be copied)")
check("delight" in V8.editor_checklist() and "is missing" in V8.editor_checklist(), "the editor checks the last page for a delight")
check("already fully worked before it" in V8.editor_checklist(), "2 Dec: the editor flags a story already finished before the last page")
crit = dict(V8.score_criteria())
check("big moment lands on the final page" in crit["satisfying_ending"] and "only aftermath" in crit["satisfying_ending"] and "7 at most" in crit["satisfying_ending"], "2 Dec: the scorer caps aftermath-only and sit-and-watch endings")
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
check("Page 7 BIG MOMENT, written as what happens" in plan and "never a description of a scene" in plan, "the planner names the actual big moment, not a scene")
check("It is answered on Page 7" in plan and "it starts on Page 6 and works on Page 7" in plan, "2 Dec: the planner puts the answer on Page 7")
check("<sidekick>" not in plan and "so relieved" not in plan, "2 Dec: the sidekick fill-in formula is gone")
check("a promise broken" not in plan, "2 Dec: the 'promise broken' example is gone")
check(any("Use the plan's" in p and "payoff if it names one" in p for k, p in calls if k == "continuation"), "the page writer is told to land the planned delight")
eb2 = V8.ending_block(7)
check(eb2.index("IT WORKS") < eb2.index("ONE LAST DELIGHT"), "the idea works before the last delight")
check("never the same" in eb2 and "has NOT happened before" in eb2, "the delight must be new, never a replay of an earlier action")
check("idea works" in plan and "Page 1 want comes true" in plan and "has not happened" in plan, "the planner plans it working, then a new delight")
spine_cont = [p for k, p in calls if k == "continuation"]
check(any("Answered on Page 7:" in p and "works on Page 7" in p for p in spine_cont), "2 Dec: the page writer's plan notes say it is answered on Page 7")
pc = [p for k, p in calls if k == "plan_check"]
check(pc and "The Page 7 beat is the big moment" in pc[0], "2 Dec: the plan check wants the big moment on Page 7")
check("replays an earlier action" in V8.editor_checklist() and "does not show the" in V8.editor_checklist(), "the editor flags replays and a missing want")
check("belongs to a side character while the child watches" in V8.editor_checklist(), "2 Dec: the editor flags a last moment taken over by a side character")
check(any("BIG MOMENT" in p for k, p in calls if k == "continuation"), "the page writer gets the big-moment brief")
import re as _re
check(not _re.search(r"\b(she|her)\b", V8.ending_block(7) + V8.V8F_PLAN_FINAL + V8.EDITOR_V8F), "2 Dec: the ending rules use no she/her (works for boys)")

# a short last page is sent back with the payoff brief
os.environ["FAKE_DRAFT_FINAL_SHORT"] = "1"
prompts, calls, traces = run(childName="Zoe", age=8, theme="space", moral="kindness")
rw = [p for k, p in calls if k == "rewrite"]
check(any("the last page has 78 words; it needs at least 90" in p and "Make it the big-moment page" in p for p in rw), "a short last page is rewritten as the big-moment page")
p7 = [p[p.index("PAGE 7:"):].split("PAGE MAP:")[0] for p in rw if "PAGE 7:" in p]
check(bool(p7) and "Make it the big-moment page" in p7[0] and "nothing new added" not in p7[0], "the page 7 rewrite gets one consistent brief (no 'nothing new added' clash)")
os.environ.pop("FAKE_DRAFT_FINAL_SHORT")

# 2 Dec (b): a middle that moves, and the child only listens
prompts, calls, _ = run(childName="Tom", age=3, theme="animals", moral="")
plan3 = next(p for k, p in calls if k == "plan")
cont3 = [p for k, p in calls if k == "continuation"]
check("three different kinds of event" in plan3 and "more helpers or one more clue" in plan3, "middle: the planner makes Pages 3, 4 and 5 three different kinds of event")
check(any("Page 4: A surprise that changes the problem" in p for p in cont3), "middle: the page writer gets a role for each of Pages 3-5")
check(not any("can join in" in p for k, p in calls), "listen-only: no instruction asks for the child to join in")
check(any("enjoys hearing" in p for p in cont3) and any("The child listens: the story never asks the listener" in p for p in cont3), "listen-only: refrains are heard, and nothing asks the listener to say or do anything")
pc3 = [p for k, p in calls if k == "plan_check"]
check(pc3 and "middle_varied" in pc3[0], "middle: the plan check checks the middle is varied")
check("Pages 3 to 5: flag a page that repeats" in V8.editor_checklist() and "never asks the listener" in V8.editor_checklist(), "middle and listen-only: the editor flags repeats and join-in lines")
check("more helpers or one more clue counts as repeating" in dict(V8.score_criteria())["pacing"], "middle: the scorer counts 'again, with more helpers' as repeating")

# 2 Dec (c): a fair answer, the child does it, morals shown, the child's final moment and a circle ending
prompts, calls, _ = run(childName="Emily", age=6, theme="space", moral="bravery")
planc = next(p for k, p in calls if k == "plan")
contc = [p for k, p in calls if k == "continuation"]
check("A FAIR ANSWER" in planc and "THE CHILD DOES IT" in planc and "BEDTIME-SIZED TROUBLE" in planc, "(c) the planner gets the fair-answer, child-does-it and bedtime-trouble rules")
check("NOTHING TO COPY THAT COULD HURT" in planc and "could copy and get hurt" in V8.editor_checklist(), "(c) planner and editor: nothing the child does could be copied and hurt a listener")
check("never uses these words: bravery, brave, bravely" in planc and any("Also never use: brave, bravely" in p for p in contc), "(c) planner and page writer are told the moral's close forms")
check(not any(", brave," in p or ", promise," in p or ", patient," in p for k, p in calls if k in ("page1", "continuation")), "(c) brave/promise/patient are off the recommended word lists")
pcc = [p for k, p in calls if k == "plan_check"]
check(pcc and "fair_answer" in pcc[0] and "title_honoured" in pcc[0], "(c) the plan check checks a fair answer and the title")
ebc = V8.ending_block(7)
check("The final moment belongs to the child" in ebc and "echo Page 1" in ebc, "(c) the child owns the final moment, then a calm circle back to Page 1")
check("only waves, watches or smiles" in V8.editor_checklist() and "says, decides or names the moral" in V8.editor_checklist(), "(c) the editor flags a watching child and an announced moral")
check("waves, watches or smiles in the final lines scores 8 at most" in dict(V8.score_criteria())["satisfying_ending"], "(c) the scorer caps a child who only waves at the end")
check("is good and is not marked down" in dict(V8.score_criteria())["satisfying_ending"] and "it is the circle ending" in V8.editor_checklist(),
      "(c) a calm closing line AFTER the child's moment is not marked down by the scorer or the editor")
svc = StoryService(FakeRepo())
rq = make_request(childName="Emily", age=6, theme="space", moral="bravery")
check(svc._standard_bedtime_moral_leak_reason(rq, pages=["Emily bravely jumped."]) == "moral_close_form_in_page_1", "(c) 'bravely' is caught for bravery")
check(svc._standard_bedtime_moral_leak_reason(rq, pages=["Emily jumped across the gap."]) is None, "(c) a page without the moral is fine")
rk = make_request(childName="Emily", age=6, theme="space", moral="kindness")
check(svc._standard_bedtime_moral_leak_reason(rk, pages=["It was a kind of magic."]) is None, "(c) 'a kind of' is not caught for kindness")
rs = make_request(childName="Emily", age=6, theme="space", moral="sharing")
check(svc._standard_bedtime_moral_leak_reason(rs, pages=["They could share the mountain!"]) == "moral_close_form_in_page_1", "(c) 'share' is caught for sharing")

# ages 0-2 and Story Worlds don't get it
_, calls2, _ = run(childName="Ana", age=2, theme="animals", moral="")
check(not any("BIG MOMENT" in p for k, p in calls2), "ages 0-2 are unchanged (no big-moment brief)")

# switching v8f off gives v8e exactly (tests only)
Q._ALLOW_OLD_VERSIONS = True; os.environ["BEDTIME_V8"] = "1"; os.environ["BEDTIME_V8F"] = "0"
check(V8.moral_close_forms("bravery") == [] and "A FAIR ANSWER" not in V8.V8F_FINAL_PAGE and "final moment belongs" not in V8.ending_block(7), "BEDTIME_V8F=0: no close forms, old final page")
check("can join in" in V8.design_block(4) and "colour Pages 2-5" not in V8.page_map_block("escalating_tries", 6, range(2, 8)), "BEDTIME_V8F=0: v8e wording for the middle and refrains is untouched")
check(V8.current_build() == "bedtime_v8e=20261122" and "a warm image" in V8.ending_block(7) and "child's own act solves it" in V8.ending_block(7) and "is answered by Page 6. Page 7 is the happy result" in V8.editor_checklist(), "BEDTIME_V8F=0 (tests only) gives back v8e")
os.environ.pop("BEDTIME_V8F"); Q._ALLOW_OLD_VERSIONS = False

print(f"\nFAILURES: {fails}" if fails else "\nFAILURES: none")
sys.exit(1 if fails else 0)
