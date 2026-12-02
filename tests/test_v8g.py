"""v8g (2 Dec 2026): one story recipe, fun first. On by default; BEDTIME_V8G=0 is the emergency off switch.

Checks every clash from the rule audit (project doc "rule-clash-audit-2026-12-02") is gone when v8g is on, that the
owner's rules are all still there, and that with v8g off nothing changes."""
import asyncio, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from harness import *  # noqa
from app.services import story_v8 as V8, story_v8g as G

Q._ALLOW_OLD_VERSIONS = False  # real server behaviour: Bedtime locked, v8f on
FAILS = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


def prompts_for(age, v8g, theme="princess", moral="bravery", name="Emily"):
    os.environ["BEDTIME_V8G"] = "1" if v8g else "0"
    CALLS.clear()

    async def main():
        svc = StoryService(FakeRepo())
        req = make_request(childName=name, age=age, theme=theme, moral=moral)
        d = await svc.generate_story_first_page(req, None)
        await svc.complete_story_background(request=req, user_id="u1", story_id="s1", title=d["title"],
                                            current_pages=d["pages"], companion=None, expected_pages=7)
    asyncio.run(main())
    out = {}
    for k, p in CALLS:
        out.setdefault(k, []).append(p)
    return out


# ---- switch -------------------------------------------------------------
os.environ.pop("BEDTIME_V8G", None)
check(V8.v8g_enabled() and V8.current_build() == G.V8G_BUILD, "v8g is ON by default (no setting)")
os.environ["BEDTIME_V8G"] = "0"
check(not V8.v8g_enabled() and V8.current_build() == V8.V8F_BUILD, "BEDTIME_V8G=0 is the off switch: back to v8f exactly")
os.environ["BEDTIME_V8G"] = "1"
check(V8.v8g_enabled(), "BEDTIME_V8G=1 also means on")
check(V8.current_build() == G.V8G_BUILD, "build label shows v8g when on")
check(V8.current_rubric() == V8.V8F_RUBRIC, "the scorer is unchanged (same rubric), so old and new are marked the same way")

# ---- the blocks ---------------------------------------------------------
recipe = V8.design_block(6)
check(recipe.startswith("HOW TO TELL THIS STORY"), "the recipe comes first")
order = [recipe.find(h) for h in ("1. ALWAYS", "2. THE FLOW", "3. FUN TO HEAR", "4. KEEP IT SIMPLE", "5. NICE TO HAVE")]
check(all(i >= 0 for i in order) and order == sorted(order), "priority ladder: always > flow > fun > simple > nice to have")
check("the higher one wins" in recipe, "the writer is told which rule wins when two pull against each other")
check("never copy it" in recipe, "the voice sample is marked: never copy it")
check(V8.voice_block(6) == "" and V8.peril_block(6) == "", "voice and safety are said once (in the recipe), not again")
for b_age in (3, 6, 9):
    r = V8.design_block(b_age)
    check("Safe to copy" in r and "dangerous wild animals" in r and "Only family the parent added" in r,
          f"age {b_age}: safety, wild animals and family are in ALWAYS")
    check("happy and settled" in r and "back where" in r, f"age {b_age}: a calm, happy close back where it began (not sleepy)")
    check("sounds" in r.lower() and "Talking" in r and "funny on every page" in r and "Feelings you can hear" in r,
          f"age {b_age}: fun to hear: sounds, talking, something funny, feelings")
    check("join in" not in r and "never ask the listener" in r, f"age {b_age}: listen only (no join-in)")

check(V8.choose_shapes(6, []) == [] and V8.shape_line("swap", 6) == "", "no random plot shape (one shape: the page map)")
pm = V8.page_map_block("escalating_tries", 6, range(2, 8))
check("plot shape" not in pm.lower() and "ESCALATING" not in pm, "the page map ignores any old plot shape")
check("THE FLOW" in pm, "the page map points to the flow (said once)")
check(recipe.count("big moment") == 1 and "Page 7: the big moment" in recipe, "'big moment' means Page 7 only")
check("Page 5: the near miss" in recipe and "Every open question is answered" in recipe,
      "Page 5 is the near miss and questions are answered by Page 5")
check("the page ends just before it works" in recipe, "Page 6 ends just before it works")
check("something new happens on every page" in recipe, "the middle keeps moving (old momentum rule, said once)")
# 2 Dec live check fixes
check("Never the same action on two pages" in recipe and "no random accident" in recipe,
      "Pages 3-5: never the same action twice, no random accidents (Moon Roll, Dragon Mailbag)")
check("drift off" not in recipe and "Never end on sleep" in recipe and "ready for bed" in V8.ending_block(7),
      "not sleepy: no 'ready for sleep' ending (Moon Roll)")
check("sparkling" in recipe and "sparkled" in recipe, "the worn-out words list is back (sparkled, sparkling)")
check("no jumping or leaping off rocks" in recipe, "safe to copy: no leaping off rocks (Moon Roll)")
check("no climbing ladders" in recipe, "safe to copy: no climbing ladders (Sky Paints)")
# v8g b: plan checks and the passive-ending check
keys = {k: (req, d) for k, req, d in V8.plan_check_keys()}
check(keys.get("stakes_fit", (False,))[0] is True and "unrelated clock" in keys["stakes_fit"][1],
      "plan check: stakes must come from the Page 1 problem (not an unrelated clock)")
check(keys.get("child_final_moment", (False,))[0] is True, "plan check: the child has an active final moment")
check("random accident" in keys["middle_varied"][1] and "stuck" in keys["middle_varied"][1],
      "plan check: the middle never repeats an action or uses a random accident")
check(bool(G.passive_ending("Old Toby painted a moon. Emily sat under her giant yellow umbrella, watching the sky.", "Emily", "girl")),
      "ending check: 'Emily sat ... watching' is sent back")
check(bool(G.passive_ending("Esmy sat on the soft mats and smiled. The kitten purred in its sleep.", "Esmy", "girl")),
      "ending check: the child sitting and smiling in the second-last sentence is sent back")
check(G.passive_ending("Chester polished the leaf. Zoe laughed, sitting back on her log, happy.", "Zoe", "girl") is None,
      "ending check: an active final moment ('Zoe laughed, sitting back') is kept")
check(G.passive_ending("The garden was calm. Emily cheered as the rocket flew.", "Emily", "girl") is None,
      "ending check: a cheering child is kept")
# v8g c: sound words don't count as sentences (Night Vet's Tickle, 2 Dec: Page 3 held back, 3 needless rewrites)
night_vet_p3 = ('"Maybe this is yours," Emily said to the owl. She tried to nudge the purple wool with the back-scratcher. '
                'But her eager hands wobbled! Boing! The humming ball bounced straight into the tiny badger\'s bib. Snuffle! '
                'The badger wiped his nose on a bandage in surprise, and the owl softly hooted a gentle laugh. Click-clack! '
                'Oh no! The heavy clinic door latch shifted closer into place.')
check(V8.read_aloud_issue(night_vet_p3, 6) is None, "a page full of sound words is not 'too long' (sounds don't count)")
nine_real = " ".join(f"Emily walked to the old blue door number {i} and knocked twice." for i in range(10))
check(V8.read_aloud_issue(nine_real, 6) is not None, "a page with 10 real sentences is still sent back")
check('Sound words such as "Boing!" are not counted' in recipe, "the writer is told sounds don't count as sentences")
# v8g d: water, objects, grown-up words, Spanish endings (2 Dec real stories)
check("edge of deep water" in recipe, "safe to copy: no standing at the edge of deep water (Star Ferry jetty)")
check("Things stay where they were last put" in recipe and "remembers it" in recipe,
      "objects stay where they were put; the child remembers, never 'spots' as new (Shuffling Maze, Sky Painter)")
ec2 = V8.editor_checklist()
check("follow every important object page by page" in ec2 and "edge of deep water" in ec2,
      "editor tracks objects page by page and checks water safety")
check(bool(G.passive_ending("Maura cheered. Maura kicked off his boots, completely happy to just sit in the sweet-smelling straw.", "Maura", "boy")),
      "ending check: 'happy to just sit' is sent back (Haystack Hop)")
check(bool(G.passive_ending("El erizo volvió a casa. Emily se sentó en la hierba y sonrió.", "Emily", "girl", "es")),
      "ending check (Spanish): 'Emily se sentó ... y sonrió' is sent back")
check(G.passive_ending("Emily dio un salto de alegría y saludó con la mano cuando el autobús arrancó. El viaje continuaba, suave y tranquilo.", "Emily", "girl", "es") is None,
      "ending check (Spanish): an active ending ('dio un salto de alegría') is kept")
check(G.passive_ending("Emily sat down.", "Emily", "girl", "fr") is None, "ending check: other languages untouched")
ferry = "Every star skittered away the second she lunged. The star nestled right between them."
check(G.grown_up_words(ferry, 6) == ["skittered", "lunged", "nestled"], "grown-up words found for age 6 (Star Ferry)")
check(G.grown_up_words(ferry, 8) == [] and G.grown_up_words(ferry, 6, "es") == [], "grown-up words: ages 3-6 and English only")
check(G.grown_up_words("Emily hopped and giggled at the duck.", 6) == [], "simple words pass")
os.environ["BEDTIME_V8G"] = "0"
check(V8.read_aloud_issue(night_vet_p3, 6) is not None, "off switch: the old sentence count exactly")
check("stakes_fit" not in [k for k, _, _ in V8.plan_check_keys()], "off switch: the old plan checks exactly")
os.environ["BEDTIME_V8G"] = "1"
check("near miss" in V8.page_map_block(None, 6, [5]) and "big moment" in V8.page_map_block(None, 6, [7]),
      "a one-page rewrite still gets that page's job")

eb = V8.ending_block(7)
check("at least as long" not in eb and "about as long as the other pages" in eb, "one Page 7 length rule (about as long)")
check("Never end on the child only sitting, resting or watching" in eb and "sharing a snack or warm drink" in eb,
      "owner's rule kept: no sit-and-watch or snack endings")
check("never takes it over" in eb and "last delight" in eb and "echo Page 1" in eb,
      "owner's rules kept: the child's moment, one last delight, calm circle close")
check("nothing left to explain" in eb, "Page 6 has one job (the idea in action)")
check("use the\n  plan's payoff if it names one" in eb or "plan's payoff if it names one" in eb, "the writer lands the planned last delight (Quacking Crowns lost it)")
check(G.final_page_min(65) == 52, "the code's Page 7 minimum matches 'about as long' (80% of a normal page)")

check("brave," not in V8.language_block(6, "- Allow only a few gentle story words in the whole story: clue, promise, puzzled, patient, brave, hidden."),
      "the moral words are off the writer's word list")
check(G.editor_age_standard("words: clue, brave, hidden.") == "words: clue, hidden.", "the editor uses the same word list (moral words off)")
ec = V8.editor_checklist()
check(ec.startswith("- FUN TO HEAR (check this first"), "the editor's first question is: is it fun to hear?")
check(ec.count("check this first") == 1 and "most important" not in ec, "only one check claims to be first")
check("contradicts an earlier page" in " ".join(ec.split()) and "never pays off (especially anything on Page 1)" in " ".join(ec.split()),
      "the editor checks contradictions and Page 1 set-ups (the Quacking Crowns slips)")
check("already worked there" in ec and "is missing" in ec, "the editor still flags an early win and a missing delight")
check(V8.hook_block("misunderstanding").startswith("WHAT THE CHILD WANTS") and "One want only" in V8.hook_block("misunderstanding"),
      "the hook is the kind of want, one want only")
check("plot_shape: write \"page_map\"" in V8.outline_instructions() and "NEAR MISS on Page 5" in V8.outline_instructions(),
      "the outline asks for no plot shape and calls Page 5 the near miss")
check("answered_by_page6" in [k for k, _, _ in V8.plan_check_keys()] and
      all("Page 2-6 beat" not in d for _, _, d in V8.plan_check_keys()), "the plan check asks for answers by Page 5")

# ---- the real prompts, age 6 --------------------------------------------
on = prompts_for(6, True)
off = prompts_for(6, False)
draft_on = [p for p in on["continuation"] if "Write exactly 5 new pages" in p][0]
draft_off = [p for p in off["continuation"] if "Write exactly 5 new pages" in p][0]
w_on, w_off = len(draft_on.split()), len(draft_off.split())
print(f"     Pages 3-7 writer instructions: {w_off} words (v8f) -> {w_on} words (v8g)")
check(w_on < w_off * 0.85, "the Pages 3-7 writer gets clearly shorter instructions")
check(draft_on.find("3. FUN TO HEAR") < draft_on.find("STORY RULES"), "fun comes before the rules in the writer's instructions")
check(draft_on.find("WORN-OUT TROPES") > draft_on.find("STORY RULES"), "the bans come last")
for k, ps in on.items():
    for p in ps:
        if k in ("page1", "plan", "continuation", "rewrite"):
            check("PLOT SHAPE" not in p and "plot shape sets" not in p and "ESCALATING TRIES" not in p and "THE SWAP" not in p,
                  f"{k}: no plot shape anywhere")
            check("at least as long as the pages before" not in p, f"{k}: no 'at least as long' clash")
            check("The big moment: the most exciting page" not in p, f"{k}: Page 5 is never called the big moment")
plan_on = on["plan"][0]
check("Page 2-6 beat" not in plan_on and "setback: the near miss on Page 5" in plan_on, "plan: questions by Page 5; setback = near miss")
check(plan_on.count("NOTHING TO COPY") == 0 and "Safe to copy" in plan_on, "plan: safety said once")
check("FAIR ANSWER" in plan_on and "THE CHILD DOES IT" in plan_on and "THE MORAL IS SHOWN" in plan_on,
      "plan: fair answer, the child does it, moral shown (all kept)")
check("FAMILY" in plan_on and "NAMES" in plan_on, "plan: family and names rules kept")
for p in on["page1"]:
    check("WHAT THE CHILD WANTS" in p and "HOOK FOR THIS STORY" not in p, "Page 1: the hook is the kind of want")
ed = on["editor"][0]
check("FUN TO HEAR" in ed and ", brave," not in ed, "editor prompt: fun first, moral word off its list")
check(on["score"][0] == off["score"][0].replace(V8.V8F_BUILD, G.V8G_BUILD) or
      re.sub(r"\s+", " ", on["score"][0])[:400] == re.sub(r"\s+", " ", off["score"][0])[:400],
      "the scorer's instructions are the same with v8g on or off")
check(re.search(r"\bbrave\b", draft_on.split("STORY RULES")[0]) is None, "no 'brave' recommended anywhere before the rules")

# ---- other ages still build ---------------------------------------------
for age, theme in ((3, "animals"), (8, "space"), (12, "dragons")):
    ps = prompts_for(age, True, theme=theme, moral="kindness", name="Zoe")
    check("continuation" in ps and "editor" in ps, f"age {age}: a v8g story builds end to end")
ps = prompts_for(2, True, theme="animals", moral="kindness", name="Tom")
check(not any("HOW TO TELL THIS STORY" in p for v in ps.values() for p in v), "ages 0-2: v8g changes nothing")

os.environ.pop("BEDTIME_V8G", None)
print("FAILURES:", FAILS or "none")
sys.exit(1 if FAILS else 0)
