"""Bedtime Stories v8 (12 Nov 2026): fix causes, not symptoms.

LOCKED (24 Nov 2026): Bedtime always runs the signed-off version (v8 + v8d + v8e). The old
switches (BEDTIME_V8, BEDTIME_V8D, BEDTIME_V8E, BEDTIME_PROMPTS_V5 and the quality switches) are
ignored on servers; only the offline tests can still reach the old paths, to prove nothing else moved.

What v8 changes (see the project doc "v8-rule-review"):
1. Outline first. Each Page 1 candidate also returns a short outline of the whole
   story (want, solution object, big moment, ending, time of day, plot shape) in
   the same call. The judge picks the best whole story; the planner expands it.
2. Story design by age: 3-4, 5-7 and 8+ get different designs.
3. One instruction per idea. The rules are merged, contradictions are removed, and
   the checkers check only what the writer was told.
4. Owner decisions (12 Nov): adventure and excitement are wanted at every age
   (peril by age); the ending is a happy, satisfying finish that makes the child ask
   for another story, not a sleepy wind-down; Page 6 answers every question and
   Page 7 shows the result; the child never touches dangerous wild animals.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, Iterable, List, Optional

from app.services import story_quality as Q

V8C_BUILD = "bedtime_v8c=20261113"
V8D_BUILD = "bedtime_v8d=20261121"
V8C_RUBRIC = "v8c-20261113"
V8D_RUBRIC = "v8d-20261121"


def v8d_enabled() -> bool:
    """v8d (21 Nov 2026): read-aloud excellence. On by default with v8; BEDTIME_V8D=0 gives back v8c exactly."""
    return Q.bedtime_switch_on("BEDTIME_V8D")


V8E_BUILD = "bedtime_v8e=20261122"
V8E_RUBRIC = "v8e-20261122"


def v8e_enabled() -> bool:
    """v8e (22 Nov 2026): the solution must really work, the child is in charge, the ending fits its time and place.
    Builds on v8d. BEDTIME_V8E=0 gives back v8d exactly (and BEDTIME_V8D=0 gives back v8c)."""
    return v8d_enabled() and Q.bedtime_switch_on("BEDTIME_V8E")


V8F_BUILD = "bedtime_v8f=20261202c"  # 2 Dec: Page 7 big moment; (b) middle, listen-only; (c) a fair answer, the child's last moment, circle ending
V8F_RUBRIC = "v8f-20261202c"


def v8f_enabled() -> bool:
    """v8f (28 Nov 2026): the last page is a payoff, not a quiet sit-and-watch. Builds on v8e.
    Locked on for servers; only the offline tests can switch it off (BEDTIME_V8F=0 gives back v8e exactly)."""
    return v8e_enabled() and Q.bedtime_switch_on("BEDTIME_V8F")


def v8g_enabled() -> bool:
    """v8g (2 Dec 2026): one story recipe, fun first (see story_v8g.py). On by default; BEDTIME_V8G=0 is the emergency
    off switch (back to v8f exactly)."""
    from app.services import story_v8g as G
    return v8f_enabled() and G.switch_on()


def _G():
    """The v8g module when v8g is on, else None."""
    from app.services import story_v8g as G
    return G if v8g_enabled() else None


def current_build() -> str:
    if _G():
        return _G().V8G_BUILD
    if v8f_enabled():
        return V8F_BUILD
    return V8E_BUILD if v8e_enabled() else V8D_BUILD if v8d_enabled() else V8C_BUILD


def current_rubric() -> str:
    if v8f_enabled():
        return V8F_RUBRIC
    return V8E_RUBRIC if v8e_enabled() else V8D_RUBRIC if v8d_enabled() else V8C_RUBRIC


# v8f (28 Nov 2026), from the owner ("not sure the ending was fantastic, seems to be short") and a look at the last
# 10 stories: 7 of 10 ended with the child sitting quietly, sharing a warm treat or watching ("Emily sat beside Gumble
# in the sunny window. They shared a warm slice..."), and every recent age-8 last page was under its length. The old
# Page 7 rule offered "a last laugh, a warm image, or the refrain"; the writer nearly always took "a warm image".
# 2 Dec 2026 (owner: "it doesn't feel like a proper ending"): in 13 of 14 stories the child's idea had already worked
# on Page 6, so Page 7 was aftermath plus a sidekick's joke while the child watched. The big moment now lands on Page 7.
V8F_FINAL_PAGE = (
    "- Page {final}: the BIG MOMENT, in this order.\n"
    "  1. IT WORKS: the child's idea from Page {prev} succeeds, here on this page, and what the child wanted on Page 1\n"
    "     actually happens (for example only: the parade marches, the dragon flies home). This is the most exciting\n"
    "     moment of the story, and the child is at the centre of it.\n"
    "  2. Then ONE LAST DELIGHT that only happens because of what the child did: a surprise, a laugh or a reward, made\n"
    "     from characters and things already in the story. It has NOT happened before in this story (never the same\n"
    "     action replayed). Use the plan's payoff if it names one.\n"
    "  The final moment belongs to the child: something the child does, says or gets (a laugh, a reward, a choice), never\n"
    "  only waving, watching or smiling at something. A side character may share it but never takes it over.\n"
    "  3. Then one or two calm, warm closing lines that echo Page 1, so the story closes like a circle and the listener\n"
    "     feels safe and happy (settled, not asleep). It happens at the story's own time of day.\n"
    "- Never end on the child only sitting, resting or watching, or on sharing a snack or warm drink (unless that food\n"
    "  was the story's big idea). A quiet moment may come after the delight, never instead of it.\n"
    "- Page {final} is a full page: at least as long as the pages before it."
)
# 1 Dec 2026: "Emily and the Ribbon Parade" replayed the Page 3 gag (the hound crashes into the bass drum) as its
# ending, and the story never showed the parade it was all about. The payoff now closes the story first, and the
# delight must be new, not a replay.
V8F_PLAN_FINAL = ("- final_image: the Page 7 BIG MOMENT, written as what happens, in one or two sentences: the child's idea works\n"
                  "  and the Page 1 want comes true, then one last delight (a surprise, a laugh or a reward) that only happens\n"
                  "  because of what the child did. The child is at the centre of it and has the final moment (not waving or\n"
                  "  watching), not a side character. It has not happened\n"
                  "  earlier in the story, at the story's own time of day. Never the child only sitting, resting, watching or\n"
                  "  sharing a snack, and never a description of a scene.")
EDITOR_V8F = """- The last page: flag it if the child's idea had already fully worked before it, so the last page is only
  aftermath (fix the page before it to end just before success, and move the success here); if it does not show the
  Page 1 want coming true; if the last moment belongs to a side character while the child watches; if its last delight
  replays an earlier action or is missing; or if the child only sits, rests, watches or shares a snack INSTEAD of a big
  moment (a calm closing line or two AFTER the child's own moment is good: it is the circle ending).
- Pages 3 to 5: flag a page that repeats the action of the page before (the same try again with more effort or more
  helpers, the same search for one more clue). Fix it by turning it into a surprise that changes the problem.
- The story never asks the listener to say, do, guess or repeat anything; flag any line that does.
- Flag anything the child does that a listener could copy and get hurt doing (climbing on roofs or stacked
  furniture, hot water, stoves, fire, sharp tools); fix it with a safe way to do the same thing.
- Flag a climax that works because of a rule or fact not set up by Page 2, or where helpers do the work while the
  child watches; flag any line where a character says, decides or names the moral out loud.
- Flag the last page if the child only waves, watches or smiles in the final moment, or if it does not end with a
  calm, warm line or two that echo Page 1.
"""


# v8e (22 Nov 2026), from the first live v8d stories: in The Moon Picnic Rocket (age 6) sharing a sandwich "made" a
# too-wide lunch box fit the hatch, a robot sidekick did all the action on Pages 2-5 while Emily watched, and a sunny
# afternoon ended "among the stars".
V8E_CHILD_IN_CHARGE = (
    "\n- THE CHILD IS IN CHARGE: from Page 2 on, the child does something on every page: tries, chooses, notices, makes or\n"
    "  says something that matters. A sidekick may help or make things funnily worse, but never does the main action for a\n"
    "  whole page while the child watches."
)
V8E_SOLUTION_WORKS = (
    " It must really fix the actual\n  problem by the story's own rules: if the problem is that something is too big, too far,\n"
    "  stuck or lost, the act changes exactly that. A kind or brave gesture alone never fixes a physical problem."
)
V8E_BEATS = (" From the Page 2 beat on, the child does\n  something that matters in every beat; a sidekick never carries a beat alone.")
V8E_SELF_CHECK = (
    "1b. Would the decisive act really fix the actual problem, by the story's own rules? (A gesture alone fixes nothing physical.)\n"
    "1c. Does the child do something that matters in every beat from Page 2?\n"
)
V8E_ENDING = (
    "\n- The last page matches the story's own time and place: a sunny afternoon ends in sunshine, not among the stars."
)


# Kept for anything that reads the old names.
V8_BUILD = V8C_BUILD
RUBRIC_VERSION_V8 = V8C_RUBRIC


def v8_enabled() -> bool:
    """Always on (locked 24 Nov 2026). Only the offline tests can still switch it with BEDTIME_V8."""
    if Q.bedtime_locked():
        return True
    return os.getenv("BEDTIME_V8", "0").strip().lower() in {"1", "true", "yes", "on"} and Q.prompts_v5_enabled()


# 24 Nov 2026: Bedtime is locked to the signed-off version; the old settings can no longer switch it back.
print(f"[BUILD] {current_build()} {Q.BEDTIME_LOCK_BUILD} (Bedtime locked: old versions cannot be switched on) "
      f"draft_model={Q.role_model('draft')}", flush=True)
if os.getenv("BEDTIME_V8G") is not None and not v8g_enabled() and v8f_enabled():
    print("[BUILD] NOTE: BEDTIME_V8G is set to off: Bedtime runs the previous version (v8f), not the fun-first "
          "recipe (v8g). Delete the setting on Render to go back to v8g.", flush=True)
for _name in Q.ignored_bedtime_switches():
    print(f"[BUILD] NOTE: {_name} is set to off in this server's settings; it is IGNORED (Bedtime is locked to "
          f"{current_build()}). You can delete it from Render.", flush=True)


def band(age: Any) -> str:
    try:
        a = int(age or 0)
    except Exception:
        a = 0
    if a <= 4:
        return "young"
    if a <= 7:
        return "middle"
    return "older"


BAND_LABEL = {"young": "AGES 3-4", "middle": "AGES 5-7", "older": "AGES 8+"}


# ---------------------------------------------------------------------------
# Story design, peril and voice by age (one block each)
# ---------------------------------------------------------------------------

# v8c (13 Nov): owner found "too much going on" in all three v8 stories (Sky-Herder had xenon, telemetry, a
# gantry, a crane, a reflector dish, a satellite array and four failed tries). A budget of things per age, and
# new events made from those same things, not from new characters, places or gadgets.
_BUDGET = {
    "young": "one place (or a short trip with 2 stops), the child plus at most 2 others, ONE special object",
    "middle": "at most 2 places, the child plus at most 3 others, at most 2 special objects",
    "older": "at most 3 places, the child plus at most 4 others, at most 3 special objects",
}

_DESIGN = {
    "young": (
        "- One want, in one place or a short trip with at most 2 stops.\n"
        "- At most 2 other characters (a group, such as \"the ducks\", counts as one).\n"
        "- A pattern the child can join in: a refrain, a sound, or three tries that build.\n"
        "- Every set-up pays off; nothing is mentioned that does not matter later.\n"
        "- The answer is simple and clearly the child's own: they notice, try or use the thing seen earlier."
    ),
    "middle": (
        "- One want, at most one comic side character, and one real setback.\n"
        "- The answer is a small, clever idea of the child's that uses something seen earlier.\n"
        "- Every set-up pays off."
    ),
    "older": (
        "- One want and a small cast (at most 3 other named characters).\n"
        "- At most two tries fail before the answer; the child may have a small flaw that causes one of them.\n"
        "- A mystery is welcome, with its true explanation revealed on the page by Page 6.\n"
        "- The answer takes insight or courage: facing a fear, owning up to a mistake, or a clever risk.\n"
        "- Every set-up pays off."
    ),
}

_PERIL = {
    "young": "a little excitement: a chase, a wobble, a splash, a surprise or a funny near miss, and everyone is safe again within the page",
    "middle": "real adventure: a race against time, a near miss, a short scary moment that is quickly safe",
    "older": "real danger, chases, tension and near misses; nothing graphic, cruel or hopeless",
}

_RHYTHM = {
    "young": "Short, bouncy sentences (mostly 4-9 words) with sounds to say aloud; one longer sentence now and then.",
    "middle": "Mostly short, lively sentences (6-12 words); now and then a longer build-up before a very short punchline.",
    "older": "Clear sentences, mostly under 15 words, with variety; wit, inference and a real dilemma are welcome. Easy to read aloud; no adult literary or fantasy-novel prose.",
}

_HUMOUR = {
    "young": ("- Give the story a REFRAIN: one short line or sound that returns at least three times, changing a little each\n"
              "  time, so the child can join in. Funny means obvious silliness: wrong hats, funny sounds, animals acting oddly."),
    "middle": ("- A warm, playful narrator who may speak to the listener once or twice (\"Now, you might think that was the end\n"
               "  of it. It was not.\"). One side character has a comic trait or catchphrase that returns."),
    "older": ("- A witty narrator with dry humour; dialogue where characters tease, argue and joke, each sounding different;\n"
              "  one running gag that pays off at the end."),
}


_CHILD_LOGIC_BY_BAND = {
    "young": "sing the grumpy cloud a lullaby, tickle the stuck door, give the sad clock a hug",
    "middle": "make the shy volcano laugh so it stops rumbling, read the hatching books a bedtime story",
    "older": "obey the hat law by wearing a teapot, flatter the sulking map until it shows the way",
}

_CRAZY_BY_BAND = {
    "young": "silly-crazy: a cloud that is afraid of heights, a shoe that wants to be a boat, a moon with hiccups",
    "middle": "funny-crazy: a library where the books hatch, a dragon who collects lost socks, a rain that falls upwards on Tuesdays",
    "older": "clever-crazy: a law that only applies to people wearing hats, a map that sulks, a town where shadows go on strike",
}


_KID_HUMOUR_BY_BAND = {
    "young": "things done backwards or wrong (a sock worn as a hat, a cow that says quack), slapstick, funny sounds and made-up names",
    "middle": "slapstick, silly rules taken literally, upside-down situations, made-up names and sound words",
    "older": "wordplay, puns and double meanings, sayings taken literally (it really rains cats and dogs), absurd logic followed with a straight face",
}


def imagination_block(age: Any) -> str:
    """Owner, 12 Nov: 'add something a little crazy... think like a kid' (slides from the top of the palace to the
    garden, a magic carpet to travel faster, a train that serves only hot chocolate and cornflakes). Grounded in
    research: children's humour is incongruity (the world turned upside down; slapstick 2-7; puns from about 7, McGhee),
    young children think animistically and magically (Piaget), and children love wish fulfilment with children in
    charge (Dahl). One block, sent once to every writer and the planner."""
    b = band(age)
    return (
        "A LITTLE BIT CRAZY (this is what children remember and ask for again):\n"
        f"- Build the story on ONE wonderfully odd big idea and take it completely seriously ({_CRAZY_BY_BAND[b]}).\n"
        "- The big idea IS the fun: do not add other odd things beside it. Explore that one idea from new angles instead.\n"
        "- A world a child would design: ONE wish-come-true detail that belongs to the big idea and matters to the plot, like\n"
        "  slides instead of stairs from the top of the palace to the garden, a magic carpet for when you are late, or a train\n"
        "  that serves only hot chocolate and cornflakes. Invent a fresh one for this story; never copy these examples.\n"
        "- Think like a child, not an adult: objects, weather and animals have feelings and opinions; wishes and rules work\n"
        "  literally; small things matter hugely; nothing is simply black and white. The child is in charge of the adventure.\n"
        f"- Funny the way children of this age find funny: {_KID_HUMOUR_BY_BAND[b]}.\n"
        f"- The solution makes sense by child logic ({_CHILD_LOGIC_BY_BAND[b]}), not adult practicality,\n"
        "  and it uses the thing set up earlier, so it still feels fair.\n"
        "- Surprise the listener at least once with a turn no adult would predict, then make it make sense by the story's own rules.\n"
        "- Odd, not random: the world keeps its own silly rules, and every crazy detail connects to the want, the problem or the solution."
    )


def budget_block(age: Any) -> str:
    text = (
        "FEW THINGS, USED WELL (the most important rule; children lose the thread when too much is going on):\n"
        f"- The whole story uses at most {_BUDGET[band(age)]}. Count them; a busy story is a worse story.\n"
        "- After Page 2 add no new character, place or important object. Every new event comes from what is already\n"
        "  there doing something new: the same characters, the same object, the same big idea, taken further.\n"
        "- No gadgets, machines or technical words (no telemetry, xenon, gantries, sluices, calibration). Plain, concrete,\n"
        "  touchable things a child already knows: a spoon, a kite, a bucket, a ribbon.\n"
        "- One thing happens at a time: one action per sentence, one problem at a time, so the listener can picture it."
    )
    if v8d_enabled():
        # v8d: fix the doubled "at most at most", and leave "one thing at a time" to the read-aloud standard (said once).
        text = text.replace("uses at most at most", "uses at most").replace(
            "\n- One thing happens at a time: one action per sentence, one problem at a time, so the listener can picture it.", "")
    return text


# v8d (21 Nov 2026): owner found The Runaway Zebra Crossing (age 6) "hard to read for a 6 year old": 9-11 sentences a
# page, tangled action (a pelican's beak pouch stuck to a stripe's tail while holding hands), the same trip-and-shout on
# three pages, and a painted stripe that became paper. A professional read-aloud standard, by age.
READ_ALOUD = {
    #        sentences per page, most sentences up to N words, never more than M words
    "young": (7, 10, 14),
    "middle": (7, 12, 16),
    "older": (8, 15, 20),
}


def read_aloud_block(age: Any) -> str:
    sentences, usual, longest = READ_ALOUD[band(age)]
    return (
        "READ-ALOUD STANDARD (a parent reads this aloud at bedtime; write so it is a joy to read and easy to follow):\n"
        f"- At most {sentences} sentences a page. Most sentences {usual} words or fewer; never more than {longest}. One idea per sentence,\n"
        "  short enough to say in one breath. Put the important word at the end of the sentence.\n"
        "- ONE CLEAR PICTURE PER PAGE: every page is one scene a child could draw: who is there, where they are, and the one thing\n"
        "  that happens. Never chain more than two physical actions; never describe tangled movement (who is holding whom, what\n"
        "  is stuck to what). If something moves, say plainly where it goes.\n"
        "- REPETITION THAT BUILDS: a refrain or running joke may come back, but the event around it is new every time and a\n"
        "  little bigger than before. Never use the same action (the same fall, trip, chase or mistake) on two pages.\n"
        "- ONE CRAZY THING THAT STAYS THE SAME: on Page 1 decide exactly what the crazy thing is, what it is made of and how it\n"
        "  moves, and never change it (a painted stripe never becomes paper).\n"
        "- Every sentence makes plain sense the first time it is heard. Use simple speech tags (said, called, asked). When two\n"
        "  characters could be he or she, use the name. No tongue-twisters, no strings of names or adjectives.\n"
        "- End each page before the last with a small reason to turn the page: a surprise, a question, a funny problem."
    )


_JOIN_IN_V8F = [
    ("- A pattern the child can join in: a refrain, a sound, or three tries that build.",
     "- A pattern the child comes to expect and enjoys hearing again: a refrain or a sound that comes back."),
    ("time, so the child can join in.", "time, so the child recognises it and enjoys hearing it again."),
    ("the refrain or sound the child can join in", "the refrain or sound the child enjoys hearing come back"),
]
LISTEN_ONLY_V8F = "- The child listens: the story never asks the listener to say, do, guess or repeat anything."


def listen_only(text: str) -> str:
    """2 Dec 2026 (owner): children listen, they don't join in. Refrains stay; nothing invites participation."""
    if not v8f_enabled():
        return text
    for old, new in _JOIN_IN_V8F:
        text = text.replace(old, new)
    return text


def design_block(age: Any) -> str:
    if _G():
        return _G().recipe_block(age)
    b = band(age)
    return (
        f"STORY DESIGN FOR {BAND_LABEL[b]}:\n" + listen_only(_DESIGN[b]) + "\n"
        f"- Excitement level: {_PERIL[b]}.\n\n" + budget_block(age) + "\n\n" + imagination_block(age)
        + (("\n\n" + read_aloud_block(age)) if v8d_enabled() else "")
    )


# v8d page sizes: shorter, clearer pages for 5-8 (still growing with age). 3-4 and 9-12 unchanged.
V8D_PAGE_BUDGETS = {
    5: ((55, 70, 90), (65, 85, 110), (65, 85, 110)),      # about 560 words
    6: ((55, 70, 90), (65, 85, 110), (65, 85, 110)),
    7: ((65, 85, 110), (80, 100, 130), (80, 100, 130)),   # about 680 words
    8: ((75, 95, 125), (90, 115, 150), (90, 115, 150)),   # about 790 words
}


def page_budget_override(age: int):
    return V8D_PAGE_BUDGETS.get(age) if (v8_enabled() and v8d_enabled()) else None


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])[\"\u201d\u2019']?\s+(?=[\"\u201c\u2018']?[A-Z0-9])")


def sentences_of(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", str(text or "").replace("The End", "").strip())
    return [s for s in _SENTENCE_SPLIT.split(text) if s.strip()] if text else []


def read_aloud_issue(text: str, age: Any) -> Optional[str]:
    """A measured read-aloud check (no AI): too many sentences on a page, or a sentence too long to say in one breath."""
    max_sentences, usual, longest = READ_ALOUD[band(age)]
    parts = sentences_of(text)
    if not parts:
        return None
    lengths = [len(p.split()) for p in parts]
    problems = []
    # v8g (2 Dec 2026): the recipe asks for sound words ("Boing!", "Snuffle!", "Oh no!"), and counting each one as a
    # sentence sent fun pages back as "too long" (Night Vet's Tickle: Pages 3-7 held to 77 s). Sound words and short
    # exclamations of up to 3 words don't count towards the page's sentence limit; real sentences still do.
    counted = len(parts) - (sum(1 for n in lengths if n <= 3) if _G() else 0)
    # The writer is asked for the standard; the check allows a little over it (calibrated 21 Nov on the owner's
    # favourite, Jess and the Crown with Paws, which passes, and The Runaway Zebra Crossing, which does not).
    if counted > max_sentences + 2:
        problems.append(f"{counted} sentences (at most {max_sentences})")
    too_long = [n for n in lengths if n > longest + 2]
    if too_long:
        problems.append(f"{len(too_long)} sentence(s) over {longest} words (longest {max(too_long)})")
    if sum(1 for n in lengths if n > usual + 2) > max(2, len(lengths) // 2):
        problems.append(f"most sentences are longer than {usual} words")
    return "; ".join(problems) or None


def peril_block(age: Any) -> str:
    if _G():
        return ""  # v8g: safety and excitement are part of the recipe (ALWAYS)
    return (
        "ADVENTURE AND SAFETY:\n"
        "- Excitement and adventure are wanted: they are why children ask for PillowTales again. Use the excitement level\n"
        "  above; never graphic, cruel or hopeless, and nobody is left frightened at the end.\n"
        "- The child keeps a safe distance from dangerous wild animals (snarling, cornered or hurt ones): they help by\n"
        "  calling, luring, using a tool or fetching help, never by touching. Friendly, magical or tame creatures can be touched."
    )


def clean_vocabulary(text: str) -> str:
    """The age vocabulary standard without the parts v8 says elsewhere or that clash with v8:
    its own sentence-rhythm line (v8 has one rhythm line per age), the generic Oxford rule (said by the
    age block itself), and the storybook words that the voice rules ban (twinkle, sparkle, whisper)."""
    out, skip = [], False
    for line in str(text or "").splitlines():
        if line.strip().startswith("OXFORD-INSPIRED VOCABULARY RULE"):
            skip = True
            continue
        if skip:
            if line.strip().startswith("-"):
                continue
            skip = False
        if line.strip().startswith(("- Sentence rhythm:", "- Word budget:")):
            continue  # v8 has one rhythm line per age; a percentage quota of rich words made the AI force them in
        out.append(line)
    text = "\n".join(out).strip()
    text = re.sub(r"\b(?:twinkle|sparkle|whisper),\s*", "", text)
    # Word lists are a guide to the level, not words to use (they were being forced in: "remarkable", "contradiction").
    text = re.sub(r"^- Use ([^:\n]*vocabulary[^:\n]*): ", r"- Level guide (\1; words this age understands, never words to put in): ", text, flags=re.M)
    return text


MORAL_CLOSE_FORMS = {
    "bravery": ["brave", "bravely", "braver", "bravest"],
    "courage": ["courageous", "courageously"],
    "patience": ["patient", "patiently"],
    "honesty": ["honest", "honestly"],
    "sharing": ["share", "shared", "shares"],
    "gratitude": ["grateful", "gratefully"],
    "kindness": ["kindly"],
}


def moral_close_forms(moral: str) -> List[str]:
    return MORAL_CLOSE_FORMS.get(str(moral or "").strip().casefold(), []) if v8f_enabled() else []


_MORAL_WORDS_OFF_LISTS = [", brave", ", promise", ", patient", ", share"]


def language_block(age: Any, vocabulary_block: str = "") -> str:
    """Reading level for this age only: the vocabulary standard plus one rhythm line."""
    try:
        a = int(age or 0)
    except Exception:
        a = 0
    vocab = clean_vocabulary(vocabulary_block)
    if _G():
        for word in _MORAL_WORDS_OFF_LISTS:
            vocab = vocab.replace(word + ",", ",").replace(word + ".", ".")
        return _G().language_block(age, vocab)
    if v8f_enabled():
        # 2 Dec 2026 (c): "brave", "patient", "promise" and "share" are moral words; never recommend them.
        for word in _MORAL_WORDS_OFF_LISTS:
            vocab = vocab.replace(word + ",", ",").replace(word + ".", ".")
    return (
        f"LANGUAGE LEVEL (reading age {a}; never state the age in the story):\n"
        f"- {_RHYTHM[band(age)]}\n"
        "- Clear, vivid, everyday words beat impressive ones. Never add a word just to show vocabulary; a harder word is\n"
        "  welcome only when it is the most fun or exact word and the sentence makes its meaning clear.\n"
        + (vocab + "\n" if vocab else "")
    )


def voice_block(age: Any) -> str:
    if _G():
        return ""  # v8g: the voice is part of the recipe (FUN TO HEAR)
    return (
        "VOICE (how it sounds read aloud):\n" + listen_only(_HUMOUR[band(age)])
        + (("\n" + LISTEN_ONLY_V8F) if v8f_enabled() else "") + "\n"
        "- Write like an experienced children's author: specific, original, never generated-sounding, never imitating\n"
        "  a named author. One surprising, story-only detail beats three adjectives; at most two adjectives on a noun.\n"
        "- A real laugh from character on most pages: a habit, a misunderstanding, a comic contrast.\n"
        "- Dialogue sounds spoken, shows who someone is and changes something; never use it to explain the plot or the rules.\n"
        "- Show feelings through what characters do. No stock phrases (tummy flip-flops, sparkling or widened eyes, gasps,\n"
        "  sinking hearts, \"she realised that\", \"With a determined breath\").\n"
        "- Avoid overused words: shimmering, shimmer, glimmer, glowing, sparkling, sparkly, twinkling, whispering (as\n"
        "  description), iridescent, velvety, moonlit. Never describe the child as little, small, tiny or young.\n"
        "- Write for the ear: vary sentence length and shape, and silently read each page aloud before returning it."
    )


TROPE_BANS_V8 = """WORN-OUT TROPES (never use; they are in too many recent stories):
- Stakes shown as a light, glow or colour fading or dimming, or something going cold or grey. Use a fresher visible
  sign instead: a queue getting longer, the tide creeping up the steps, a clock about to strike, guests starting to leave.
- A creature that sneezes, hiccups or burps puffs, bubbles, sparks or steam as the running joke.
- A note, scroll, inscription or book page that tells the child the answer or the lesson.
- The child giving up or handing over a treasured, favourite or prized possession as the climax, for any moral.
  Find a cleverer act: an idea, a skill, a trick, teamwork, a turn, half of something ordinary.
- The usual shape: something fades, the first try fails, the child gives up a treasure, it glows again."""


def trope_bans() -> str:
    return _G().TROPES if _G() else TROPE_BANS_V8


def story_rules_block(request: Any, moral_requested: bool, moral: Any) -> str:
    theme = getattr(request, "customTheme", None) or getattr(request, "theme", "")
    moral_line = (
        f"- MORAL: {moral}. It is private. Never use the moral word or explain the lesson; show it only through one real\n"
        "  choice and its consequence by Page 6. With all commentary removed, the actions alone must make it clear."
        + ((" Also never use: " + ", ".join(moral_close_forms(moral)) + ".") if moral_close_forms(moral) else "")
        if moral_requested else
        "- No moral was requested: do not invent a lesson."
    )
    if _G():
        return _G().story_rules_block(theme, moral_line)
    return f"""STORY RULES (each stated once):
- THEME: "{theme}" is a real promise. Its central subject is literally in the story, affects the plot and meets the child early.
- THE CHILD SOLVES IT: the child's own idea or action causes the solution {"(it starts on Page 6 and works on Page 7)" if v8f_enabled() else "on Page 6"}. Helpers may help or get it funnily
  wrong; no adult, helper, magic, gift or luck solves it for the child.{V8E_CHILD_IN_CHARGE if v8e_enabled() else ""}
- PLANT AND PAY OFF: the thing the child uses to solve it is seen by Page 2. Nothing the child needs at the climax
  appears for the first time there. Every set-up that is made to look important pays off.
- MOMENTUM: every page has at least one NEW event (an action, discovery, surprise, choice or consequence), made from the
  characters and things already in the story, never by adding more. At most two
  sentences of pure scenery per page. Never restate what the listener already knows. The first sentence of each page
  already moves the story; Page 2 opens with something happening.
- NAMES: introduce the child by name, then use natural pronouns; bring the name back when it helps clarity. Nobody knows
  a new character's name until it is given on the page.
- FAMILY: only family the parent added may appear. Never invent the child's mum, dad, grandparents, brothers, sisters,
  aunts, uncles or cousins, and never say one is away, missing or has died. For warmth, use a story character, the
  child's own memory or habit, or a favourite toy.
{moral_line}
- Plain prose only: no Markdown, asterisks, headings or bullets in the story text."""


# ---------------------------------------------------------------------------
# Plot shapes and the page map
# ---------------------------------------------------------------------------

_YOUNG_SHAPES = ["escalating_tries", "cumulative_tale", "journey_home", "too_big_too_small"]
_YOUNG_SHAPE_TEXT = {
    "journey_home": "JOURNEY HOME: the child helps someone small get home through two different places, each with its own little problem.",
}


def shape_text(key: str, age: Any) -> str:
    if band(age) == "young" and key in _YOUNG_SHAPE_TEXT:
        return _YOUNG_SHAPE_TEXT[key]
    return Q._PLOT_SHAPE_TEXT.get(key, "")


def choose_shapes(age: Any, recent: Iterable[str] = (), count: int = 3) -> List[str]:
    """Shapes for this age the child has not heard recently. Ages 3-4 get only patterned shapes."""
    if _G():
        return []  # v8g: one shape for every story, the page map
    shapes = Q.choose_plot_shapes(int(age or 0), recent, count=12)
    if band(age) == "young":
        shapes = [s for s in shapes if s in _YOUNG_SHAPES]
    out = shapes[:count]
    while out and len(out) < count:
        out.append(out[len(out) % len(shapes)])
    return out


def shape_line(key: str, age: Any) -> str:
    if _G():
        return ""
    return f"PLOT SHAPE FOR THIS STORY: {key} - {shape_text(key, age)}"


DEFAULT_PAGE_MAP = {
    2: "Something happens straight away that starts the adventure.",
    3: "The first try, which goes wrong in a new or funny way.",
    4: "A new event: a bigger try, a surprise or a new problem.",
    5: "The big moment: the most exciting page, where it comes closest to going wrong.",
    6: "The child solves it with their own idea, using what was seen earlier; every question is answered on this page.",
    7: "The happy result of what the child did, a callback, and a satisfying final moment.",
}
# 2 Dec 2026 (b): the middle repeated itself in about half the stories ("Thirsty Comets": pull, POP-FIZZ, still stuck,
# three pages running; "Garden Compass": clue, then another clue). Pages 3-5 now each have a different job.
V8F_PAGE_MAP = {
    3: "A first try that goes wrong in a funny way and shows something new about the problem.",
    4: "A surprise that changes the problem: it grows, moves, or turns out to be different from what everyone thought.",
    5: "The big moment: the most exciting page, where it comes closest to going wrong.",
    6: "The child's own idea, using what was seen earlier: the child puts it into action; every other question is answered. "
       "The page ends just before it works.",
    7: "It works: the big moment. The Page 1 want comes true with the child at the centre, then one last delight.",
}


def _page_map_text(p: int) -> str:
    return V8F_PAGE_MAP[p] if (p in V8F_PAGE_MAP and v8f_enabled()) else DEFAULT_PAGE_MAP[p]


def page_map_block(plot_shape: Optional[str], age: Any, pages: Iterable[int]) -> str:
    if _G():
        return _G().page_map_block(pages)
    pages = [p for p in pages if 2 <= p <= 7]
    if not pages:
        return ""
    desc = shape_text(plot_shape or "", age)
    lines = ["PAGE MAP:"]
    if desc:
        lines.append(f"- The plot shape sets Pages 2-5: {desc}")
        if v8f_enabled():
            lines.append("  Use it to colour Pages 2-5, but Pages 3, 4 and 5 are three different kinds of event (below): never the same\n"
                         "  action again with more effort, more helpers or one more clue.")
        else:
            lines.append("  Spread it across Pages 2-5 so each page is a new step, with the big moment (the most exciting point) on Page 4 or 5.")
        for p in pages:
            if p in ((3, 4, 5, 6, 7) if v8f_enabled() else (6, 7)):
                lines.append(f"- Page {p}: {_page_map_text(p)}")
    else:
        for p in pages:
            lines.append(f"- Page {p}: {_page_map_text(p)}")
    return "\n".join(lines)


_OLD_FINAL_PAGE = """- Page {final}: the happy result of what the child did, a callback to something from earlier, and a satisfying final
  moment: a last laugh, a warm image, or the refrain one last time. It happens at the story's own time of day; it does
  not need to be bedtime or sleepy.
"""


def ending_block(final_page: int = 7) -> str:
    if _G():
        return _G().ending_block(final_page)
    prev_line = (f"- Page {final_page - 1}: the child's own idea goes into action, using something seen earlier, and every other question\n"
                 f"  is answered on the page, including any hidden explanation. The page ends just before it works.\n"
                 if v8f_enabled() else
                 f"- Page {final_page - 1}: the child's own act solves it, and every question raised is answered on the page, including any\n"
                 f"  hidden explanation.\n")
    return f"""ENDING:
{prev_line}{V8F_FINAL_PAGE.format(final=final_page, prev=final_page - 1) + chr(10) if v8f_enabled() else _OLD_FINAL_PAGE.format(final=final_page)}- Page {final_page} adds nothing new: no new character, task, place, clue or problem, and no explanation that belongs on Page {final_page - 1}.
- The story is complete: no cliffhanger and no "another adventure was waiting". It should be an ending a child loves
  enough to ask for PillowTales again tomorrow.
- Never end on a summary of feelings ("felt very proud", "was ready for anything") and never explain the lesson.
- The final sentence is a concrete image, action, sound or line of dialogue from this story. Then write exactly: The End.{V8E_ENDING if v8e_enabled() else ""}"""


NOT_FINAL_BLOCK = """NOT THE ENDING YET:
- Do not resolve the whole story on these pages.
- End each page with a reason to keep listening: a surprise, a choice, a funny complication or a clear next step."""


# ---------------------------------------------------------------------------
# Page 1 (with outline) and the judge
# ---------------------------------------------------------------------------

OUTLINE_SCHEMA = {
    "type": "object",
    "properties": {
        "big_idea": {"type": "string"},
        "want": {"type": "string"},
        "solution_object": {"type": "string"},
        "solution_seen_on_page": {"type": "integer"},
        "big_moment": {"type": "string"},
        "ending": {"type": "string"},
        "time_of_day": {"type": "string"},
        "plot_shape": {"type": "string"},
    },
    "required": ["big_idea", "want", "solution_object", "solution_seen_on_page", "big_moment", "ending", "time_of_day", "plot_shape"],
}


def page1_schema(base_schema: dict) -> dict:
    schema = {**base_schema, "properties": {**base_schema.get("properties", {}), "outline": OUTLINE_SCHEMA}}
    schema["required"] = [*base_schema.get("required", []), "outline"]
    return schema


def clean_outline(outline: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(outline, dict):
        return None
    out = {k: re.sub(r"\s+", " ", str(outline.get(k) or "")).strip()[:300]
           for k in ("big_idea", "want", "solution_object", "big_moment", "ending", "time_of_day", "plot_shape")}
    try:
        seen = int(outline.get("solution_seen_on_page") or 0)
    except Exception:
        seen = 0
    out["solution_seen_on_page"] = seen if seen in (1, 2) else 2
    if not (out["want"] and out["solution_object"] and out["ending"]):
        return None
    return out


OUTLINE_INSTRUCTIONS = """OUTLINE (private; return it with Page 1 so the whole story is designed before it is written):
- big_idea: the one wonderfully odd idea at the heart of the story, the thing a child would tell a friend about,
  in one sentence. It must already show on Page 1.
- want: what the child wants or must do, in one sentence.
- solution_object: the one object, habit, skill or clue the child will use to solve it. It is seen on Page 1, or
  arrives on Page 2; set solution_seen_on_page to 1 or 2. If it is 1, show it naturally on Page 1 without pointing at it.
- big_moment: the most exciting moment of the story, where it comes closest to going wrong.
- ending: how the child solves it and the happy result, in one sentence. It must fit the plot shape and the age design.
- time_of_day: when the story happens (morning, after school, a stormy afternoon, night...). The ending happens then too.
- plot_shape: the key of the plot shape given above."""


def outline_instructions() -> str:
    return _G().OUTLINE_INSTRUCTIONS if _G() else OUTLINE_INSTRUCTIONS


def hook_block(hook: str) -> str:
    if _G():
        return _G().hook_block(Q.HOOK_TYPES.get(hook, hook))
    return (
        "HOOK FOR THIS STORY (use this kind of hook, made specific to this child, theme and world):\n"
        f"- {Q.HOOK_TYPES.get(hook, hook)}.\n"
        "- It gives the child something to WANT or DO, so that later the child, not a helper, can solve it.\n"
    )


def inject_hook(prompt: str, hook: str) -> str:
    marker = "PAGE 1 JOB:"
    block = hook_block(hook)
    return prompt.replace(marker, block + marker, 1) if marker in prompt else prompt + "\n" + block


V8D_BEATS = (" Each beat is one clear picture,\n  and no two beats use the same action (the same fall, trip, chase or mistake).")
# 2 Dec 2026 (c): live stories solved things with rules invented at the climax ("a reverse sneeze shrinks him"), let a
# crowd of neighbours do the work, announced the moral ("he decided to share it"), had a title the story ignored ("The
# Garden Compass" with no compass) and wrecked a clinic at bedtime.
V8F_PLAN_RULES = """
- A FAIR ANSWER: why the child's idea works is shown or hinted on Page 1 or 2, so a listener could say "of course!"
  afterwards. Never a rule, power or fact invented at the climax. Say it in childs_decisive_act in one plain sentence.
- THE CHILD DOES IT: no crowd, adult or group of helpers does the work at the climax; they may cheer or help a little.
- THE MORAL IS SHOWN: the moral lives in what the child chooses and does; no character says it, decides it out loud or
  names it, and the story never uses the moral word or its close forms.
- BEDTIME-SIZED TROUBLE: trouble is funny and fixable; nothing is smashed, wrecked or lost for ever, and no one is hurt.
- NOTHING TO COPY THAT COULD HURT: the child never does something a listener could copy and get hurt doing: no
  climbing on roofs, ledges or stacked furniture, no hot water, stoves, fire, sharp tools or medicines, no going off
  alone at night. Magic and story creatures may do impossible things; the child stays safe in ways a parent would."""

V8F_BEATS = (" The Page 3, 4 and 5 beats are three different kinds of event: a try\n  that goes wrong, a surprise that changes the problem, the big near-miss; never the same action again with more\n  effort, more helpers or one more clue.")
V8D_JUDGE = ("- Easy to picture and read aloud: prefer the candidate a parent could read aloud smoothly and a child could see in their\n"
             "  head, page by page.\n")


def build_page1_judge_prompt(request: Any, candidates: List[Dict[str, Any]], age: int, age_standard: str = "") -> str:
    theme = getattr(request, "customTheme", None) or getattr(request, "theme", "")

    def _outline(c: Dict[str, Any]) -> str:
        o = c.get("_outline") or {}
        if not o:
            return "Outline: (none given)"
        return ("Outline: big idea: " + (o.get("big_idea") or "(none)") + " | wants " + o.get("want", "") + " | solves it with " + o.get("solution_object", "")
                + f" (seen on Page {o.get('solution_seen_on_page')})" + (" | near miss: " if _G() else " | big moment: ") + o.get("big_moment", "")
                + " | ending: " + o.get("ending", "") + " | time: " + o.get("time_of_day", "")
                + ("" if _G() else " | shape: " + str(c.get("_shape") or o.get("plot_shape") or "")))

    listing = "\n\n".join(
        f"CANDIDATE {i + 1}\nTitle: {c.get('title')}"
        + (f"  (TITLE PROBLEM: {'; '.join(c.get('_title_flags') or [])})" if c.get("_title_flags") else "")
        + f"\nPage 1: {(c.get('pages') or [''])[0]}\n" + _outline(c)
        for i, c in enumerate(candidates)
    )
    return f"""You are choosing the opening page for a seven-page PillowTales story (listener age {age}, theme "{theme}").
Each candidate is a whole story: a Page 1 and an outline of the rest. Pick the one a child is most likely to love and
ask for again tomorrow night. Return only JSON matching the schema:
- best: the winning candidate number; reason: why, in one sentence.
- story_promise: what the winning Page 1 promises the listener, in one sentence.
- childs_want: what the child wants or must do, in one sentence.
- stakes_seed: what could go wrong if the child fails, in one sentence.
- spare_ideas: 1-3 short, specific ideas from the OTHER candidates worth reusing (a funny detail, image or habit), compatible with the winner.
- fresh_title: ONLY if the winner's title has a TITLE PROBLEM, a new title for it (up to 7 words, includes the child's name,
  specific to this story, none of the overused words, not the moral). Otherwise "".

JUDGE THE WHOLE STORY:
- The big idea (most important): one wonderfully odd idea a child would tell a friend about, working by child logic,
  in a world a child would design (wish-come-true details such as slides instead of stairs).
  Prefer a little bit crazy over sensible; mark down ordinary set-ups (a runaway pet, a contest, a lost item, a rule
  that needs explaining).
{V8D_JUDGE if v8d_enabled() else ""}- Few things, used well: prefer the candidate whose outline needs the fewest characters, places and objects. A busy
  outline (many gadgets, helpers or places) loses to a simpler one, however clever.
- Fun and excitement: a hook a child wants to follow, a big moment with real adventure for this age, real laughs.
- The child has something to want or do and solves it with their own idea, using a thing seen on Page 1 or 2.
- It hangs together: the ending fits Page 1{" and its time of day" if _G() else ", its time of day and its plot shape"}; every set-up pays off.
- Fresh: an original premise, not a generic "found something, return it" set-up; the theme is literally present.
- It fits the age: {design_block(age).splitlines()[0].replace('STORY DESIGN FOR ', '').rstrip(':').lower()} design and language.
- Avoid candidates with overused names (Barnaby, Pip, Sparkle...) or overused title words (Whispering, Secret, Lost...).
{("AGE STANDARD:" + chr(10) + age_standard.strip()) if age_standard else ""}

{listing}
"""


def opening_notes_block(notes: Optional[Dict[str, Any]]) -> str:
    """Judge notes for the planner (v8 leaves out the old hook climax shapes, which asked for a sacrifice)."""
    if not notes:
        return ""
    lines = ["OPENING NOTES FROM THE EDITOR (use them):"]
    for key, label in (("story_promise", "What this opening promises"), ("childs_want", "What the child wants"),
                       ("stakes_seed", "What could go wrong")):
        value = str((notes or {}).get(key) or "").strip()
        if value:
            lines.append(f"- {label}: {value}")
    spare = [str(i).strip() for i in ((notes or {}).get("spare_ideas") or []) if str(i).strip()][:3]
    if spare:
        lines.append("- Strong ideas from the openings not chosen; use one or two only where they genuinely fit (never contradict Page 1): " + "; ".join(spare))
    return "\n".join(lines) + "\n" if len(lines) > 1 else ""


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

_ACT_BY_BAND = {
    "young": "Keep it simple and clearly the child's own.",
    "middle": "It is a small, clever idea of the child's.",
    "older": "It takes insight or courage (facing a fear, owning up to a mistake, a clever risk), never giving up a treasured thing.",
}
_DELIGHT_BY_BAND = {
    "young": "the refrain or sound the child can join in",
    "middle": "a comic trait or catchphrase",
    "older": "a running gag",
}


def outline_block(outline: Optional[Dict[str, Any]], age: Any) -> str:
    if not outline:
        return ""
    shape = outline.get("plot_shape") or ""
    return (
        "OUTLINE CHOSEN WITH PAGE 1 (expand it; change it only to fix a clear clash with Page 1):\n"
        + (f"- The big idea (keep it at the centre of every page): {outline.get('big_idea')}\n" if outline.get("big_idea") else "")
        + f"- The child wants: {outline.get('want')}\n"
        f"- Solved with: {outline.get('solution_object')} (seen on Page {outline.get('solution_seen_on_page')})\n"
        + (f"- Near miss (Page 5): {outline.get('big_moment')}\n" if _G() else f"- Big moment: {outline.get('big_moment')}\n")
        + f"- Ending: {outline.get('ending')}\n"
        f"- Time of day: {outline.get('time_of_day')}\n"
        + (f"- Plot shape: {shape} - {shape_text(shape, age)}\n" if shape_text(shape, age) and not _G() else "")
    )


def build_plan_prompt(request: Any, title: str, page_one: str, moral_requested: bool, avoid_block: str, age: int) -> str:
    theme = getattr(request, "customTheme", None) or getattr(request, "theme", "")
    moral = getattr(request, "moral", "")
    state = Q.get_state(request)
    outline = state.get("v8_outline")
    b = band(age)
    options = state.get("plot_shape_options") or []
    if outline and outline.get("plot_shape") in Q._PLOT_SHAPE_TEXT:
        shape_part = f"- plot_shape: \"{outline['plot_shape']}\" (from the outline).\n"
    elif options:
        shape_part = ("- plot_shape: choose ONE of these that fits Page 1 best and build the beats on it:\n"
                      + "\n".join(f"  - {k}: {shape_text(k, age)}" for k in options) + "\n")
    else:
        shape_part = ""
    moral_line = (
        f"- Private moral: {moral}. The child's decisive act shows it through action and consequence; nobody names or explains it."
        + ((" The story never uses these words: " + ", ".join([str(moral)] + moral_close_forms(moral)) + ".") if moral_close_forms(moral) else "")
        if moral_requested else "- No moral was requested."
    )
    none_ok = ("hidden_explanation, child_flaw, comic_trait and signature_delight may be \"none\"; leave them out "
               "rather than add things to fill them, and never add a character, place or object just for a field")
    text = f"""You are the story editor for a seven-page PillowTales story. Page 1 is written and fixed. Plan Pages 2-7 so the
finished story is one a child will ask for again tomorrow. Return only JSON matching the schema, written in English.

STORY FACTS:
- Title: {title}
- Child (protagonist): {getattr(request, 'childName', '')}
- Theme: {theme}
- Reading age: {age}
{moral_line}

PAGE 1 (FIXED):
{page_one}

{outline_block(outline, age)}
{design_block(age)}

{peril_block(age)}

PLAN FIELDS (each idea once; {none_ok}):
- opening_question: the want, question or problem Page 1 raises, in one sentence.
- answer_to_opening_question: how it is answered. {"It is answered on Page 7, when the child's idea works." if v8f_enabled() else "It is answered on Page 6."}
- hidden_explanation: the truth behind any mystery, revealed aloud in a Page 2-6 beat.
- stakes: what goes wrong if the child fails. stake_for_child: who the child would let down or what they would miss,
  in words a child feels (a friend left waiting, {"a pet that can't get home" if v8f_enabled() else "a promise broken"}, a party that will not happen). stake_sign: a visible
  sign that the loss is coming closer, seen by Page 3 (not fading, dimming or going cold).
- beats: exactly six strings, for Pages 2-7, 1-2 sentences each. Each beat starts with a NEW event that changes the
  situation, made from the characters and things already in the story; no beat only describes, gets ready or repeats
  the problem, and no beat after Page 2 adds a new character, place or important object.{V8D_BEATS if v8d_enabled() else ""}{V8E_BEATS if v8e_enabled() else ""}{V8F_BEATS if v8f_enabled() else ""} Follow the page map below.
- setback: the big moment, where it comes closest to going wrong.
- solution_key: the one object, habit, skill or clue the child uses on Page 6 (the outline's solution);
  solution_planted_page: 1 or 2, where the listener first sees it.
- childs_decisive_act: what the child does {"with the solution_key: it starts on Page 6 and works on Page 7" if v8f_enabled() else "on Page 6 with the solution_key"}; the child's own idea. {_ACT_BY_BAND[b]}{V8E_SOLUTION_WORKS if v8e_enabled() else ""}
- callback_detail: a Page 1 detail that returns on Page 7.
{V8F_PLAN_FINAL if v8f_enabled() else "- final_image: the last image: happy and satisfying, at the story's own time of day."}
- threads_to_close: every open question; each is answered in a specific Page 2-6 beat.
- signature_delight: {listen_only(_DELIGHT_BY_BAND[b])}, which returns on Page 7.
- child_flaw: a small, funny, believable flaw that makes the first try fail.
- comic_trait: one side character's strong comic trait.
{shape_part}
{page_map_block((outline or {}).get("plot_shape") if outline else None, age, range(2, 8))}

PLAN RULES:
- Keep Page 1 facts exactly. No new important character after Page 4; keep within the cast in the design above.
- THEME: "{theme}" is literally present and matters (a princess theme needs a real princess; dragons need a real dragon).
- TITLE: honour every word of the title (if it says "grumpy", someone is truly grumpy and we learn why).
- Everything the child uses on Page 6 is already seen in Page 1 or an earlier beat.{V8F_PLAN_RULES if v8f_enabled() else ""}
- NAMES: no new character may use a name from the avoid list below; a plan that uses one is rejected.
- FAMILY: only family the parent added; never invent the child's mum, dad, grandparents, siblings, aunts, uncles or
  cousins, in any field. Use a story character, the child's own memory or habit, or a favourite toy instead.

{trope_bans()}

{Q.pronoun_block(request)}{(Q.comfort_theme_block(request) + chr(10) + chr(10)) if Q.comfort_theme_block(request) else ""}SELF-CHECK BEFORE ANSWERING (fix the plan if any answer is "no"):
1. {"Does the child's own idea, started on Page 6, make it work on Page 7?" if v8f_enabled() else "Does the child's own act on Page 6 solve it?"}
{V8E_SELF_CHECK if v8e_enabled() else ""}2. Is the solution_key seen on Page 1 or in the Page 2 beat?
2b. Does the story stay within the FEW THINGS budget, with nothing new added after Page 2?
3. Is every question answered in a Page 2-6 beat?
4. Is everything consistent with Page 1?
5. {"Does the big moment (it works, the want comes true) happen on Page 7, with the child at the centre and nothing new added?" if v8f_enabled() else "Is Page 7 only the happy result, with nothing new?"}{(chr(10) + "6. Does the decisive act show the moral without anyone stating it?") if moral_requested else ""}
{avoid_block}
"""
    return _v8g_plan_text(text) if _G() else text


# v8g: one meaning per word (Page 5 is the near miss), questions answered by Page 5, and the safety rules said once
# (they are in the recipe's ALWAYS list).
V8G_PLAN_EDITS = [
    ("revealed aloud in a Page 2-6 beat", "revealed aloud in a Page 2-5 beat"),
    ("- setback: the big moment, where it comes closest to going wrong.", "- setback: the near miss on Page 5, where it nearly goes wrong."),
    ("each is answered in a specific Page 2-6 beat", "each is answered in a specific Page 2-5 beat"),
    ("3. Is every question answered in a Page 2-6 beat?", "3. Is every question answered in a Page 2-5 beat?"),
    ("the big near-miss", "the near miss"),
    ("\n- BEDTIME-SIZED TROUBLE: trouble is funny and fixable; nothing is smashed, wrecked or lost for ever, and no one is hurt.", ""),
    ("\n- NOTHING TO COPY THAT COULD HURT: the child never does something a listener could copy and get hurt doing: no\n"
     "  climbing on roofs, ledges or stacked furniture, no hot water, stoves, fire, sharp tools or medicines, no going off\n"
     "  alone at night. Magic and story creatures may do impossible things; the child stays safe in ways a parent would.", ""),
]
V8G_SPINE_EDITS = [
    ("(reveal it on the page by Page 6)", "(reveal it on the page by Page 5)"),
    ("\n- Big moment: ", "\n- Near miss (Page 5): "),
    ("- Questions to answer by Page 6, in words", "- Questions to answer by Page 5, in words"),
]


def _apply_edits(text: str, edits: List[tuple]) -> str:
    for old, new in edits:
        text = text.replace(old, new)
    return text


def _v8g_plan_text(text: str) -> str:
    return _apply_edits(text, V8G_PLAN_EDITS)


def _real(value: Any) -> bool:
    text = str(value or "").strip().lower().strip(".")
    return bool(text) and text not in {"none", "n/a", "na", "no", "nothing", "-", "not needed"}


def plan_spine_block(plan: Optional[dict]) -> str:
    if not Q.plan_is_valid(plan):
        return ""
    beats = "\n".join(f"  - Page {i + 2}: {str(beat).strip()}" for i, beat in enumerate(plan["beats"][:6]))
    threads = "; ".join(str(t).strip() for t in (plan.get("threads_to_close") or []) if _real(t)) or "none listed"
    lines = [
        "LOCKED STORY PLAN (private notes; follow them and never quote them):",
        f"- The want: {plan.get('opening_question')}",
        f"- Answered on Page {7 if v8f_enabled() else 6}: {plan.get('answer_to_opening_question')}",
    ]
    if _real(plan.get("hidden_explanation")):
        lines.append(f"- Hidden explanation (reveal it on the page by Page 6): {plan.get('hidden_explanation')}")
    stake = str(plan.get("stakes") or "").strip()
    if _real(plan.get("stake_sign")):
        stake += f" Visible sign, seen by Page 3: {plan.get('stake_sign')}"
    lines.append(f"- At stake: {stake}")
    lines.append(f"- Big moment: {plan.get('setback')}")
    if _real(plan.get("solution_key")):
        lines.append(f"- The solution: {plan.get('solution_key')} (first seen on Page {plan.get('solution_planted_page') or 2})")
    lines.append(("- The child's own idea (put into action on Page 6, works on Page 7): " if v8f_enabled() else "- The child's own act on Page 6: ")
                 + f"{plan.get('childs_decisive_act')}")
    for key, label in (("signature_delight", "Funny thing that returns"), ("comic_trait", "Comic trait"),
                       ("child_flaw", "The child's flaw")):
        if _real(plan.get(key)):
            lines.append(f"- {label}: {plan.get(key)}")
    lines.append(f"- Callback on Page 7: {plan.get('callback_detail')}; "
                 + ("the payoff and last delight: " if v8f_enabled() else "final image: ") + f"{plan.get('final_image')}")
    lines.append(f"- Questions to answer by Page 6, in words the listener hears: {threads}")
    lines.append("- Page beats:")
    text = "\n" + "\n".join(lines) + "\n" + beats + "\n"
    return _apply_edits(text, V8G_SPINE_EDITS) if _G() else text


PLAN_PRECEDENCE_V8_OLD = (
    "- If a beat clashes with the story rules (Page 6: the child's own act solves it and every question is answered; "
    "Page 7: only the happy result), follow the rules and adjust the beat."
)
PLAN_PRECEDENCE_V8F = (
    "- If a beat clashes with the story rules (Page 6: the child's idea goes into action and every other question is "
    "answered; Page 7: it works, the want comes true with the child at the centre, then one last delight), follow the "
    "rules and adjust the beat."
)


def plan_precedence() -> str:
    if _G():
        return _G().PLAN_PRECEDENCE
    return PLAN_PRECEDENCE_V8F if v8f_enabled() else PLAN_PRECEDENCE_V8_OLD


PLAN_PRECEDENCE_V8 = PLAN_PRECEDENCE_V8_OLD  # kept for imports; use plan_precedence()


def structural_plan_issues(plan: Any, request_for_family: Any = None, page_one: str = "") -> List[tuple]:
    """v8 deterministic checks: the solution is seen on Page 1 or in the Page 2-3 beat and used on Page 6; a stake
    sign is seen by Page 3; no invented family; no worn-out tropes; the plot shape is one that was offered."""
    if not isinstance(plan, dict):
        return []
    beats = list(plan.get("beats") or [])
    if len(beats) < 6:
        return []
    issues: List[tuple] = []
    key = Q._key_words(plan.get("solution_key"))
    if not key:
        issues.append(("solution_planted", "solution_key is missing: name the exact object, habit, clue or skill the child uses on Page 6."))
    else:
        if not (Q._mentions(page_one, key) or Q._mentions(beats[0], key) or Q._mentions(beats[1], key)):
            issues.append(("solution_planted", f"The solution ({plan.get('solution_key')}) is not seen on Page 1 or in the Page 2 or 3 beat. "
                                               "Put it into the Page 2 beat in a natural, memorable way."))
        if not Q._mentions(beats[4], key):
            issues.append(("solution_planted", f"The Page 6 beat does not use the solution ({plan.get('solution_key')})."))
    sign = Q._key_words(plan.get("stake_sign"))
    if sign and not (Q._mentions(page_one, sign) or Q._mentions(beats[0], sign) or Q._mentions(beats[1], sign)):
        issues.append(("stake_felt", f"The visible stake sign ({plan.get('stake_sign')}) is not seen by Page 3; put it in the Page 2 or 3 beat."))
    if request_for_family is not None:
        fam = Q.invented_family_mentions(Q.plan_text(plan), request_for_family, already_told=page_one)
        if fam:
            issues.append(("invented_family", "The plan gives the child family the parent did not add (" + ", ".join(fam[:4])
                           + "). Replace them with a story character (a kindly keeper, a neighbour, a creature friend) or the child's own memory."))
    issues.extend(Q.trope_issues(plan))
    offered = (Q.get_state(request_for_family).get("plot_shape_options") or []) if request_for_family is not None else []
    if offered and str(plan.get("plot_shape") or "").strip() not in offered:
        issues.append(("plot_shape", f"plot_shape must be one of {', '.join(offered)}, and the beats must follow that shape."))
    return issues


# ---------------------------------------------------------------------------
# Plan check: 5 real failures only
# ---------------------------------------------------------------------------

PLAN_CHECK_KEYS_V8 = [
    ("child_causes_solution", True, "The Page 6 beat shows the child's own act causing the outcome; no adult, helper, creature, magic, luck or coincidence fixes, rescues or finishes it."),
    ("solution_planted_early", True, "The solution_key is seen on Page 1 or in the Page 2 (at the latest Page 3) beat, and the Page 6 beat uses it."),
    ("answered_by_page6", True, "The hidden explanation (if any) and every item in threads_to_close is answered inside a specific Page 2-6 beat (check the beat text itself)."),
    ("no_contradictions", True, "Nothing contradicts Page 1 or another part of the plan, and no name or fact is known before it is learned."),
    ("few_things", True, "The plan stays within the FEW THINGS budget for this age (count characters, places and important objects across Page 1 and all beats) and adds no new character, place or important object after the Page 2 beat."),
    ("page7_result_only", True, "The Page 7 beat shows only the happy result, the callback and the final moment: nothing new arrives, is rescued, revealed, explained or decided."),
]

PLAN_CHECK_KEYS_V8E_EXTRA = [
    ("solution_really_works", True, "The childs_decisive_act would really fix the actual problem by the story's own rules (if the problem is that something is too big, too far, stuck or lost, the act changes exactly that). A kind or brave gesture alone does not fix a physical problem."),
    ("child_in_charge", True, "From the Page 2 beat on, the child does something that matters in every beat (tries, chooses, notices, makes); no beat is carried by a sidekick while the child only watches."),
]


PLAN_CHECK_KEYS_V8F_EXTRA = [
    ("fair_answer", True, "Why the child's idea works is shown or hinted on Page 1 or 2 (a listener could say 'of course!'); it does not depend on a rule, power or fact first mentioned at the climax, and no crowd or group of helpers does the work."),
    ("title_honoured", True, "Every important word of the title is in the story and matters (a 'compass' title needs a real compass that matters)."),
    ("middle_varied", True, "The Page 3, 4 and 5 beats are three different kinds of event (a try that goes wrong, a surprise that changes the problem, the big near-miss); none repeats the action of the beat before with more effort, more helpers or one more clue."),
]

PLAN_CHECK_V8F_REPLACE = {
    "child_causes_solution": "The Page 6 and Page 7 beats show the child's own idea causing the outcome; no adult, helper, creature, magic, luck or coincidence fixes, rescues or finishes it.",
    "page7_result_only": "The Page 7 beat is the big moment: the child's idea works there and the Page 1 want comes true with the child at the centre (not already finished on Page 6), then one last delight; nothing new (character, place, task or clue) arrives.",
}


def plan_check_keys() -> list:
    keys = PLAN_CHECK_KEYS_V8 + (PLAN_CHECK_KEYS_V8E_EXTRA if v8e_enabled() else [])
    if v8f_enabled():
        keys = [(k, req, PLAN_CHECK_V8F_REPLACE.get(k, d)) for k, req, d in keys] + PLAN_CHECK_KEYS_V8F_EXTRA
    if _G():
        keys = [(k, req, _G().MIDDLE_VARIED if k == "middle_varied"
                 else d.replace("Page 2-6 beat", "Page 2-5 beat").replace("the big near-miss", "the near miss"))
                for k, req, d in keys] + list(_G().PLAN_CHECK_EXTRA)
    return keys


def plan_check_schema() -> dict:
    keys = plan_check_keys()
    return {
        "type": "object",
        "properties": {**{key: {"type": "boolean"} for key, _, _ in keys}, "issues": {"type": "array", "items": {"type": "string"}}},
        "required": [*[key for key, _, _ in keys], "issues"],
    }


PLAN_CHECK_SCHEMA_V8 = {
    "type": "object",
    "properties": {
        **{key: {"type": "boolean"} for key, _, _ in PLAN_CHECK_KEYS_V8},
        "issues": {"type": "array", "items": {"type": "string"}},
    },
    "required": [*[key for key, _, _ in PLAN_CHECK_KEYS_V8], "issues"],
}


def build_plan_check_prompt(request: Any, page_one: str, plan: dict, age: int) -> str:
    theme = getattr(request, "customTheme", None) or getattr(request, "theme", "")
    checks = "\n".join(f"- {key}: {desc}" for key, _, desc in plan_check_keys())
    return f"""You are a strict children's book editor checking a story plan before any page is written.
Return only JSON matching the schema. Answer false only when the plan clearly breaks a check; do not fail a plan for
taste or style. For every false answer, add one short, specific issue that says exactly what to change.

STORY FACTS: theme "{theme}"; listener age {age}.
FEW THINGS BUDGET FOR THIS AGE: at most {_BUDGET[band(age)]}.

PAGE 1 (FIXED):
{page_one}

PLAN:
{Q.plan_text(plan)}

CHECKS:
{checks}
"""


# ---------------------------------------------------------------------------
# Editor and scorer: check what the writer was told
# ---------------------------------------------------------------------------

EDITOR_READ_ALOUD_V8D = """- Read every page aloud as a parent would, at bedtime (check this first): flag any sentence you stumble on or must
  read twice, a page a child could not picture, tangled action (who is holding whom, what is stuck to what), too many
  sentences, the same action repeated on two pages, or the crazy thing changing what it is. The fix shortens, splits and
  simplifies: one clear picture, short sentences, nothing new added.
"""

EDITOR_CHECKLIST_V8 = """- Momentum (most important): flag ANY page where nothing new happens, that mostly describes scenery or getting ready,
  or that repeats the previous page in new words. Its fix must name the new event that should happen there.
- The child's own idea or action solves it {CLIMAX_PAGES}, using something seen by Page 2; nothing needed at the climax
  appears for the first time there. No helper, adult, magic or luck solves it.
- {LAST_PAGE_LINE}
- Excitement: the story has real adventure for this age and a big moment where it nearly goes wrong. Flag a flat,
  safe-all-the-way story as much as a frightening, graphic or cruel one.
- The child never touches a dangerous wild animal (snarling, cornered or hurt); friendly, magical or tame creatures are fine.
- Family: no invented family for the child (mum, dad, grandparents, siblings, aunts, uncles, cousins) unless the parent added them.
- Continuity: no contradictions; nobody knows a name or fact before learning it; objects and names stay consistent.
- Age fit: words and sentences match the age standard.
- Too much going on (check this first): flag any page that adds a new character, place or object after Page 2,
  uses gadgets or technical words, or crams more than one thing happening into a sentence. Its fix must remove things
  (cut the extra helper, gadget or place and give its job to something already in the story), never add.
- A little bit crazy: flag a story that has become sensible or ordinary, a big idea that fades after Page 1, or a
  solution that works by adult practicality instead of the story's own child logic.
- Voice and laughs: flag pages with no funny or delightful moment, forced "impressive" words, dialogue that only explains the plot, stacked
  adjectives, stock phrases, or a worn-out trope (fading/dimming/going-cold stakes, sneeze/hiccup puffs, a note giving
  the answer, a treasured item given up as the climax).
- The moral (if any) is shown through action, never stated. The theme and title promise are delivered."""


SCORE_CRITERIA_V8 = [
    ("opening_promise_resolved", "Every question/wish/mystery raised on Page 1 is clearly answered by the end."),
    ("child_drives_climax", "The child's own idea or action causes the resolution; not luck, an accident or a helper."),
    ("stakes_and_tension", "Real excitement and adventure for this age: something concrete is at stake, a big moment where it nearly goes wrong, and a reason to worry. A flat story where nothing is really at risk scores 6 at most. Lower it only for content that is graphic, cruel or leaves the child frightened at the end."),
    ("coherence", "Easy to follow: few characters, places and objects, each used well, and no confusing contradictions or loose threads. A busy story (many helpers, gadgets, places or technical words) scores 7 at most."),
    ("pacing", "Something NEW happens on every page and the listener always wants the next page. A page that mostly describes scenery, shows getting ready, or repeats the problem from the page before is a serious fault: any such page caps this score at 6, two or more at 5. The ending is not crammed."),
    ("moral_shown_not_told", "The moral (if any) is shown through choices and consequences, never stated or lectured."),
    ("age_fit_language", "Vocabulary and sentence craft match the listener's age, neither babyish nor too adult. Hard words put in to sound impressive lower this score."),
    ("imagery_and_humour", "A distinct read-aloud voice (refrain, narrator personality or wit, by age), specific surprising images rather than stacked adjectives, and real laughs from character on several pages. Generic description with one mild funny moment scores 7 at most; worn-out tropes (fading/dimming stakes, sneeze/hiccup puffs, shimmering) lower it."),
    ("satisfying_ending", "The ending: the happy result of the child's act, an earned callback and a satisfying final moment (a last laugh, a warm image). Complete, with no cliffhanger. It does not need to be sleepy."),
    ("originality", "One wonderfully odd big idea, taken seriously and working by child logic, that a child would tell a friend about. A sensible, ordinary premise (a runaway pet, a contest, a lost item) scores 7 at most."),
    ("want_again", "Would a child ask to hear this story again tomorrow night? 10 = they would beg for it; 7 = they would enjoy it once; 5 or less = they would lose interest."),
]

SCORE_CRITERIA_V8D = SCORE_CRITERIA_V8 + [
    ("easy_to_read_aloud", "A parent can read it aloud smoothly the first time, and a child of this age can picture every page: short clear sentences, one picture per page, no tangled action, no repeated events, the crazy thing never changing what it is. Long, crowded pages score 6 at most."),
]


EDITOR_V8E = """- Story logic (check right after reading aloud): flag a solution that would not really work by the story's own rules
  (a gesture "fixing" a physical problem), any page from Page 2 where the child only watches while a sidekick acts, and
  an ending that does not match the story's time and place. Fix by changing what the child does, never by adding things.
"""

SCORE_CRITERIA_V8E = [
    (key, desc + (" The child also acts on every page from Page 2; a sidekick doing the action while the child watches lowers this score." if key == "child_drives_climax"
                  else " A solution that would not really work by the story's own rules scores 7 at most." if key == "coherence" else ""))
    for key, desc in SCORE_CRITERIA_V8D
]


SCORE_CRITERIA_V8F = [
    (key, ("The ending: the big moment lands on the final page (the child's idea works there and the Page 1 want comes "
           "true, with the child at the centre), then one last delight that comes from what the child did; complete, no "
           "cliffhanger, not sleepy. If everything was already solved before the final page, so it is only aftermath, or "
           "the last moment belongs to a side character while the child watches, this scores 7 at most; a child who only waves, "
           "watches or smiles in the final lines scores 8 at most. An ending that just "
           "stops, or where the child only sits, rests, watches or shares a snack instead of a big moment, scores 7 at most "
           "(a calm closing line or two after the child's own moment, echoing Page 1, is good and is not marked down); a last page "
           "clearly shorter than the others scores 8 at most.") if key == "satisfying_ending"
          else (desc + " Doing the same thing again with more effort, more helpers or one more clue counts as repeating.") if key == "pacing"
          else desc)
    for key, desc in SCORE_CRITERIA_V8E
]


def final_page_short(text: str, min_words: Any) -> Optional[str]:
    """v8f: a measured check (no AI). The last page must carry a full payoff, so it may not come in under the age's
    minimum for a last page (every recent age-8 last page was 81-89 words against a minimum of 90)."""
    try:
        need = int(min_words or 0)
    except (TypeError, ValueError):
        return None
    words = len(re.sub(r"\s*(The End|Fin|FIN)\.?\s*$", "", str(text or "").strip()).split())
    return f"the last page has {words} words; it needs at least {need}" if need and words < need else None


def _editor_core() -> str:
    if v8f_enabled():
        climax = "(it starts on Page 6 and works on Page 7)"
        last = ("Every other question and thread is answered by Page 6. Page 7 is the big moment: the child's idea works and\n"
                "  the want comes true, then one last delight, with nothing new and no cliffhanger.")
    else:
        climax = "on Page 6"
        last = ("Every question and thread is answered by Page 6. Page 7 is the happy result, a callback and a satisfying final\n"
                "  moment, with nothing new and no cliffhanger.")
    return EDITOR_CHECKLIST_V8.replace("{CLIMAX_PAGES}", climax).replace("{LAST_PAGE_LINE}", last)


def editor_checklist() -> str:
    if _G():
        return _G().EDITOR_CHECKLIST
    if v8f_enabled():
        return EDITOR_READ_ALOUD_V8D + EDITOR_V8E + EDITOR_V8F + _editor_core()
    if v8e_enabled():
        return EDITOR_READ_ALOUD_V8D + EDITOR_V8E + _editor_core()
    return (EDITOR_READ_ALOUD_V8D + _editor_core()) if v8d_enabled() else _editor_core()


def score_criteria() -> list:
    if v8f_enabled():
        return SCORE_CRITERIA_V8F
    if v8e_enabled():
        return SCORE_CRITERIA_V8E
    return SCORE_CRITERIA_V8D if v8d_enabled() else SCORE_CRITERIA_V8


def score_schema() -> dict:
    crit = score_criteria()
    return {
        "type": "object",
        "properties": {**{key: {"type": "number"} for key, _ in crit},
                       "weakest_page": {"type": "integer"}, "top_issues": {"type": "array", "items": {"type": "string"}}},
        "required": [*[key for key, _ in crit], "weakest_page", "top_issues"],
    }


SCORE_RESPONSE_SCHEMA_V8 = {
    "type": "object",
    "properties": {
        **{key: {"type": "number"} for key, _ in SCORE_CRITERIA_V8},
        "weakest_page": {"type": "integer"},
        "top_issues": {"type": "array", "items": {"type": "string"}},
    },
    "required": [*[key for key, _ in SCORE_CRITERIA_V8], "weakest_page", "top_issues"],
}


# ---------------------------------------------------------------------------
# Page 7 review (safety net): align two lines with the v8 ending
# ---------------------------------------------------------------------------

def adjust_review_prompt(prompt: str) -> str:
    by_end = ("- By the end (the child's idea works on Page 7), " if v8f_enabled()
              else "- By the end (answered on Page 6, shown on Page 7), ")
    return (
        prompt
        .replace("includes a brief settled afterglow, not simply a stopped scene.",
                 "ends on a happy, satisfying final moment, not simply a stopped scene. It does not need to be sleepy or set at bedtime.")
        .replace("interchangeable bedtime paragraph", "interchangeable ending paragraph")
        .replace("- Page 7 must answer or fulfil the wish, question, promise, relationship need, or problem introduced on Page 1.",
                 by_end + "the wish, question, promise, relationship need, or problem introduced on Page 1 is answered or fulfilled.")
    )
