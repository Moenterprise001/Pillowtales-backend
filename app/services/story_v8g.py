"""Bedtime v8g (2 Dec 2026): one story recipe, fun first. ON by default (owner, 2 Dec: "make it happen").

Why (owner, 2 Dec): "these stories need to be fun ... follow the flow that any really good bedtime story author would
follow ... maybe some rules are overruling and preventing what should happen." The rule audit (project doc
"rule-clash-audit-2026-12-02") found:
  1. Several story shapes stacked at once: a random hook, a random plot shape (12 of them) and the page map. Some
     shapes contradict the page map ("the third try works"; "three places" vs "at most 2 places").
  2. "The big moment" meant both Page 5 and Page 7.
  3. Page 7 had to be "at least as long as the pages before" and also "may be a little shorter".
  4. Page 6 had four jobs.
  5. Fun was about 15% of the writer's instructions, buried in the middle; the rest was structure and bans.
  6. The editor looked for faults, never for delight, and its word list still allowed the moral word.

v8g gives the writer ONE recipe with an order of priority (always > the flow > fun to hear > keep it simple > nice to
have), says each thing once, and moves fun to the top. Things the code already checks and fixes afterwards (sentence
lengths, banned words, names, the moral word) are said briefly or not at all.

On by default. Emergency off switch: set BEDTIME_V8G=0 on Render and the server goes back to v8f exactly (no code
change; the Bedtime lock test ignores this setting, so the deploy still builds). The scorer is not changed, so old and
new stories are marked the same way.
"""
from __future__ import annotations

import os
import re
from typing import Any, Iterable

V8G_BUILD = "bedtime_v8g=20261202d"  # b: plan checks, passive ending; c: sound words; d: water, grown-up words, objects, Spanish endings


def switch_on() -> bool:
    return os.getenv("BEDTIME_V8G", "1").strip().lower() not in {"0", "false", "no", "off"}


def _band(age: Any) -> str:
    from app.services import story_v8 as V8
    return V8.band(age)


# ---------------------------------------------------------------------------
# The recipe (replaces STORY DESIGN, FEW THINGS, A LITTLE BIT CRAZY, READ-ALOUD, VOICE and ADVENTURE AND SAFETY)
# ---------------------------------------------------------------------------

_SAFE = {
    "young": "a little excitement (a wobble, a splash, a funny near miss), safe again within the page",
    "middle": "real adventure (a race against time, a near miss, a short scary moment that is quickly safe)",
    "older": "real adventure with tension and near misses; never graphic, cruel or hopeless",
}

_ODD = {
    "young": "a cloud that is afraid of heights, a shoe that wants to be a boat, a moon with hiccups",
    "middle": "a library where the books hatch, a dragon who collects lost socks, rain that falls upwards on Tuesdays",
    "older": "a law that only applies to people wearing hats, a map that sulks, a town where shadows go on strike",
}

_SOUNDS = {
    "young": "Sounds to enjoy on every page (Splosh! Boing! Tap, tap, tap.) and one short refrain that comes back, changing a little each time.",
    "middle": "Sounds to enjoy on most pages (Plop! Crunch! Whoosh!), especially at the exciting moments. A funny noise a character makes can come back.",
    "older": "A few well-placed sounds at the exciting moments; a running gag that comes back and pays off at the end.",
}

_SILLY = {
    "young": "obvious silliness: things done backwards or wrong (a sock worn as a hat, a cow that says quack), funny sounds, made-up names",
    "middle": "slapstick, silly rules taken literally, upside-down situations, made-up names, a character with a funny habit",
    "older": "wordplay, sayings taken literally, absurd logic followed with a straight face, characters who tease and argue",
}

_RHYTHM = {
    "young": "Short, bouncy sentences (mostly 4-9 words).",
    "middle": "Mostly short, lively sentences (6-12 words); now and then a longer build-up before a very short punchline.",
    "older": "Clear sentences, mostly under 15 words, with variety.",
}

_BUDGET = {
    "young": "one place (or a short trip with 2 stops), the child plus at most 2 others, one special object",
    "middle": "at most 2 places, the child plus at most 3 others, at most 2 special objects",
    "older": "at most 3 places, the child plus at most 4 others, at most 3 special objects",
}

# Short samples in PillowTales' own voice (never a named author's), to show the sound, not the story.
_SAMPLE = {
    "young": ('Splosh! The puddle jumped. Emily jumped too. "You can\'t do that," she said. "Puddles stay still." '
              'The puddle wobbled. It giggled. Then it jumped again. Splosh!'),
    "middle": ('Plop! A pancake landed on Emily\'s head. "Sorry!" honked the cook, who was a goose. "They jump when they\'re '
               'happy." Emily peeled it off. It was still warm. It was still wriggling. "Then why," said Emily, "is this one '
               'trying to run away?"'),
    "older": ('"Hats on," said the guard. "It\'s the law." Emily had no hat. She had a teapot. She looked at the teapot. The '
              'teapot, as far as a teapot can, looked back. "Fine," she said, and put it on her head. Tea ran down her nose. '
              '"Perfectly legal," said the guard, writing very slowly.'),
}


def recipe_block(age: Any) -> str:
    b = _band(age)
    return f"""HOW TO TELL THIS STORY (read this first; if two instructions ever pull against each other, the higher one wins):

1. ALWAYS (never broken):
- Safe to copy: the child never does anything a listener could copy and get hurt doing (no climbing on roofs, ledges
  or stacked furniture; no climbing ladders; no jumping or leaping off rocks, walls or furniture; no hot water, stoves,
  fire, sharp tools or medicines; no going off alone at night; no leaning over or standing at the edge of deep water,
  such as a river, pond, jetty or the sea). The child
  keeps a safe distance from dangerous wild animals. Story creatures and magic may do impossible things.
- Bedtime-sized trouble: {_SAFE[b]}; nothing is wrecked or lost for ever, nobody is hurt, nobody is left frightened.
- Only family the parent added; never invent a mum, dad, grandparent, sibling, aunt, uncle or cousin.

2. THE FLOW (one shape for every story; follow it page by page):
- One child, one want, one wonderfully odd thing taken completely seriously (like: {_ODD[b]}). Explore that one
  odd thing from new angles; don't add other odd things.
- Page 1: who, where, the odd thing, and what the child wants. Simple enough to say in one sentence.
- From Page 2 on, something new happens on every page (never the same page again in new words), made from what is
  already in the story.
- Page 2: something happens straight away. By its end the listener has seen the thing that will save the day.
- Page 3: the child tries something; it goes wrong in a funny way and shows something new.
- Page 4: a surprise changes the problem: it grows, moves, or is not what everyone thought.
- Page 5: the near miss: the most exciting moment so far, when it nearly goes wrong. Every open question is answered
  by the end of this page.
- Pages 3, 4 and 5 are three different kinds of event. Never the same action on two pages (the same jump, chase, fall
  or mistake again), and no random accident (a gust of wind, a fog) that has nothing to do with the odd thing.
- Page 6: the child's own idea, using the thing seen on Page 1 or 2 (the listener thinks "of course!"). The child
  starts doing it; the page ends just before it works.
- Page 7: the big moment. It works, and what the child wanted on Page 1 comes true, with the child at the centre.
  Then one last delight that only happens because of what the child did. Then one or two calm, warm lines back where
  the story began, so the child feels happy and settled. Never end on sleep, yawning or "ready for bed".

3. FUN TO HEAR (after ALWAYS and THE FLOW this matters most, more than any rule in 4 and 5; a child should want
   to keep listening to the very end):
- {_SOUNDS[b]}
- Talking on most pages: short lines that sound like real speech, each voice different. The child speaks at the
  important moments, especially on Pages 6 and 7.
- Something funny on every page: {_SILLY[b]}.
- Feelings you can hear: let the listener feel what the child feels through what the child says and does (knees
  wobbling, a gulp, a grin, a shout of "Yes!"), never a summary such as "she felt proud".
- A moment of play: each page may enjoy one funny moment, as long as the story has moved on by the page's end.
- A warm, playful narrator who may speak to the listener once or twice ("Now, you might think that was the end of it.
  It was not.").
- The child listens: never ask the listener to say, do, guess or repeat anything.
- How it should sound (our own voice; never copy it, its characters or its events):
  {_SAMPLE[b]}

4. KEEP IT SIMPLE (so the listener never gets lost):
- The whole story uses {_BUDGET[b]}. After Page 2 nothing new arrives: new events come from what is already there.
- One clear picture per page: who is there, where, and the one thing that happens. If something moves, say where it goes.
- {_RHYTHM[b]} Every sentence makes sense the first time it is heard. (Sound words such as "Boing!" are not counted
  as sentences.)
- The odd thing stays exactly what it is from Page 1 to the end.
- Things stay where they were last put, and with whoever last had them. When the child uses something seen earlier,
  the child remembers it (never "spots" it as if it were new).
- Everyday, concrete words a child of this age uses and can picture. No gadgets or technical words.
- Never these worn-out words: shimmer, shimmering, glimmer, glowing, sparkle, sparkled, sparkling, sparkly, twinkling,
  iridescent, velvety, moonlit.

5. NICE TO HAVE (only after everything above): fresh names and ideas, and none of the worn-out tropes listed at the end."""


def language_block(age: Any, vocab_text: str = "") -> str:
    """The age's word level, said once and short: the 'avoid' lines of the age standard only."""
    try:
        a = int(age or 0)
    except Exception:
        a = 0
    avoid = [line.strip() for line in str(vocab_text or "").splitlines() if line.strip().startswith("- Avoid")]
    lines = [f"WORDS FOR AGE {a} (never state the age in the story):",
             "- Words a child of this age uses every day and can picture."]
    lines += avoid
    return "\n".join(lines) + "\n"


def story_rules_block(theme: str, moral_line: str) -> str:
    return f"""STORY RULES (part of THE FLOW):
- THEME: "{theme}" is really in the story, matters to the plot and meets the child early.
- THE CHILD SOLVES IT: helpers may help a little or get it funnily wrong; no adult, helper, crowd, magic or luck solves
  it. From Page 2 on, the child does something that matters on every page.
- FAIR AND FOLLOWED THROUGH: everything set up as important pays off (especially on Page 1), nothing contradicts an
  earlier page, and the answer never depends on a rule or fact first mentioned at the climax.
- NAMES: nobody knows a new character's name until it is given on the page.
{moral_line}
- Plain prose only: no Markdown, asterisks, headings or bullets."""


TROPES = """WORN-OUT TROPES (never use):
- Stakes shown by a light, glow or colour fading, or something going cold or grey (use a queue getting longer, the tide
  creeping up the steps, a clock about to strike).
- A creature that sneezes, hiccups or burps puffs, bubbles, sparks or steam as the running joke.
- A note, scroll or book page that tells the child the answer.
- The child giving up a treasured possession as the climax."""


# ---------------------------------------------------------------------------
# Page map and ending (one meaning per word: Page 5 is the near miss; only Page 7 is the big moment)
# ---------------------------------------------------------------------------

PAGE_MAP = {
    2: "Something happens straight away; by the end of the page the thing that will save the day has been seen.",
    3: "The child tries something; it goes wrong in a funny way and shows something new.",
    4: "A surprise changes the problem: it grows, moves, or is not what everyone thought.",
    5: "The near miss: the most exciting moment so far, when it nearly goes wrong. Every open question is answered by the end of this page.",
    6: "The child's own idea, using the thing seen on Page 1 or 2: the child starts doing it. The page ends just before it works.",
    7: "The big moment: it works and the Page 1 want comes true, with the child at the centre; one last delight; then one or two calm lines back where it began.",
}


def page_map_block(pages: Iterable[int]) -> str:
    """The flow is said once, in the recipe; here only a reminder of the pages being written."""
    pages = [p for p in pages if 2 <= p <= 7]
    if not pages:
        return ""
    if len(pages) == 1:
        return f"PAGE MAP: Page {pages[0]}: {PAGE_MAP[pages[0]]}"
    return f"PAGE MAP: Pages {pages[0]}-{pages[-1]} follow THE FLOW above, page by page."


def ending_block(final_page: int = 7) -> str:
    prev = final_page - 1
    return f"""ENDING:
- Page {prev}: only the child's idea going into action (nothing left to explain). It ends just before it works.
- Page {final_page}, in this order: it works and the Page 1 want comes true; one last delight, new to this story (use the
  plan's payoff if it names one); then one or two calm, warm lines that echo Page 1. The child is at the centre and has the final moment (a side character may
  share it but never takes it over; never only waving, watching or smiling).
- Never end on the child only sitting, resting or watching, or on sharing a snack or warm drink (unless that food was
  the big idea); a calm line comes after the child's moment, never instead of it.
- Page {final_page} is about as long as the other pages, adds nothing new, at the story's own time and place, with no
  cliffhanger, no summary of feelings, no lesson and no sleep or "ready for bed" line. Then write exactly: The End."""


PLAN_PRECEDENCE = ("- If a beat clashes with the story rules (Page 5: the near miss, every question answered; Page 6: the child's "
                   "idea goes into action; Page 7: it works, the want comes true with the child at the centre, then one last "
                   "delight and a calm close), follow the rules and adjust the beat.")


# ---------------------------------------------------------------------------
# Page 1 (the hook is the kind of want; no plot shape) and the outline
# ---------------------------------------------------------------------------

def hook_block(hook_text: str) -> str:
    return ("WHAT THE CHILD WANTS (the kind of want for this story, made specific to this child, theme and world):\n"
            f"- {hook_text}.\n"
            "- One want only, simple enough to say in one sentence, so the child (not a helper) can solve it later.\n")


OUTLINE_INSTRUCTIONS = """OUTLINE (private; return it with Page 1 so the whole story is designed before it is written):
- big_idea: the one wonderfully odd idea at the heart of the story, the thing a child would tell a friend about,
  in one sentence. It must already show on Page 1.
- want: what the child wants or must do, in one sentence.
- solution_object: the one object, habit, skill or clue the child will use to solve it. It is seen on Page 1, or
  arrives on Page 2; set solution_seen_on_page to 1 or 2. If it is 1, show it naturally on Page 1 without pointing at it.
- big_moment: the NEAR MISS on Page 5, where it nearly goes wrong (not the ending).
- ending: Page 7: how the child's idea works and the want comes true, in one sentence.
- time_of_day: when the story happens (morning, after school, a stormy afternoon, night...). The ending happens then too.
- plot_shape: write "page_map"."""


# ---------------------------------------------------------------------------
# Editor: delight first, then the few things that break a story
# ---------------------------------------------------------------------------

EDITOR_CHECKLIST = """- FUN TO HEAR (check this first; it matters most): would a child of this age love hearing every page? Flag a page
  that is flat: no sound to enjoy, nobody talking, nothing funny, no feeling we can hear, or words and ideas too old for
  this age (abstract words, rules that need explaining). The fix names what to add (a sound, a funny line of dialogue,
  the child's reaction) using only characters and things already in the story.
- STORY LOGIC: first follow every important object page by page: who has it and where it is. Flag a page where an
  object is somewhere it could not be (in the child's pocket when a friend had it), is back after being used up or
  moved, or is "found" again as if new. Also flag anything else that contradicts an earlier page, a set-up that never
  pays off (especially anything on Page 1), a page where the child only watches, and a solution that would not really
  work by the story's own rules or depends on a fact first mentioned late.
- THE FLOW: Pages 3, 4 and 5 are three different kinds of event (a try that goes wrong, a surprise, the near miss),
  never the same action again. Page 6 ends just before the idea works. Page 7: it works and the Page 1 want comes true
  with the child at the centre, one new last delight, then one or two calm lines echoing Page 1. Flag the page before
  if the idea had already worked there (fix: end it just before success and move the success to Page 7), and flag
  Page 7 if the last delight is missing or replays an earlier action, or the child only watches at the end.
- SAFE: flag anything the child does that a listener could copy and get hurt doing (including leaning over or standing
  at the edge of deep water), touching a dangerous wild animal,
  invented family, or anything left frightening at the end.
- READ ALOUD: flag a sentence a parent would stumble on or must read twice, or tangled action (who is holding what).
- Flag any line that states the moral, or asks the listener to say, do, guess or repeat anything.
- Fixes change or cut; they never add a new character, place or object."""


def editor_age_standard(text: str) -> str:
    """The editor checks words against the same list the writer gets (the moral words are off it)."""
    from app.services import story_v8 as V8
    for word in V8._MORAL_WORDS_OFF_LISTS:
        text = text.replace(word + ",", ",").replace(word + ".", ".")
    return text


# ---------------------------------------------------------------------------
# v8g b (2 Dec 2026, from the first live checks): the writer was told, and still ended with "Emily sat under her giant
# yellow umbrella, watching the finished night sky" and "Esmy sat on the soft velvet cushion mats and smiled". The
# plan already let a side character do the last action, and stakes came from an unrelated clock ("the garden gates
# will lock" in a story about kittens napping). Checked in the plan, and the ending checked by the code (no AI).
# ---------------------------------------------------------------------------

PLAN_CHECK_EXTRA = [
    ("stakes_fit", True, "What goes wrong if the child fails (stakes and stake_sign) comes straight out of the Page 1 problem "
                         "and the big idea, not from an unrelated clock, gate, rule or deadline added only to make it urgent."),
    ("child_final_moment", True, "In final_image the child does or says something active at the very end (a cheer, a laugh, a "
                                 "line, a choice, a reward taken); the child is not only sitting, watching, smiling or grinning while "
                                 "a side character does the last action."),
]
MIDDLE_VARIED = ("The Page 3, 4 and 5 beats are three different kinds of event (a try that goes wrong, a surprise that changes "
                 "the problem, the near miss); none repeats an action from an earlier beat (the same jump, chase, fall, stuck "
                 "object or failed try again), and none is a random accident (a gust of wind, a fog, a slip) unconnected to the big idea.")

_PASSIVE_VERBS = r"(?:sat|sits|sitting|watched|watches|watching|smiled|smiles|grinned|grins|waved|waves|rested|rests|lay|yawned|looked\s+on|looked\s+up\s+at)"


_PASSIVE_VERBS_ES = (r"(?:se sentó|se sienta|se quedó (?:sentad[ao]|mirando|quiet[ao])|miró|miraba|mira|observó|observaba|"
                     r"sonrió|sonreía|saludó con la mano|descansó|bostezó)")


def passive_ending(text: str, child_name: str, gender: Any = None, language: str = "en") -> Any:
    """The child only sits, watches or smiles in one of the last two sentences (measured, no AI). Returns the reason or None.
    English and Spanish (d: 2 Dec 2026)."""
    from app.services import story_v8 as V8
    lang = str(language or "en").lower()[:2]
    if lang not in ("en", "es"):
        return None
    name = str(child_name or "").strip()
    subjects = [re.escape(name)] if name else []
    g = str(gender or "").strip().lower()
    if lang == "es":
        subjects += ["Ella"] if g in {"girl", "female", "f"} else ["Él"] if g in {"boy", "male", "m"} else ["Ella", "Él"]
        pattern = re.compile(r"^(?:Luego |Entonces |Y |Al final,? )?(?:" + "|".join(subjects) + r")\s+" + _PASSIVE_VERBS_ES + r"(?!\w)")
        lazy = re.compile(r"\bfeliz de (?:solo |sólo )?(?:sentarse|descansar|mirar)\b", re.I)
    else:
        subjects += ["She"] if g in {"girl", "female", "f"} else ["He"] if g in {"boy", "male", "m"} else ["She", "He"]
        pattern = re.compile(r"^(?:Then |And |Finally,? |Now )?(?:" + "|".join(subjects) + r")\s+" + _PASSIVE_VERBS + r"\b")
        lazy = re.compile(r"\b(?:happy|content) to (?:just )?(?:sit|rest|watch)\b", re.I)
    for sentence in V8.sentences_of(text)[-2:]:
        s = sentence.strip().lstrip("\"'\u201c\u2018\u00ab\u00a1\u00bf ")
        if pattern.match(s) or lazy.search(s):
            return f'the child only sits or watches at the end ("{s[:90]}")'
    return None


# ---------------------------------------------------------------------------
# v8g d (2 Dec 2026): grown-up words in stories for ages 3-6 (every real v8g story had a few: "frantically",
# "skittered", "nestled", "lunged", "notch"). Measured, English only. A page with 2 or more is sent back to swap them;
# a page already being rewritten gets the swap added to its fix.
# ---------------------------------------------------------------------------

GROWN_UP_WORDS = [
    "frantic", "frantically", "skitter", "skittered", "skittering", "nestle", "nestled", "nestling", "lunge", "lunged",
    "lunging", "notch", "mechanism", "inspection", "crystalised", "crystallised", "cascade", "cascaded", "cascading",
    "formal", "rhythmic", "dangerously", "investigate", "investigated", "responsibility", "extraordinary", "magnificent",
    "peculiar", "complicated", "astonished", "remarkable", "consequence", "tradition", "official", "cautious",
    "cautiously", "suspicious", "suspiciously", "determined", "determination", "solution", "triumphantly", "reluctantly",
    "hesitated", "immediately", "precisely", "exhausted", "furious", "glistening", "glistened", "dwindling", "shrouded",
]
_GROWN_UP_RE = re.compile(r"\b(" + "|".join(sorted(GROWN_UP_WORDS, key=len, reverse=True)) + r")\b", re.I)


def grown_up_words(text: str, age: Any, language: str = "en") -> list:
    """Words too old for ages 3-6 on this page (English only)."""
    try:
        a = int(age or 0)
    except Exception:
        return []
    if not (3 <= a <= 6) or not str(language or "en").lower().startswith("en"):
        return []
    found = []
    for m in _GROWN_UP_RE.finditer(str(text or "")):
        w = m.group(1).lower()
        if w not in found:
            found.append(w)
    return found


def grown_up_fix(words: list) -> str:
    return ("Swap these words for simple everyday ones a young child uses (keep everything else the same): "
            + ", ".join(words) + ".")


PASSIVE_ENDING_FIX = ("End with the child's own final moment: the child does or says something (a cheer, a laugh, a line of "
                      "dialogue, a choice, a reward taken), not only sitting, watching, smiling or waving. Then one or two calm, "
                      "warm lines that echo Page 1. Keep the same events; add nothing new.")


def final_page_min(target_min: Any) -> int:
    """'About as long as the other pages': the last page may be a little shorter than the usual page."""
    try:
        return int(int(target_min or 0) * 0.8)
    except (TypeError, ValueError):
        return 0
