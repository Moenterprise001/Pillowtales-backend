"""Standard Bedtime consistency layer (2026-11-09).

Five fixes, all scoped to Standard Bedtime Stories (Story Worlds untouched):

1. Hidden story plan  - generated in the background right after Page 1 so
   Pages 2-7 follow one decided arc (opening question + its answer, setback,
   the child's decisive act, callback, final image). No parent-visible delay.
2. Quality score      - the finished story is scored against a fixed rubric
   after Page 7 is saved. Score only: pages are already live, so no rewrites.
3. No repeats         - avoid opening seeds, titles and side-character names
   used in the child's recent stories plus globally overused names.
4. Input fixes        - custom moral reaches the model, custom themes get a
   matching opening seed, unsafe custom theme/moral text is rejected.
5. Generation trace   - one JSON record per story describing exactly which
   rules, seed, plan, retries, review results and score produced it.

Every helper here fails open: if anything goes wrong the story is generated
exactly as before and the failure is recorded in the trace.
"""
from __future__ import annotations

import hashlib
import re
import time
import unicodedata
from typing import Any, Dict, Iterable, List, Optional

QUALITY_BUILD = (
    "bedtime_v8=20261112(switch BEDTIME_V8) v7b_pro_tuning=20261112 story_craft_v7=20261112 plot_shapes=20261112 draft_role=20261112 base_model_38=20261112 page2_opens_with_event=20261112 opening_role=20261112 pronouns_from_gender=20261112 momentum=20261111 comfort_theme=20261111 family_from_theme=20261111 length_by_age=20261111 no_invented_family=20261111 story_memory=20261110 plan_check_timeout=20261110 page1_varied_openings=20261110 more_openings=20261110 plan_solution_stakes=20261110 planner_roles=20261110 names_hotfix=20261110 history30=20261110 role_names_fix=20261110 plan_rename=20261110 title_fresh=20261110 page2_first=20261110c draft_tolerant=20261110b escaped_newline_fix=20261110 page1_best_of=20261110 draft_revise=20261110 oxford_age_standard=20261110 model_routing=20261110 bedtime_prompts_v5c=20261110 plan_check=20261110 opening_seeds=20261110 bedtime_story_plan=20261109b plan_thinking=20261109 page1_name_freshness=20261109 bedtime_story_score=20261109 "
    "bedtime_no_repeat=20261109 custom_moral_passthrough=20261109 "
    "custom_theme_seed_match=20261109 custom_text_safety=20261109 "
    "generation_trace=20261109"
)

# Plan/score are not used for ages 0-2: those stories deliberately have no
# multi-beat plot (see bedtime_age_0_1_2_calibration).
PLAN_MIN_AGE = 3
SCORE_MIN_AGE = 3
PLAN_TIMEOUT_SECONDS = 20          # thinking plan (first attempt)
PLAN_FAST_TIMEOUT_SECONDS = 12     # fast fallback / banned-name retry
PLAN_CHECK_TIMEOUT_SECONDS = 25    # plan check and its revision, each (3.8 Flash checks took 14-22 s; 12 s timed out)
PLAN_MAX_OUTPUT_TOKENS = 6000      # thinking tokens share this budget
SCORE_TIMEOUT_SECONDS = 30
RECENT_HISTORY_LIMIT = 30  # openings/titles/hooks (was 10: a busy child recycled openings within a day)
NAME_HISTORY_LIMIT = 10    # names to avoid come from the most recent stories only
MAX_TRACE_EVENTS = 80


# ---------------------------------------------------------------------------
# Request-scoped state (attached to the GenerateStoryRequest instance, which
# travels from the route through Page 1 and into the background task).
# ---------------------------------------------------------------------------

def get_state(request: Any) -> Dict[str, Any]:
    state = getattr(request, "_quality_state", None)
    if not isinstance(state, dict):
        state = {}
        try:
            object.__setattr__(request, "_quality_state", state)
        except Exception:
            pass
    return state


def get_trace(request: Any) -> Dict[str, Any]:
    state = get_state(request)
    trace = state.get("trace")
    if not isinstance(trace, dict):
        trace = {
            "quality_build": QUALITY_BUILD,
            "created_at_epoch": round(time.time(), 3),
            "events": [],
        }
        state["trace"] = trace
    return trace


def trace_set(request: Any, key: str, value: Any) -> None:
    try:
        get_trace(request)[key] = value
    except Exception:
        pass


def trace_event(request: Any, name: str, **data: Any) -> None:
    try:
        events = get_trace(request).setdefault("events", [])
        if len(events) >= MAX_TRACE_EVENTS:
            return
        clean = {k: (str(v)[:300] if isinstance(v, str) else v) for k, v in data.items()}
        events.append({"t": round(time.time(), 2), "event": name, **clean})
    except Exception:
        pass


def fingerprint(text: Any) -> str:
    return hashlib.sha1(str(text or "").encode("utf-8")).hexdigest()[:10]


# ---------------------------------------------------------------------------
# Fix 4a: custom text safety (deterministic, zero latency).
# This is a first-line guard only. Gemini's own safety settings remain.
# ---------------------------------------------------------------------------

_UNSAFE_WORDS = {
    # sexual
    "sex", "sexy", "sexual", "erotic", "erotica", "porn", "porno", "nude", "nudes",
    "naked", "prostitute", "prostitution", "stripper", "brothel", "fetish", "horny",
    "sexo", "erotico", "erotica", "desnudo", "desnuda", "prostitucion", "puta",
    "sexe", "sexuel", "nackt", "sesso",
    # hate / extremism
    "nazi", "nazis", "skinhead", "skinheads", "kkk", "hitler", "swastika",
    "genocide", "terrorist", "terrorism", "jihad",
    # violence / harm
    "violence", "violent", "murder", "murderer", "kill", "killing", "killer",
    "gore", "torture", "rape", "suicide", "selfharm", "stab", "stabbing",
    "shooting", "massacre", "violencia", "matar", "asesinato", "suicidio",
    # drugs / alcohol
    "drugs", "cocaine", "heroin", "meth", "weed", "marijuana", "cannabis",
    "vodka", "whisky", "whiskey", "drunk", "droga", "drogas", "cocaina",
}
_UNSAFE_PHRASES = ("self harm", "white power", "white pride", "blow job", "one night stand")


def _normalise_text(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", text.lower()).strip()


def unsafe_custom_text(*values: Any) -> Optional[str]:
    """Return the offending term if any custom theme/moral text is unsuitable."""
    for value in values:
        text = _normalise_text(value)
        if not text:
            continue
        for phrase in _UNSAFE_PHRASES:
            if phrase in text:
                return phrase
        for word in re.findall(r"[a-z]+", text):
            if word in _UNSAFE_WORDS:
                return word
    return None


# ---------------------------------------------------------------------------
# Fix 4b: theme -> opening-seed families for custom / unmapped themes.
# ---------------------------------------------------------------------------

THEME_SEED_ALLOWLIST: Dict[str, set] = {
    "space": {"ancient_observatory", "star_painter_cottage", "river_of_stars", "moon_bakery", "pillow_harbour", "floating_cloud_city", "northern_lights_village"},
    "dragons": {"dragon_market", "dragon_post_office", "dragon_nursery", "dragon_lighthouse", "dragon_bakery", "dragon_flying_school", "dragon_cloud_stables", "dragon_strawberry_garden"},
    "princess": {"glass_slipper_cafe", "sleepy_castle_hall", "princess_tea_garden", "princess_lantern_festival", "princess_sky_ponies", "princess_palace_nursery"},
    "animals": {"rock_pool_friends", "forest_school", "honeybee_palace", "little_lighthouse_cafe", "sleepy_forest_path", "amazon_treehouse", "jungle_waterfall", "whale_island"},
    "forest": {"sleepy_forest_path", "forest_school", "hidden_garden_gate", "rainbow_garden", "lantern_treehouse"},
    "dinosaurs": {"dinosaur_kindergarten", "hidden_dinosaur_valley", "dinosaur_museum_night", "dinosaur_island_farm", "dinosaur_puddle_park", "fossil_dig"},
    "underwater": {"underwater_palace", "mermaid_library", "whale_island", "seaside_cave", "rock_pool_friends", "bubble_reef_school"},
    "adventure": {"pillow_harbour", "glowing_attic", "hidden_garden_gate", "toymaker_workshop", "little_lighthouse_cafe", "pirate_harbour", "desert_caravan", "enchanted_hot_air_balloon", "sky_train_station"},
    "magic": {"moonlit_library", "toymaker_workshop", "rainbow_garden", "hidden_garden_gate", "clockwork_greenhouse", "sleepy_puppet_theatre"},
    "winter": {"snowy_village", "northern_lights_village"},
    "trains": {"dream_train_carriage", "sky_train_station"},
    "circus": {"cloud_circus", "sleepy_puppet_theatre"},
}

# 10 Nov 2026: new openings per theme (superheroes now has its own list: adventure + hero openings).
THEME_SEED_ALLOWLIST['adventure'].update(['adventure_kite_hill', 'adventure_wet_ink_maps'])
THEME_SEED_ALLOWLIST['animals'].update(['animal_country_bus', 'animal_night_vet'])
THEME_SEED_ALLOWLIST['dinosaurs'].update(['dinosaur_egg_nursery', 'dinosaur_school_bus'])
THEME_SEED_ALLOWLIST['dragons'].update(['dragon_laundry', 'dragon_lost_property'])
THEME_SEED_ALLOWLIST['forest'].update(['forest_acorn_library', 'forest_firefly_bridge'])
THEME_SEED_ALLOWLIST['magic'].update(['magic_weather_umbrellas', 'magic_wizard_cafe'])
THEME_SEED_ALLOWLIST['princess'].update(['princess_moving_maze', 'princess_royal_kitchen'])
THEME_SEED_ALLOWLIST['space'].update(['space_comet_lake', 'space_lunchbox_rocket'])
THEME_SEED_ALLOWLIST["superheroes"] = set(THEME_SEED_ALLOWLIST["adventure"]) | {'hero_cape_repair', 'hero_rooftop_garden'}
THEME_SEED_ALLOWLIST['underwater'].update(['underwater_bottle_post', 'underwater_submarine_bakery'])
THEME_SEED_ALLOWLIST['winter'].update(['winter_owl_skating', 'winter_sock_sledge'])
THEME_ALIASES = {
    "dragon": "dragons", "animal": "animals", "dinosaur": "dinosaurs", "princesses": "princess",
    "superhero": "superheroes", "emotions": "forest",
}
# Seeds that adapt to almost any subject; used when a custom theme matches nothing.
NEUTRAL_SEED_FAMILIES = {"glowing_attic", "hidden_garden_gate", "toymaker_workshop", "moonlit_library", "pillow_harbour", "lantern_treehouse"}

CUSTOM_THEME_KEYWORDS: Dict[str, Iterable[str]] = {
    "underwater": ("mermaid", "merman", "ocean", "sea", "fish", "whale", "shark", "dolphin", "underwater", "beach", "octopus", "turtle", "coral", "sirena", "mar", "oceano", "pez"),
    "dinosaurs": ("dinosaur", "dino", "trex", "rex", "raptor", "dinosaurio"),
    "dragons": ("dragon", "dragons", "dragones"),
    "space": ("space", "star", "stars", "moon", "planet", "rocket", "astronaut", "alien", "galaxy", "comet", "espacio", "luna", "estrella", "cohete"),
    "winter": ("snow", "winter", "christmas", "santa", "reindeer", "ice", "frozen", "penguin", "nieve", "navidad", "invierno"),
    "trains": ("train", "trains", "railway", "tren"),
    "circus": ("circus", "clown", "juggler", "puppet", "circo", "payaso"),
    "princess": ("princess", "prince", "castle", "queen", "king", "knight", "palace", "princesa", "principe", "castillo", "reina", "rey"),
    "magic": ("magic", "wizard", "witch", "fairy", "fairies", "unicorn", "spell", "potion", "elf", "magia", "mago", "bruja", "hada", "unicornio"),
    "animals": ("animal", "animals", "rabbit", "bunny", "cat", "kitten", "dog", "puppy", "farm", "horse", "pony", "bear", "fox", "owl", "pet", "zoo", "lion", "tiger", "monkey", "elephant", "panda", "hamster", "conejo", "perro", "gato", "granja", "caballo", "oso"),
    "forest": ("forest", "woods", "tree", "trees", "garden", "flower", "flowers", "friendship", "friend", "friends", "feelings", "bosque", "jardin", "amistad"),
    "adventure": ("pirate", "pirates", "treasure", "adventure", "explorer", "explore", "balloon", "hero", "heroes", "super", "superhero", "soccer", "football", "sport", "sports", "race", "robot", "robots", "car", "cars", "desert", "aventura", "pirata", "tesoro", "futbol", "heroe"),
}


def resolve_theme_seed_families(theme: Any, custom_theme: Any) -> tuple[Optional[set], str]:
    """Return (allowed seed families, pool label) for a theme request."""
    custom = _normalise_text(custom_theme)
    key = _normalise_text(theme).replace("-", "_").replace(" ", "_")
    key = THEME_ALIASES.get(key, key)

    if not custom and key in THEME_SEED_ALLOWLIST:
        return THEME_SEED_ALLOWLIST[key], "theme_filtered"

    text = custom or _normalise_text(theme)
    words = set(re.findall(r"[a-z]+", text))
    # Light stemming so plurals and compounds match ("mermaids", "starfish").
    stems = words | {w[:-1] for w in words if w.endswith("s") and len(w) > 3} | {w[:-2] for w in words if w.endswith("es") and len(w) > 4}
    for theme_key, keywords in CUSTOM_THEME_KEYWORDS.items():
        if stems.intersection(keywords) or any(
            len(keyword) >= 4 and word.startswith(keyword) for word in words for keyword in keywords
        ):
            return THEME_SEED_ALLOWLIST[theme_key], f"custom_keyword:{theme_key}"
    if key in THEME_SEED_ALLOWLIST:
        return THEME_SEED_ALLOWLIST[key], "theme_filtered"
    if text:
        return NEUTRAL_SEED_FAMILIES, "custom_neutral"
    return None, "full_age_pool"


# ---------------------------------------------------------------------------
# Fix 3: no repeats.
# ---------------------------------------------------------------------------

# Data-driven (Supabase, 9 Nov 2026): Barnaby appeared in 17 bedtime stories.
OVERUSED_DEFAULT_NAMES = [
    "Barnaby", "Pip", "Sparkle", "Squeaky", "Whiskers", "Willow", "Barry",
    "Twinkle", "Pippin", "Bartholomew", "Mr. Fluffles",
]
COMPANION_SHORT_NAMES = {"Luna", "Milo", "Spark", "Stella", "Bramble"}


def seed_text_signatures(seed_families: Iterable[dict]) -> Dict[str, str]:
    """A distinctive lowercase phrase from each opening, used to spot it in old Page 1 text."""
    signatures: Dict[str, str] = {}
    for seed in seed_families or []:
        words = re.findall(r"[a-z']+", _normalise_text(str(seed.get("en") or "").replace("{childName}", "")))
        if len(words) >= 8:
            signatures[seed.get("family")] = " ".join(words[2:8])
    return signatures


def load_recent_history(story_repo: Any, user_id: Any, child_name: Any, limit: int = RECENT_HISTORY_LIMIT,
                        seed_signatures: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    history: Dict[str, Any] = {"families": set(), "family_order": [], "titles": [], "names": [], "loaded": False}
    if not story_repo or not user_id:
        return history
    client = getattr(story_repo, "client", None)
    if client is None:
        return history

    def _query(columns: str):
        query = (
            client.table("stories").select(columns)
            .eq("user_id", str(user_id))
            .is_("story_world_slug", "null")
            .order("created_at", desc=True)
            .limit(limit)
        )
        if child_name:
            query = query.eq("child_name", str(child_name))
        return query.execute().data or []

    rows = None
    column_sets = [
        # Only the trace fields needed, so 30 rows stay small and Page 1 is not slowed down.
        "id,created_at,title,characters,seed_family:generation_trace->seed->>family,trace_hook:generation_trace->>page1_hook,plot_shape:generation_trace->plan->>plot_shape,first_page:pages->>0",
        "id,created_at,title,characters,seed_family:generation_trace->seed->>family,trace_hook:generation_trace->>page1_hook,first_page:pages->>0",
        "id,created_at,title,characters,generation_trace,first_page:pages->>0",
        "title,characters,generation_trace",
        "title,characters",  # column not migrated yet
    ]
    last_exc: Optional[Exception] = None
    for columns in column_sets:
        try:
            rows = _query(columns)
            break
        except Exception as exc:
            last_exc = exc
    if rows is None:
        history["error"] = str(last_exc)[:200]
        rows = []

    # Story memory (10 Nov 2026): labels of stories that have left the library still count.
    memory_rows = load_story_memory(client, user_id, child_name, limit)
    history["memory_rows"] = len(memory_rows)
    if memory_rows:
        in_library = {str(r.get("id")) for r in rows if r.get("id")}
        extra = [m for m in memory_rows if not m.get("story_id") or str(m.get("story_id")) not in in_library]
        merged = [*rows, *[{
            "created_at": m.get("created_at"), "title": m.get("title"),
            "characters": [{"name": n} for n in (m.get("names") or [])],
            "seed_family": m.get("seed_family"), "trace_hook": m.get("page1_hook"), "plot_shape": m.get("plot_shape"),
        } for m in extra]]
        merged.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
        rows = merged[:limit]
    if not rows and history.get("error"):
        return history

    child_key = _normalise_text(child_name)
    for index, row in enumerate(rows):
        title = str(row.get("title") or "").strip()
        if title:
            history["titles"].append(title)
        if index < NAME_HISTORY_LIMIT:
            for character in row.get("characters") or []:
                name = str((character or {}).get("name") if isinstance(character, dict) else character or "").strip()
                if name and _normalise_text(name) != child_key and name not in history["names"]:
                    history["names"].append(name)
        trace = row.get("generation_trace") or {}
        trace = trace if isinstance(trace, dict) else {}
        hook = row.get("trace_hook") or trace.get("page1_hook")
        if hook:
            history.setdefault("hooks", []).append(hook)
        shape = row.get("plot_shape") or (trace.get("plan") or {}).get("plot_shape")
        if shape:
            history.setdefault("plot_shapes", []).append(shape)
        family = row.get("seed_family") or (trace.get("seed") or {}).get("family")
        if not family and row.get("first_page") and seed_signatures:
            # Stories made before the trace existed: recognise the opening from Page 1.
            page_one = " ".join(re.findall(r"[a-z']+", _normalise_text(row.get("first_page"))))
            for fam, signature in seed_signatures.items():
                if signature and signature in page_one:
                    family = fam
                    history.setdefault("families_from_text", []).append(fam)
                    break
        if family:
            history["families"].add(family)
            if family not in history["family_order"]:
                history["family_order"].append(family)  # most recent first
    history["loaded"] = True
    return history


# ---- Invented family (11 Nov 2026): "why mention Emily's grandfather when Emily may not have a grandparent?" ----
FAMILY_GROUPS = {
    "grandparent": r"grand(?:ma|pa|mother|father|mama|papa|ad|dad|parents?)|granny|gran|nana|nan|great[- ]grand\w+",
    "parent": r"mum|mummy|mom|mommy|mother|dad|daddy|father|parents",
    "sibling": r"brother|sister|siblings?",
    "extended": r"aunt|auntie|aunty|uncle|cousin",
}
_RELATION_TO_GROUP = [
    (r"grand|granny|gran\b|nana|nan\b", "grandparent"),
    (r"mum|mom|mother|mam|dad|father|papa|parent|step", "parent"),
    (r"brother|sister|sibling|twin", "sibling"),
    (r"aunt|uncle|cousin", "extended"),
]


def allowed_family_groups(request: Any) -> set:
    groups = set()
    for character in getattr(request, "characters", None) or []:
        relation = str(getattr(character, "relationship", "") or "").lower()
        for pattern, group in _RELATION_TO_GROUP:  # first match only: "grandmother" is not "mother"
            if re.search(pattern, relation):
                groups.add(group)
                break
    # Family the parent named in their own theme or moral ("Daddy stopped the pain in my stomach") is wanted.
    typed = " ".join(str(getattr(request, f, "") or "") for f in ("customTheme", "customMoral")).lower()
    if typed.strip():
        for group, words in FAMILY_GROUPS.items():
            if re.search(rf"\b(?:{words})\b", typed):
                groups.add(group)
    return groups


def invented_family_mentions(text: Any, request: Any, already_told: Any = "") -> List[str]:
    """The child's own family members mentioned in English text that the parent did not add.

    Catches "her grandpa", "Emily's mum", "his grandmother" and family words used as names
    ("Grandpa said", "Nana's tea set", "Uncle Jed"). A creature's family ("the dragon's mother") is fine.
    """
    if str(getattr(request, "storyLanguageCode", "en") or "en").lower()[:2] != "en":
        return []
    raw = str(text or "")
    allowed = allowed_family_groups(request)
    child = re.escape(str(getattr(request, "childName", "") or "").strip()) or "zzzz"
    found: List[str] = []
    for group, words in FAMILY_GROUPS.items():
        if group in allowed:
            continue
        possessive = re.compile(
            rf"\b(?:her|his|their|your|{child}['’]s)\s+(?:(?:dear|old|kind|sweet|beloved|own|favou?rite|wise|little|big|baby|clever|gentle)\s+)*(?:{words})\b",
            re.IGNORECASE,
        )
        as_name = re.compile(
            rf"(?<![Tt]he )(?<![Aa] )(?<![Hh]er )(?<![Hh]is )\b(?:{words.replace('mother|', '').replace('father|', '')})\b"
            rf"(?=['’]s\b|\s+(?:said|smiled|laughed|whispered|told|says|had|was|used|always|would|gave|hugged|called)\b|\s+(?-i:[A-Z][a-z]+)|[,.!?])",
            re.IGNORECASE,
        )
        for m in possessive.finditer(raw):
            found.append(m.group(0))
        for m in as_name.finditer(raw):
            word = m.group(0)
            if word[:1].isupper():
                found.append(word)
        # A capitalised family word in mid-sentence is being used as a name ("a promise to Grandpa", "with Nana").
        name_words = words.replace('mother|', '').replace('father|', '')
        for m in re.finditer(rf"\b(?:{name_words})\b", raw, re.IGNORECASE):
            word = m.group(0)
            if not word[:1].isupper():
                continue
            before = raw[:m.start()].rstrip()
            prev = (re.findall(r"[A-Za-z’']+$", before) or [""])[0].lower()
            if before and before[-1] not in '.!?"“\n:' and prev not in ("the", "a", "an", "her", "his", "their", "my", "your", "our"):
                found.append(word)
    # Family already on a published page (Page 1) must stay consistent: do not flag it again.
    told = str(already_told or "").lower()
    seen: List[str] = []
    for f in found:
        key_word = f.split()[-1].lower().replace("’s", "").replace("'s", "")
        if told and re.search(rf"\b{re.escape(key_word)}\b", told):
            continue
        if f.lower() not in [x.lower() for x in seen]:
            seen.append(f)
    return seen


# ---- Story length by age (11 Nov 2026) ----
# Picture books (ages 3-8) are usually under 1,000 words, most often 300-800; bedtime reading guidance is
# about 3-5 minutes at 2-3, 8-12 at 4-5 and longer from 6. Seven pages at every age; Page 1 a little lighter.
# (target_min, target_max, hard_max) words for (Page 1, Pages 2-6, Page 7). Ages 0-2 keep their own budgets.
AGE_PAGE_BUDGETS = {
    # The hard maximum sits ~30% above the target so normal overshoot never costs a retry; the target steers length.
    3: ((35, 50, 65), (45, 65, 85), (45, 65, 85)),          # ~400 words, ~4 min
    4: ((45, 65, 85), (60, 80, 104), (60, 80, 104)),        # ~520 words, ~5 min
    5: ((65, 85, 110), (80, 105, 137), (80, 105, 137)),     # ~690 words, ~6 min
    6: ((65, 85, 110), (80, 105, 137), (80, 105, 137)),
    7: ((85, 110, 143), (100, 135, 176), (100, 135, 176)),  # ~850 words, ~7 min
    8: ((85, 110, 143), (100, 135, 176), (100, 135, 176)),
    9: ((100, 130, 145), (115, 155, 170), (115, 155, 170)),  # unchanged, ~950 words
    10: ((100, 130, 145), (115, 155, 170), (115, 155, 170)),
    11: ((110, 140, 175), (125, 165, 200), (125, 165, 200)),  # ~1,050 words, ~9 min
    12: ((110, 140, 175), (125, 165, 200), (125, 165, 200)),
}
# Thin-page floor (words, sentences) for Pages 2-7, kept below each age's target minimum.
AGE_MIN_PAGE_WORDS = {3: (32, 3), 4: (42, 3), 5: (60, 4), 6: (60, 4), 7: (75, 4), 8: (75, 4),
                      9: (90, 4), 10: (90, 4), 11: (95, 4), 12: (95, 4)}


STORY_MEMORY_TABLE = "story_memory"


def load_story_memory(client: Any, user_id: Any, child_name: Any, limit: int = RECENT_HISTORY_LIMIT) -> List[Dict[str, Any]]:
    """Recent memory rows for this child (newest first). Fails open (table missing -> [])."""
    for columns in ("story_id,created_at,title,seed_family,page1_hook,plot_shape,names",
                    "story_id,created_at,title,seed_family,page1_hook,names"):  # before the plot_shape column existed
        try:
            query = (
                client.table(STORY_MEMORY_TABLE).select(columns)
                .eq("user_id", str(user_id)).order("created_at", desc=True).limit(limit)
            )
            if child_name:
                query = query.eq("child_name", str(child_name))
            return list(query.execute().data or [])
        except Exception:
            continue
    return []


def story_memory_row(request: Any, story_id: Any, user_id: Any, title: Any, characters: Any) -> Dict[str, Any]:
    """The labels kept for one story: never any story text."""
    names: List[str] = []
    child_key = _normalise_text(getattr(request, "childName", ""))
    for character in characters or []:
        name = str((character or {}).get("name") if isinstance(character, dict) else character or "").strip()
        if name and _normalise_text(name) != child_key and name not in names:
            names.append(name[:60])
    trace = get_trace(request)
    return {
        "user_id": str(user_id),
        "child_name": str(getattr(request, "childName", "") or ""),
        "story_id": str(story_id) if story_id else None,
        "title": str(title or "")[:200],
        "seed_family": (trace.get("seed") or {}).get("family"),
        "page1_hook": trace.get("page1_hook"),
        "plot_shape": ((trace.get("plan") or {}).get("plot_shape") or None),
        "names": names[:12],
    }


# Titles and role words saved as "character names" (e.g. "The Princess", "Princess Lily",
# "Captain Thistle") must not ban the word itself: a princess story could not say "Princess".
ROLE_WORDS = {
    "the", "a", "an", "princess", "prince", "king", "queen", "captain", "elder", "old", "young", "little", "baby", "big",
    "mr", "mrs", "ms", "miss", "mister", "lady", "lord", "sir", "dame", "dr", "doctor", "professor", "uncle", "aunt",
    "auntie", "granny", "grandma", "grandpa", "grandad", "grandmother", "grandfather", "nan", "nana", "mum", "mummy",
    "mom", "mommy", "dad", "daddy", "papa", "mama", "farmer", "wizard", "witch", "fairy", "mermaid", "dragon", "giant",
    "royal", "announcer", "advisor", "guard", "knight", "teacher", "chef", "baker", "keeper", "star", "painter",
}


def clean_character_name(name: Any) -> str:
    """A saved character "name" -> the real name to avoid, or "" if it is only a description.

    'Princess Lily' -> 'Lily'; 'Captain Thistle' -> 'Thistle'; 'Old Nell' -> 'Nell';
    'The Princess', 'The tiny dragon', 'The Young Unicorn', 'Sun-Drake chick', 'Princess' -> ''.
    """
    words = str(name or "").split()
    if not words or re.sub(r"[^a-z]", "", words[0].lower()) in {"the", "a", "an"}:
        return ""
    kept = [w for w in words if re.sub(r"[^a-z]", "", w.lower()) not in ROLE_WORDS]
    if not kept or any(not w[:1].isupper() for w in kept):
        return ""
    return " ".join(kept)


def avoid_names_for(request: Any, history: Dict[str, Any], companion: Optional[dict]) -> List[str]:
    keep = {_normalise_text(getattr(request, "childName", ""))}
    if companion:
        keep.add(_normalise_text(companion.get("short_name")))
        keep.add(_normalise_text(companion.get("name")))
    for character in getattr(request, "characters", None) or []:
        keep.add(_normalise_text(getattr(character, "name", "")))
    names: List[str] = []
    # Overused names first: they must never be pushed out by a long history.
    history_names = [clean_character_name(n) for n in history.get("names", [])]
    for name in [*OVERUSED_DEFAULT_NAMES, *sorted(COMPANION_SHORT_NAMES), *history_names]:
        if not name or _normalise_text(name) in keep or name in names:
            continue
        # Skip generic family labels such as Nan / Daddy / Grandma.
        if _normalise_text(name) in {"nan", "nana", "daddy", "mummy", "mommy", "mum", "mom", "dad", "grandma", "grandad", "grandpa", "granny"}:
            continue
        names.append(name)
    return names[:40]


# Data-driven (Supabase, 10 Nov 2026): "whispering" was in 22 bedtime titles,
# "secret" 11, "lost" 8, "sleepy" 7, "brave" 5.
OVERUSED_TITLE_WORDS = ["Whispering", "Secret", "Lost", "Sleepy", "Brave", "Silver", "Little", "Starry", "Magical", "Mysterious"]


def overused_title_words_in(title: Any) -> List[str]:
    words = {w.lower() for w in re.findall(r"[A-Za-z]+", str(title or ""))}
    return [w for w in OVERUSED_TITLE_WORDS if w.lower() in words]


def avoid_repeats_block(request: Any, history: Dict[str, Any], companion: Optional[dict]) -> str:
    names = avoid_names_for(request, history, companion)
    titles = history.get("titles", [])[:RECENT_HISTORY_LIMIT]
    if not names and not titles and not prompts_v5_enabled():
        return ""
    lines = ["FRESHNESS — AVOID REPEATS:"]
    if titles:
        lines.append("- This child has already heard stories with these titles. Do not reuse or closely echo them: " + "; ".join(titles) + ".")
    if names:
        lines.append("- Do not use these names for any new side character (they are overused or already heard): " + ", ".join(names) + ". Invent a fresh, easy-to-say name that suits the world.")
    lines.append("- Do not repeat a premise this child has already heard (for example the same lost object, same letter mystery, same school).")
    if prompts_v5_enabled():
        lines.append("- TITLE: do not use these overused title words: " + ", ".join(OVERUSED_TITLE_WORDS) + ". Never put the moral or a form of it in the title. Name the specific thing this story is about.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Fix 1: hidden story plan.
# ---------------------------------------------------------------------------

PLAN_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "opening_question": {"type": "string"},
        "answer_to_opening_question": {"type": "string"},
        "hidden_explanation": {"type": "string"},
        "stakes": {"type": "string"},
        "beats": {"type": "array", "items": {"type": "string"}, "minItems": 6, "maxItems": 6},
        "setback": {"type": "string"},
        "childs_decisive_act": {"type": "string"},
        "callback_detail": {"type": "string"},
        "final_image": {"type": "string"},
        "threads_to_close": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "opening_question", "answer_to_opening_question", "hidden_explanation", "stakes", "beats",
        "setback", "childs_decisive_act", "callback_detail", "final_image", "threads_to_close",
    ],
}


PLAN_V5_EXTRA_FIELDS = {
    "solution_key": {"type": "string"},
    "solution_planted_page": {"type": "integer"},
    "stake_for_child": {"type": "string"},
    "stake_sign": {"type": "string"},
    "signature_delight": {"type": "string"},
    "plot_shape": {"type": "string"},
    "child_flaw": {"type": "string"},
    "comic_trait": {"type": "string"},
}
PLAN_RESPONSE_SCHEMA_V5 = {
    "type": "object",
    "properties": {**PLAN_RESPONSE_SCHEMA["properties"], **PLAN_V5_EXTRA_FIELDS},
    "required": [*PLAN_RESPONSE_SCHEMA["required"], *PLAN_V5_EXTRA_FIELDS.keys()],
}


def plan_response_schema() -> dict:
    return PLAN_RESPONSE_SCHEMA_V5 if prompts_v5_enabled() else PLAN_RESPONSE_SCHEMA


_PLAN_STOPWORDS = set("""the a an and or of to in on at by for with from into onto her his their its she he they them this that these those
is was are were be been being has have had will would can could should must not no yes very just only also then than
when what where which who whom whose why how all any each every some more most other such own same so too out up down
over under again once here there about after before while because until little tiny big small old new one two three
child emily makes made make uses used using give gives gave take takes took page story""".split())


def _key_words(text: Any, limit: int = 3) -> List[str]:
    words = [w for w in re.findall(r"[a-z][a-z'-]+", str(text or "").lower()) if len(w) >= 4 and w not in _PLAN_STOPWORDS]
    seen: List[str] = []
    for w in sorted(words, key=len, reverse=True):
        if w not in seen:
            seen.append(w)
    return seen[:limit]


def _mentions(beat: Any, key_words: List[str]) -> bool:
    text = str(beat or "").lower()
    return any(re.search(r"(?<![a-z])" + re.escape(w[:max(4, len(w) - 2)]), text) for w in key_words)


def structural_plan_issues(plan: Any, request_for_family: Any = None, page_one: str = "") -> List[tuple]:
    """Deterministic v5 checks: the solution is planted on Page 2 or 3 and used on Page 6, the stake is
    visible by Page 3 and worse at the setback, and the signature delight returns. Returns [(key, issue)]."""
    if not isinstance(plan, dict) or not prompts_v5_enabled():
        return []
    if _v8():
        return _v8().structural_plan_issues(plan, request_for_family, page_one)
    beats = list(plan.get("beats") or [])
    if len(beats) < 6:
        return []
    issues: List[tuple] = []
    key = _key_words(plan.get("solution_key"))
    if not key:
        issues.append(("solution_planted", "solution_key is missing: name the exact object, habit, clue or skill the child uses on Page 6."))
    else:
        if not (_mentions(beats[0], key) or _mentions(beats[1], key)):
            issues.append(("solution_planted", f"The solution ({plan.get('solution_key')}) is not shown in the Page 2 or Page 3 beat. "
                                               "Put it into the Page 3 beat in a natural, memorable way so the listener notices it."))
        if not _mentions(beats[4], key):
            issues.append(("solution_planted", f"The Page 6 beat does not use the planted solution ({plan.get('solution_key')})."))
    sign = _key_words(plan.get("stake_sign"))
    if not sign:
        issues.append(("stake_felt", "stake_sign is missing: name the visible sign that the loss is coming."))
    else:
        if not (_mentions(beats[0], sign) or _mentions(beats[1], sign)):
            issues.append(("stake_felt", f"The visible stake sign ({plan.get('stake_sign')}) is not in the Page 2 or Page 3 beat."))
        if not (_mentions(beats[2], sign) or _mentions(beats[3], sign)):
            issues.append(("stake_felt", f"The stake sign ({plan.get('stake_sign')}) must get visibly worse in the Page 4 or Page 5 setback beat."))
    if request_for_family is not None:
        import json as _json
        fam = invented_family_mentions(_json.dumps(plan, ensure_ascii=False), request_for_family, already_told=page_one)
        if fam:
            issues.append(("invented_family", "The plan gives the child family the parent did not add (" + ", ".join(fam[:4])
                           + "). Replace them with a story character (a kindly keeper, a neighbour, a creature friend) or the child's own memory."))
    issues.extend(trope_issues(plan))
    offered = (get_state(request_for_family).get("plot_shape_options") or []) if request_for_family is not None else []
    if offered and str(plan.get("plot_shape") or "").strip() not in offered:
        issues.append(("plot_shape", f"plot_shape must be one of {', '.join(offered)}, and the beats must follow that shape."))
    delight = _key_words(plan.get("signature_delight"))
    if delight and sum(1 for b in beats[:6] if _mentions(b, delight)) < 2:
        issues.append(("signature_delight", f"The signature delight ({plan.get('signature_delight')}) should return in at least two beats, including Page 7."))
    return issues


def _age_stakes_line(age: int) -> str:
    if age <= 4:
        return "Stakes: one small, concrete, gentle worry (a lost toy, a sad friend). No danger."
    if age <= 6:
        return "Stakes: a clear, gentle problem with a visible consequence if unsolved. No real danger."
    if age <= 8:
        return "Stakes: a real problem with a clear cost if it fails and one moment where it looks like it might fail."
    return (
        "Stakes for an older child: a real worry with a concrete cost or time limit, one genuine setback where the "
        "child's first idea fails, and a solution that requires the child's own insight. Non-graphic and bedtime-safe."
    )


def build_plan_prompt(request: Any, title: str, page_one: str, moral_requested: bool, avoid_block: str, age: int) -> str:
    if _v8():
        return _v8().build_plan_prompt(request, title, page_one, moral_requested, avoid_block, age)
    theme = getattr(request, "customTheme", None) or getattr(request, "theme", "")
    moral = getattr(request, "moral", "")
    moral_line = (
        f"- Private moral target: {moral}. The child's decisive act must DEMONSTRATE it through action and consequence. "
        "The plan must never have any character name, explain, or state the moral as a lesson."
        if moral_requested else
        "- No moral was requested. Do not plan one."
    )
    return f"""You are the story editor for a seven-page children's bedtime story. Page 1 is already written and has
already been read aloud, so it is fixed. Plan Pages 2-7 so the finished story is excellent.
Return only JSON matching the schema. Write the plan in English even if the story language differs.

STORY FACTS:
- Title: {title}
- Child (protagonist): {getattr(request, 'childName', '')}
- Theme: {theme}
- Internal reading age: {age}
{moral_line}

PAGE 1 (FIXED):
{page_one}

PLANNING RULES:
- opening_question: the single question, wish or problem Page 1 raises, in one sentence.
- answer_to_opening_question: exactly how Page 7 answers it. Every question Page 1 raises must be answered
  (for example: who sent the letter, what hatches from the egg, why the song is lost).
- hidden_explanation: the true explanation behind any mystery on Page 1, decided now, consistent with Page 1.
  It must be REVEALED ALOUD in one of the beats (say it in that beat), never left only in these notes.
- {_age_stakes_line(age)}
- stakes: what is at risk. The listener must HEAR the stakes on the page by Page 3 (put them in the Page 2 or
  Page 3 beat), and the setback beat must make it look as if the bad outcome could really happen.
- beats: exactly six strings, one per page for Pages 2,3,4,5,6,7. Each 1-2 sentences describing what HAPPENS.
  Every page must move the story forward; no page may only repeat a search or re-explain the problem.
  Page 2 develops the hook. Pages 3-4 complicate it. Page 4 or 5 contains the setback.
  Page 6 is the climax and contains the child's decisive act. Page 7 is consequence, answered question,
  callback and a calm, settled bedtime landing. Page 7 must not need to fit a climax as well.
- setback: the moment the child's first approach fails or things get worse.
- childs_decisive_act: what the child THEMSELF does on Page 6 that causes the resolution. It must be the
  child's own idea using something established earlier. Never luck, an accident, an adult or helper solving it.
  {_decisive_act_cost_line(age)}
- callback_detail: one specific Page 1 detail that returns meaningfully on Page 7.
- final_image: the concrete, calm last image of the story.
- threads_to_close: every open thread that must be resolved by Page 7. Each must be answered in words the
  listener hears on the page, so put each answer into a specific beat.
- Introduce no new important character after Page 4. Keep the cast small.
- Keep Page 1 facts exactly; do not contradict them.
- NAMES: any new character or creature you name must NOT use a name from the avoid list below. Banned names
  are banned in the plan too; a plan that uses one is rejected.
- PLANT AND PAYOFF: the decisive act must use something specific planted on Page 2, 3 or 4 (an object, a habit,
  a clue, a skill). It must be clever: something only this child would think of. A helper or the creature could
  not simply have done it themselves.
- TITLE PROMISE: honour every word of the title (if the title says "grumpy", someone is truly grumpy and why is answered).
- THEME PROMISE: the theme "{theme}" must be literally present, not only a metaphor. A princess theme needs a real
  princess (or the child becoming one); dragons need a real dragon; space needs space. If Page 1 only hints at the
  theme, bring it in for real by Page 3 in a way that fits Page 1.
- BEDTIME LANDING: the final image is calm and settled, ideally the child at home, evening or night, with a quiet
  feeling of having made something right.

{(V5_PLAN_RULES + chr(10) + chr(10)) if prompts_v5_enabled() else ""}{plot_shape_block(get_state(request).get("plot_shape_options") or [])}{(TROPE_BANS + chr(10) + chr(10)) if prompts_v5_enabled() else ""}{pronoun_block(request)}{(comfort_theme_block(request) + chr(10) + chr(10)) if comfort_theme_block(request) else ""}SELF-CHECK BEFORE ANSWERING (fix the plan if any answer is "no"):
1. Is the stakes line heard on the page by Page 3, and does it feel at real risk at the setback?
2. Could any character other than the child have solved it just as easily? (Must be "no".)
3. Does every beat move the story forward, with the answer to every thread placed in a specific beat?
4. Is there any contradiction with Page 1 or inside the plan (e.g. a "new" thing that already exists, a name known before it is learned)?
5. Does the decisive act show the moral through action, without anyone stating it?
{avoid_block}
"""


def plan_thinking_budget() -> int:
    """Thinking tokens for the background plan call (0 disables). Env: BEDTIME_PLAN_THINKING_BUDGET."""
    import os
    try:
        return max(0, min(8192, int(os.getenv("BEDTIME_PLAN_THINKING_BUDGET", "2048"))))
    except Exception:
        return 2048


def _decisive_act_cost_line(age: int) -> str:
    if age >= 7:
        return ("For this age the decisive act must cost the child something real (giving up something they love, "
                "facing a fear, admitting a mistake) or take visible courage, so the moral lands without being stated.")
    return "Keep the decisive act simple, gentle and clearly the child's own."


def banned_names_in_text(text: Any, names: Iterable[str]) -> List[str]:
    """Avoided names used as names (whole word, capitalised as given) in text.

    Case-sensitive on purpose: "her voice was squeaky" must not match the
    banned name "Squeaky", and "a willow tree" must not match "Willow".
    """
    haystack = str(text or "")
    found = []
    for name in names:
        name = str(name or "").strip()
        # A name always starts with a capital letter; never treat ordinary words ("tiny") as names.
        if len(name) < 2 or not name[:1].isupper():
            continue
        if re.search(r"(?<![\w])" + re.escape(name) + r"(?![\w])", haystack):
            found.append(name)
    return found


def plan_text(plan: Any) -> str:
    try:
        import json as _json
        return _json.dumps(plan, ensure_ascii=False)
    except Exception:
        return str(plan)


def plan_is_valid(plan: Any) -> bool:
    if not isinstance(plan, dict):
        return False
    beats = plan.get("beats")
    if not isinstance(beats, list) or len(beats) < 6 or not all(str(b).strip() for b in beats[:6]):
        return False
    for key in ("opening_question", "answer_to_opening_question", "childs_decisive_act", "callback_detail", "final_image"):
        if not str(plan.get(key) or "").strip():
            return False
    return True


def clean_beats(beats: Iterable[Any]) -> List[str]:
    return [re.sub(r"^\s*page\s*\d+\s*[:.\-–]\s*", "", str(beat).strip(), flags=re.IGNORECASE) for beat in beats]


def plan_spine_block(plan: Optional[dict]) -> str:
    """Appended to the story spine: seen by every continuation page and by the Page 7 reviewer."""
    if not plan_is_valid(plan):
        return ""
    if _v8():
        return _v8().plan_spine_block(plan)
    beats = "\n".join(f"  - Page {index + 2}: {str(beat).strip()}" for index, beat in enumerate(plan["beats"][:6]))
    threads = "; ".join(str(t).strip() for t in (plan.get("threads_to_close") or []) if str(t).strip()) or "none listed"
    return f"""
LOCKED STORY PLAN — PRIVATE EDITORIAL NOTES (follow it; never quote these notes in the story):
- Opening question: {plan.get('opening_question')}
- It is answered on Page 7 like this: {plan.get('answer_to_opening_question')}
- Hidden explanation (stay consistent with it): {plan.get('hidden_explanation')}
- Stakes: {plan.get('stakes')}
- Setback: {plan.get('setback')}
- The child's decisive act (Page 6, the child's own idea): {plan.get('childs_decisive_act')}
- Callback detail for Page 7: {plan.get('callback_detail')}
- Final image: {plan.get('final_image')}
- Threads that must be closed by Page 7, each answered in words the listener hears: {threads}
- The stakes must be heard on the page by Page 3 and feel truly at risk at the setback.
- The hidden explanation must be revealed on the page, not left implied.
- Page beats:
{beats}
- The story is incomplete if the opening question is unanswered, the child's decisive act is replaced by luck, an accident or a helper, or any listed thread is left open.
"""


def plan_page_focus_block(plan: Optional[dict], next_page_number: int, batch_count: int) -> str:
    if not plan_is_valid(plan):
        return ""
    lines = []
    for page_number in range(next_page_number, next_page_number + max(batch_count, 1)):
        index = page_number - 2
        if 0 <= index < 6:
            lines.append(f"- Page {page_number} MUST deliver this beat: {str(plan['beats'][index]).strip()}")
    if not lines:
        return ""
    later = [
        f"Page {i + 2}" for i in range(6) if i + 2 >= next_page_number + max(batch_count, 1)
    ]
    tail = (
        f"- Do not jump ahead to the beats reserved for {', '.join(later)}."
        if later else
        ("- This is the final page: show the happy result, use the callback and land on the final image." if _v8() else
         "- This is the final page: deliver the planned answer, close every listed thread, use the callback and land on the final image.")
    )
    precedence = ("\n" + (_v8().plan_precedence() if _v8() else V5_PLAN_PRECEDENCE)) if prompts_v5_enabled() else ""
    return "THIS PAGE'S JOB FROM THE LOCKED PLAN:\n" + "\n".join(lines) + "\n" + tail + precedence + "\n"


def inject_before_output_format(prompt: str, block: str) -> str:
    if not block:
        return prompt
    marker = "OUTPUT FORMAT STRICT:"
    if marker in prompt:
        return prompt.replace(marker, block + "\n" + marker, 1)
    return prompt + "\n\n" + block


# ---------------------------------------------------------------------------
# Fix 2: quality score (score only).
# ---------------------------------------------------------------------------

SCORE_CRITERIA = [
    ("opening_promise_resolved", "Every question/wish/mystery raised on Page 1 is clearly answered by the end."),
    ("child_drives_climax", "The child's own idea or action causes the resolution; not luck, an accident or a helper."),
    ("stakes_and_tension", "There is a concrete, bedtime-safe stake shown on the page (something will be lost, missed, broken or spoiled, and someone will mind), a genuine setback where that loss nearly happens, and a moment of doubt. Do not reward danger or fear: this is a bedtime story, and frightening content should lower this score."),
    ("coherence", "No confusing contradictions, muddled objects or loose threads; every introduced element matters."),
    ("pacing", "Something NEW happens on every page and the listener always wants the next page. A page that mostly describes scenery, shows getting ready, or repeats the problem from the page before is a serious fault: any such page caps this score at 6, two or more at 5. The ending is not crammed."),
    ("moral_shown_not_told", "The moral (if any) is shown through choices and consequences, never stated or lectured."),
    ("age_fit_language", "Vocabulary and sentence craft match the listener's age, neither babyish nor too adult."),
    ("imagery_and_humour", "A distinct read-aloud voice (refrain, narrator personality or wit, by age), specific surprising images rather than stacked adjectives, and real laughs from character on several pages. Generic description with one mild funny moment scores 7 at most; worn-out tropes (fading/dimming stakes, sneeze/hiccup puffs, shimmering) lower it."),
    ("bedtime_landing", "The ending gives consequence, an earned callback and a calm, settled close."),
    ("originality", "Fresh premise and characters; nothing generic or interchangeable with another story."),
]

SCORE_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        **{key: {"type": "number"} for key, _ in SCORE_CRITERIA},
        "weakest_page": {"type": "integer"},
        "top_issues": {"type": "array", "items": {"type": "string"}},
    },
    "required": [*[key for key, _ in SCORE_CRITERIA], "weakest_page", "top_issues"],
}


def score_criteria() -> list:
    return _v8().score_criteria() if _v8() else SCORE_CRITERIA


def score_response_schema() -> dict:
    return _v8().score_schema() if _v8() else SCORE_RESPONSE_SCHEMA


def build_score_prompt(request: Any, title: str, pages: List[str], moral_requested: bool, age: int,
                       age_standard: str = "") -> str:
    theme = getattr(request, "customTheme", None) or getattr(request, "theme", "")
    moral = getattr(request, "moral", "") if moral_requested else "none requested (score moral_shown_not_told as 10)"
    criteria = "\n".join(f"- {key}: {desc}" for key, desc in score_criteria())
    story = "\n\n".join(f"Page {i + 1}: {page}" for i, page in enumerate(pages))
    kind = "PillowTales story (adventure, excitement and a little craziness are wanted; it does not need to be sleepy)" if _v8() else "bedtime story"
    return f"""You are a demanding children's book editor. Score this {kind} for a {age}-year-old listener.
Return only JSON matching the schema. Score each criterion 0-10 (one decimal allowed).

CALIBRATION:
- 10 = publishable picture-book quality with no weaknesses on that criterion.
- 9 = excellent, only a trivial nitpick.
- 7-8 = good but with a noticeable weakness a parent might feel.
- 5-6 = a clear flaw (e.g. an unanswered opening question, the problem solved by accident, a crammed ending).
- 0-4 = broken on that criterion.
Be strict and consistent. Do not reward length or pretty words. Judge only what is on the page.

STORY FACTS: title "{title}"; theme {theme}; moral {moral}.
{("AGE STANDARD (score age_fit_language against this; lower it for words or sentences above this age band):" + chr(10) + age_standard.strip() + chr(10)) if age_standard else ""}
CRITERIA:
{criteria}
- weakest_page: the page number (1-{len(pages)}) that most needs improvement.
- top_issues: 1-4 short, specific issues, most important first.

STORY:
{story}
"""


def summarise_score(result: Dict[str, Any]) -> Dict[str, Any]:
    scores: Dict[str, float] = {}
    for key, _ in score_criteria():
        try:
            scores[key] = max(0.0, min(10.0, float(result.get(key))))
        except Exception:
            continue
    overall = round(sum(scores.values()) / len(scores), 2) if scores else None
    return {
        "overall": overall,
        "criteria": scores,
        "weakest_page": result.get("weakest_page"),
        "top_issues": [str(i)[:200] for i in (result.get("top_issues") or [])][:4],
        "rubric_version": _v8().current_rubric() if _v8() else "20261112",
    }


# ---------------------------------------------------------------------------
# Page 1 name freshness. Page 1 is written for speed with no plan, and Gemini
# defaults to "Barnaby" even when told not to. Page 1 is not yet shown when
# this runs, so a whole-word swap to a fresh name is safe and instant.
# ---------------------------------------------------------------------------

FRESH_NAME_POOL = [
    "Quill", "Fennel", "Nutmeg", "Tansy", "Sorrel", "Juniper", "Tumble", "Pebblewick", "Marlo",
    "Clementine", "Hollis", "Wren", "Bellamy", "Ottoline", "Figgy", "Rosco", "Tibbet", "Mabel",
    "Ziggy", "Pernel", "Lark", "Dimble", "Saffron", "Brindle", "Orla", "Thistle", "Cosmo", "Nell",
]


def freshen_page_one_names(title: str, page_one: str, banned: Iterable[str], extra_avoid: Iterable[str] = ()) -> tuple:
    """Replace banned names in title/Page 1. Returns (title, page_one, {old: new})."""
    used = banned_names_in_text(f"{title}\n{page_one}", banned)
    if not used:
        return title, page_one, {}
    avoid = {_normalise_text(n) for n in [*banned, *extra_avoid]}
    present = set(re.findall(r"[A-Za-z]+", f"{title} {page_one}"))
    import random as _random
    pool = [n for n in FRESH_NAME_POOL if _normalise_text(n) not in avoid and n not in present]
    _random.shuffle(pool)
    mapping = {}
    for old in used:
        if not pool:
            break
        new = pool.pop()
        mapping[old] = new
        pattern = r"(?<![\w])" + re.escape(old) + r"(?![\w])"
        title = re.sub(pattern, new, title)
        page_one = re.sub(pattern, new, page_one)
    return title, page_one, mapping


def rename_names_in_plan(plan: Any, names: Iterable[str], extra_avoid: Iterable[str] = (), keep_text: str = "") -> tuple:
    """Swap banned names in a plan for fresh ones (whole word, every field). Returns (plan, {old: new})."""
    import json as _json
    import random as _random
    names = [n for n in names if n]
    if not names:
        return plan, {}
    text = _json.dumps(plan, ensure_ascii=False)
    avoid = {_normalise_text(n) for n in [*names, *extra_avoid]}
    present = set(re.findall(r"[A-Za-z]+", text + " " + keep_text))
    pool = [n for n in FRESH_NAME_POOL if _normalise_text(n) not in avoid and n not in present]
    _random.shuffle(pool)
    mapping: Dict[str, str] = {}
    for old in names:
        if not pool:
            break
        mapping[old] = pool.pop()
        text = re.sub(r"(?<![\w])" + re.escape(old) + r"(?![\w])", mapping[old], text)
    try:
        return _json.loads(text), mapping
    except Exception:
        return plan, {}


def freshen_continuation_names(pages: List[str], banned: Iterable[str], state: Dict[str, Any],
                               keep_text: str = "", extra_avoid: Iterable[str] = ()) -> tuple:
    """Rename banned names newly introduced on Pages 2+, consistently across pages.

    keep_text (Page 1 and the plan) holds names that are already part of the
    story; those are never renamed. Returns (pages, new_mapping_entries).
    """
    mapping: Dict[str, str] = state.setdefault("continuation_name_map", {})
    banned_list = [n for n in banned if not banned_names_in_text(keep_text, [n])]
    found = banned_names_in_text("\n".join(pages), banned_list)
    added = {}
    if found:
        avoid = {_normalise_text(n) for n in [*banned, *extra_avoid, *mapping.values()]}
        present = set(re.findall(r"[A-Za-z]+", keep_text + " " + " ".join(pages)))
        import random as _random
        pool = [n for n in FRESH_NAME_POOL if _normalise_text(n) not in avoid and n not in present]
        _random.shuffle(pool)
        for old in found:
            if old not in mapping and pool:
                mapping[old] = pool.pop()
                added[old] = mapping[old]
    if not mapping:
        return pages, added
    out = []
    for page in pages:
        for old, new in mapping.items():
            page = re.sub(r"(?<![\w])" + re.escape(old) + r"(?![\w])", new, page)
        out.append(page)
    return out, added


# ===========================================================================
# v5 (2026-11-10): de-duplicated, contradiction-free continuation prompt and
# a plan checker. Everything here is behind switches:
#   BEDTIME_PROMPTS_V5=0       -> continuation prompts revert to v4 exactly
#   BEDTIME_PLAN_CHECK_ENABLED=0 -> no plan check / revision
# ===========================================================================

V5_BUILD = "bedtime_prompts_v5=20261110 plan_check=20261110"


def _v8():
    """The v8 module when BEDTIME_V8 is on, else None (imported lazily: story_v8 imports this module)."""
    from app.services import story_v8 as _V8
    return _V8 if _V8.v8_enabled() else None


def _env_on(name: str, default: str = "1") -> bool:
    import os
    return os.getenv(name, default).strip().lower() not in {"0", "false", "no", "off"}


# 24 Nov 2026 (owner): "v8e needs to be on. Old versions cannot be used." Stories for Emily aged 8 were being written
# with the old v7b rules and Flash by a backend that did not have the Render settings. Bedtime is now LOCKED to the
# signed-off version: these settings can no longer switch any part of it off, and a backend with no settings at all
# still runs it. Only the offline tests may unlock the old paths (the test harness sets this; Render cannot).
BEDTIME_LOCKED_SWITCHES = (
    "BEDTIME_V8", "BEDTIME_V8D", "BEDTIME_V8E", "BEDTIME_V8F", "BEDTIME_PROMPTS_V5", "BEDTIME_PLAN_CHECK_ENABLED",
    "BEDTIME_DRAFT_REVISE", "BEDTIME_STORY_PLAN_ENABLED", "BEDTIME_STORY_SCORE_ENABLED",
)
BEDTIME_LOCK_BUILD = "bedtime_locked=20261124"
BEDTIME_DEFAULT_DRAFT_MODEL = "gemini-3.1-pro-preview"  # what production uses for Pages 3-7 (since 12 Nov)
_ALLOW_OLD_VERSIONS = False  # offline tests only


def bedtime_locked() -> bool:
    return not _ALLOW_OLD_VERSIONS


def bedtime_switch_on(name: str, default: str = "1") -> bool:
    """A Bedtime version/quality switch: always on when locked; only the offline tests can turn it off."""
    return True if bedtime_locked() else _env_on(name, default)


def ignored_bedtime_switches() -> list:
    """Settings someone set to off that the lock now ignores (reported loudly at startup)."""
    import os
    return [n for n in BEDTIME_LOCKED_SWITCHES
            if os.getenv(n) is not None and os.getenv(n, "").strip().lower() in {"0", "false", "no", "off"}]


def prompts_v5_enabled() -> bool:
    return bedtime_switch_on("BEDTIME_PROMPTS_V5")


def plan_check_enabled() -> bool:
    return bedtime_switch_on("BEDTIME_PLAN_CHECK_ENABLED")


def v5_age_block(age: int) -> str:
    if age <= 5:
        level = (
            "- Use clear early-childhood bedtime language. Most sentences should be 5-10 words.\n"
            "- One place at a time, no more than one helper, and obvious cause and effect.\n"
            "- Concrete everyday words; no layered clues, abstract feelings or poetic description."
        )
    elif age == 6:
        level = (
            "- Use simple, lively sentences of about 6-12 words with the occasional fun new word.\n"
            "- Keep one clear thread and make each cause and effect easy to follow."
        )
    elif age <= 8:
        level = (
            "- Use confident child-friendly adventure language. Most sentences should be 8-14 words.\n"
            "- Keep to the existing cast and one main thread; do not pile up new names, objects, places or rules.\n"
            "- No adult, poetic, cinematic or fantasy-novel prose, and no advanced words unless truly age-suitable. If a sentence sounds impressive, simplify it."
        )
    else:
        level = (
            "- Use richer but bedtime-safe language with varied sentences. Inference, a real dilemma and gentle wit are welcome.\n"
            "- Keep one main thread. Avoid dense world-building or adult literary prose."
        )
    return (
        f"AGE CALIBRATION FOR PAGES 2-7 (internal reading age {age}; never state the number in the story):\n" + level
    )


def v5_craft_block(moral_requested: bool, moral: Any) -> str:
    moral_rule = (
        f"- Requested moral: {moral}. It is private design metadata. Never use the moral word in the title or prose, and never name, "
        "define, paraphrase, interpret or explain it in dialogue, narration, thought or the ending. Build it into a concrete temptation, "
        "one meaningful choice and its natural consequence, shown by Pages 4-6. MORAL REMOVAL TEST: with all commentary removed, "
        "the actions and consequences alone must make the idea inferable. Once they do, move on."
        if moral_requested else
        "- No moral was requested. Do not invent or force a lesson."
    )
    return f"""STORY CRAFT — EACH RULE STATED ONCE:
Voice
- Write like an experienced, warm, witty children's author reading aloud at bedtime: original, never imitating a named author, never sounding generated.
- Make the prose specific to this story. One unusual story-only detail beats several generic glowing, sparkling or magical descriptions. Use at most one memorable comparison per page, and sensory detail sparingly and concretely.
- Include at least one line, comic beat, behaviour or image across the story that only this story could have and a child might repeat tomorrow.
- Avoid stock storybook reactions and phrases: tummy flutters or flip-flops, widened or sparkling eyes, warmth in the chest, gasps, sinking hearts, slumped shoulders, "her eyes twinkled", "This was definitely...", "With a determined breath...", "she realised that...". Show feelings through what characters do, say, choose or avoid.
- Avoid overusing: tiny, little, small, soft, gentle, golden, silver, shimmering, glowing, sparkling, whispering, moonlit, sleepy, softly, slowly. Never describe the child as little, small, tiny or young (no "little hands", "little girl", "young explorer").

Characters and dialogue
- Give characters personality through what they say, notice, misunderstand, attempt and choose. Let the protagonist hesitate, guess wrongly or make a harmless mistake when it strengthens the eventual solution.
- Prefer short dialogue, action and funny behaviour over narrator explanation. Dialogue must sound spoken and must change something: a decision, clue, disagreement, plan or relationship. Never use it only to explain the plot.
- A quoted line and its attribution are one beat: write "Where is it?" she wondered. Never start a new paragraph with a short speech tag or reaction that belongs to the line before.
- FAMILY: Only family the parent added may appear: never invent the child's mum, dad, grandparents, brothers, sisters, aunts, uncles or cousins, and never say one is away, missing or has died (not every child has them). For warmth, wisdom or a promise, use a story character instead (a kindly keeper, a neighbour, a creature friend), the child's own memory or habit, or a favourite toy.
- Introduce the child clearly by name, then prefer natural pronouns. Bring the name back after a change of focus or when pronouns could be unclear. Avoid several sentences in a row that start with the same name or pronoun.
- Nobody knows a new character's name until it is given on the page (they say it, someone introduces them, or it is written somewhere). Until then, call them by what they look like.

Story
- The theme is a real promise: its central subject must affect the plot and interact with the child, early enough to matter, not sit in the background or arrive only at the end.
- By the end of Page 2 the listener knows what the child wants or must solve. The central conflict is visible by Page 3, and Pages 4 and 5 deepen that same conflict rather than replacing it.
- The world must not hand the child every clue. The child works out at least one important connection, makes the meaningful choices and causes the solution. Helpers may offer information or opportunities and may make funny mistakes, but they never solve it, and no adult, magic object, gift or coincidence fixes it for the child.
- Every conspicuous setup (object, smell, phrase, rule, promise, joke, mystery) must pay off later or not be emphasised. Bring an earlier detail back when it becomes useful or meaningful.
- Use magic where it matters across the story. This page does not need a new magical element: a quiet choice, conversation, failed idea or funny moment can carry a scene. Harmless silliness is welcome when it grows from character.
- Keep the seven-page structure invisible: no narrator commentary or transition phrases that announce what a page is for.

Stakes — bedtime-safe is not stake-free
- Bedtime-safe means no fear, injury, cruelty or danger and no unresolved cliffhanger. It does NOT mean nothing is at risk.
- Make the stakes concrete and visible on the page: show what will be lost, missed, broken, spoiled or left behind, and who will be sad, if the child fails. Let one moment make that loss look likely before the child's decisive act.

Moral
{moral_rule}

Read-aloud rhythm
- Write for the ear. Vary sentence length and shape within the age level: mix short action or dialogue lines with occasional longer flowing ones, avoid runs of sentences with the same pattern or opening, and use punctuation as breathing guidance.
- Paragraphs follow real story beats and need not be equal. Keep refrains or comic repetition only when the return does new work.
- Before returning a page, read it silently as spoken prose and fix anything mechanical, rushed or awkward without adding filler.

Plain prose
- Story text is plain prose only: no Markdown, asterisks, underscores, headings, bullets or backticks. Show emphasis through wording and rhythm.
- Never state the child's numerical age.
"""


# ---- Momentum (11 Nov 2026): "a bit boring ... over describing and nothing seems to happen" ----
MOMENTUM_BLOCK = """MOMENTUM (the parent's main complaint is pages where nothing happens):
- Every page has at least one NEW event the listener did not know before: an action, a discovery, a surprise, a choice
  or a consequence. A page that only describes, gets ready, waits or repeats the problem is not allowed.
- At most two sentences of pure scenery or description per page; every other sentence moves the story (action,
  short dialogue, a decision, a result).
- Never restate what the listener already knows (the problem, the stakes, what failed last page). Mention the stake
  sign in one short clause at most ("the lamp flickered lower"), then move on.
- Get going fast: the first two sentences of each page already move the story.
- Page 2 opens with something happening in its FIRST sentence. It never starts with getting ready, packing, walking
  over, or repeating what Page 1 already told the listener.
- Page 4 and Page 5 must be DIFFERENT events: Page 4 = the first try fails in a new way; Page 5 = a new surprise, a
  second obstacle or a discovery that points to the answer. Never two pages of being stuck."""

_COMFORT_WORDS = (r"pain|painful|hurt|hurts|hurting|ache|aches|achy|tummy|stomach|sick|ill|poorly|unwell|cough|fever|"
                  r"doctor|hospital|nurse|medicine|operation|injection|jab|vaccin\w*|dentist|plaster|stitches|"
                  r"scared|afraid|frightened|fear|fears|nightmare|nightmares|bad dreams?|worried|worry|worries|nervous|"
                  r"anxious|lonely|sad|crying|monster under|the dark|new school|first day|moving house|new baby|"
                  r"divorce|bedwetting|wet the bed|grief|passed away|died")


def comfort_theme(request: Any) -> bool:
    """The parent's own theme or moral is about something the child may really be going through."""
    typed = " ".join(str(getattr(request, f, "") or "") for f in ("customTheme", "customMoral")).lower()
    return bool(typed.strip()) and bool(re.search(rf"\b(?:{_COMFORT_WORDS})\b", typed))


def comfort_theme_block(request: Any) -> str:
    if not prompts_v5_enabled() or not comfort_theme(request):
        return ""
    theme = getattr(request, "customTheme", None) or getattr(request, "customMoral", "")
    return f"""COMFORT THEME — the parent asked for a story about something the child may really be going through ("{theme}").
- Treat it gently. Name the feeling once, in soft simple words ("a wobbly, achy tummy"). Never describe pain, illness
  or fear in vivid physical detail: no cramps, groans, doubling over, sharp, throbbing, crying out, blood or needles.
- The child is never left alone in distress; someone kind is near, and it starts getting better early.
- The magic or adventure is a gentle, playful way of understanding the feeling, not a scary version of it.
- End with the child feeling safe, cared for and soothed, ready for sleep."""



# ===========================================================================
# Story craft v7 (12 Nov 2026): plot-shape rotation, worn-out trope bans, voice by age, real laughs.
# From the overall review: one plot shape told many times (fading light -> failed try -> give up a treasure
# -> glow returns), no narrator voice, explaining dialogue, few laughs.
# ===========================================================================
PLOT_SHAPES = [
    # key, min_age, max_age, description
    ("escalating_tries", 3, 12, "THREE ESCALATING TRIES: the child tries three different ideas, each bigger and funnier than the last; the third works because of what the first two taught."),
    ("cumulative_tale", 3, 6, "CUMULATIVE TALE: each page adds one more friend or thing to a growing line or pile, with a repeated refrain; the smallest addition finally makes it work (or tips it over, then fixes it)."),
    ("journey_home", 3, 9, "JOURNEY HOME: the child helps someone small get home through three different places, each with its own little problem."),
    ("grumpy_won_over", 4, 12, "GRUMPY WON OVER: a grumpy character refuses to help or join in; the comedy is in the grumpiness; the child wins them over with an unexpected, clever kindness."),
    ("helper_makes_worse", 4, 12, "THE HELPER WHO MAKES IT WORSE: an over-eager helper keeps making things funnier and worse; the child finally turns the helper's odd habit into the answer."),
    ("too_big_too_small", 3, 8, "WRONG SIZE: something is far too big or too small for where it must go; funny attempts to fix the size; the answer is finding where it truly fits."),
    ("misunderstanding", 5, 12, "MISUNDERSTANDING: everyone has got the wrong idea about something; the comic confusion grows until the child works out what was really meant."),
    ("clue_trail", 6, 12, "CLUE TRAIL: a gentle mystery with three clues found in three places; the child puts them together, and the answer is a surprise that was fair all along."),
    ("funny_rule", 6, 12, "THE FUNNY RULE: this world has one odd rule; the child must solve the problem without breaking it, or discovers why the rule exists and uses it."),
    ("bargain", 7, 12, "THE BARGAIN: someone will only help in exchange for something strange; the child must work out what they really want, which is not what they first asked for."),
    ("swap", 6, 12, "THE SWAP: the child and a creature (or two characters) swap places or jobs for one evening; each discovers why the other's job is harder, or better, than it looked."),
    ("show_goes_wrong", 5, 12, "THE SHOW GOES WRONG: something must be ready for a big event; it goes comically wrong in steps; the imperfect version the child improvises turns out better."),
]
_PLOT_SHAPE_TEXT = {key: desc for key, _a, _b, desc in PLOT_SHAPES}


def choose_plot_shapes(age: int, recent: Iterable[str] = (), count: int = 3) -> List[str]:
    """Three shapes for this age that the child has not heard recently (oldest-used first, then random)."""
    import random as _random
    fit = [key for key, lo, hi, _d in PLOT_SHAPES if lo <= int(age or 0) <= hi]
    recent = [r for r in (recent or []) if r]
    fresh = [k for k in fit if k not in recent]
    _random.shuffle(fresh)
    stale = sorted([k for k in fit if k in recent], key=lambda k: -recent.index(k))  # used longest ago first
    return (fresh + stale)[:count]


def plot_shape_block(options: List[str]) -> str:
    if not options or not prompts_v5_enabled():
        return ""
    lines = "\n".join(f"  - {key}: {_PLOT_SHAPE_TEXT[key]}" for key in options if key in _PLOT_SHAPE_TEXT)
    return f"""PLOT SHAPE (choose ONE that fits Page 1 best, set plot_shape to its key, and build all six beats on it):
{lines}
  Do not fall back on the usual shape (something fading -> first try fails -> child gives up a treasure -> it glows again).
"""


TROPE_BANS = """WORN-OUT TROPES (never use these; they are in too many recent stories):
- Stakes shown as a light, glow or colour fading, dimming or turning grey, or an egg or creature growing cold.
- A running joke of a creature that sneezes, hiccups or burps puffs, bubbles, sparks or steam.
- A note, scroll, inscription, carved message or book page that tells the child the answer or the lesson.
- The child giving up or handing over a treasured, favourite or prized possession (a blanket, a mitten, a collection)
  as the climax, for ANY moral. Find a cleverer act: an idea, a skill, a trick, teamwork, a turn, half of something ordinary.
- Overused words: shimmering, shimmer, glimmer, whispering (as description), iridescent, velvety, twinkling, sparkly."""


def voice_block(request: Any) -> str:
    """How the story should SOUND, by age (v5 only)."""
    if not prompts_v5_enabled():
        return ""
    age = int(getattr(request, "age", 0) or 0)
    if age < 3:
        return ""
    if age <= 5:
        style = ("- Give the story a REFRAIN: one short, rhythmic line (or a sound) that returns at least three times,\n"
                 "  changing a little each time, so the child can join in. Use patterns of three.\n"
                 "- Short, bouncy sentences with sounds to say aloud; one longer sentence now and then for rhythm.")
    elif age <= 8:
        style = ("- A narrator with a warm, playful personality who may speak to the listener once or twice\n"
                 "  (\"Now, you might think that was the end of it. It was not.\").\n"
                 "- Comic timing: a longer build-up, then a very short punchline sentence.\n"
                 "- One character has a catchphrase that returns.")
    else:
        style = ("- A witty narrator voice: dry humour, surprising specific details, and lines a child repeats at breakfast.\n"
                 "- Dialogue that crackles: characters tease, argue and joke; each sounds different.\n"
                 "- One running gag that pays off at the end.")
    return f"""VOICE (how it sounds when read aloud):
{style}
- Dialogue shows who someone is and is funny or surprising; never use dialogue to explain the plot or the rules.
- One surprising, specific detail beats three adjectives. No more than two adjectives on any noun.
- A real laugh, from character, on most pages: a habit, a misunderstanding, a comic contrast, a ridiculous detail."""


def story_craft_v7(request: Any) -> str:
    if not prompts_v5_enabled():
        return ""
    return "\n" + TROPE_BANS + "\n\n" + voice_block(request) + "\n"


_FADING_STAKE = re.compile(r"\b(fad\w*|dim\w*|grey|gray|greyer|duller|dull|flicker\w*|grow\w* cold|cold\w*|cool\w*|go(?:es)? out|lose\w* (?:its|their) (?:light|glow|colou?r))\b", re.IGNORECASE)
_TREASURE_ACT = re.compile(r"\b(treasured|prized|precious|cherished|beloved \w+ (?:collection|blanket|toy|mitten|scarf|shell|stone)|gives? up|gave up|giving up|sacrific\w*|parts? with|hands? over (?:her|his|their) own)\b", re.IGNORECASE)
_PUFF_DELIGHT = re.compile(r"\b(sneez\w*|hiccup\w*|burp\w*)\b", re.IGNORECASE)


def trope_issues(plan: Any) -> List[tuple]:
    if not isinstance(plan, dict) or not prompts_v5_enabled():
        return []
    issues: List[tuple] = []
    if _FADING_STAKE.search(str(plan.get("stake_sign") or "")):
        issues.append(("worn_trope", f"The stake sign ({plan.get('stake_sign')}) is the worn-out fading/dimming/going-cold sign. "
                                     "Choose a fresher visible sign of the loss (a queue getting longer, a clock striking, guests leaving, a door closing, a creature packing its bag)."))
    if _TREASURE_ACT.search(str(plan.get("childs_decisive_act") or "")):
        issues.append(("worn_trope", f"The decisive act ({str(plan.get('childs_decisive_act'))[:120]}) is the worn-out 'child gives up a treasured "
                                     "possession' climax. Make it a clever idea, skill, trick or teamwork that uses what was planted."))
    if _PUFF_DELIGHT.search(str(plan.get("signature_delight") or "")):
        issues.append(("worn_trope", f"The signature delight ({plan.get('signature_delight')}) is the worn-out sneeze/hiccup/burp joke. "
                                     "Give it a character-based joke instead (a habit, a catchphrase, a funny misunderstanding)."))
    return issues


# ---- Pronouns from the gender chosen in the app (12 Nov 2026) ----
_BOY = {"boy", "male", "m", "he", "him", "son", "masculine"}
_GIRL = {"girl", "female", "f", "she", "her", "daughter", "feminine"}


def child_pronouns(request: Any) -> Optional[tuple]:
    """(subject, object, possessive) for the child, or None when neutral / not set (then pronouns follow the name)."""
    g = re.sub(r"[^a-z]", "", str(getattr(request, "gender", "") or "").lower())
    if g in _BOY:
        return ("he", "him", "his")
    if g in _GIRL:
        return ("she", "her", "her")
    return None


def pronoun_block(request: Any) -> str:
    """Pronouns only: the chosen gender never changes the kind of story."""
    if not prompts_v5_enabled():
        return ""
    p = child_pronouns(request)
    if not p:
        return ""
    name = str(getattr(request, "childName", "") or "the child")
    return (f"PRONOUNS: {name} is a {'boy' if p[0] == 'he' else 'girl'}; always use {p[0]}/{p[1]}/{p[2]} for {name}. "
            "This is only about pronouns: it must not change the kind of story, its interests or its tone.\n")


def extra_page_rules(request: Any) -> str:
    """Momentum (always, v5) plus the comfort-theme block when it applies."""
    if not prompts_v5_enabled():
        return ""
    comfort = comfort_theme_block(request)
    return ("\n" + pronoun_block(request) + MOMENTUM_BLOCK + "\n" + story_craft_v7(request)
            + ("\n" + comfort if comfort else "") + "\n")


def v5_continuation_job(remaining_page_count: int, next_page_number: int, final_page_number: int) -> str:
    pages_word = "page" if remaining_page_count == 1 else "pages"
    return f"""CONTINUATION JOB:
- Write exactly {remaining_page_count} new {pages_word}: Page {next_page_number} through Page {final_page_number}.
- Continue from the latest existing page. Do not recap or contradict it.
- Keep one main story idea visible. Something must change on every page (see FORWARD PROGRESSION); pages must not only search, wait, look around or explain.
- Compare the last two existing pages before writing. If they used the same kind of scene, this page must use a different kind.
- Every page includes something a child can picture or remember.
- Pages before the resolution end with a small reason to keep listening: a clue, choice, funny complication or clear next step, never a frightening cliffhanger.
- Where it fits, include a warm funny or surprising moment that changes what happens next.
"""


V5_PAGE5_OLD = "- Success should briefly feel uncertain, but never frightening."
V5_PAGE5_NEW = (
    "- Success must look genuinely in doubt: the concrete loss from the stakes nearly happens. Keep it bedtime-safe "
    "(no fear, injury or danger), but do not soften the loss itself."
)


def v5_page_role(page_role: str) -> str:
    return page_role.replace(V5_PAGE5_OLD, V5_PAGE5_NEW)


V5_PLAN_PRECEDENCE = (
    "- If this beat conflicts with the page role or ending rules (Page 6: the child's own act resolves it; "
    "Page 7: aftermath and settling only, nothing new happens), follow the page role and adjust the beat."
)

V5_PLAN_RULES = """- PAGE 6 COMPLETES THE SOLUTION: the child's decisive act on Page 6 must itself cause the outcome. Helpers may assist,
  but no adult, royal, parent, wizard, creature or magic may heal, fix, rescue, decide or finish it for the child.
- PAGE 7 IS AFTERMATH ONLY: the visible result, the callback and calm settling. No character arrives, and nothing is
  rescued, healed, repaired, revealed, travelled to or decided on Page 7.
- VISIBLE STAKES: name one visible sign of the possible loss that the listener sees on the page by Page 3 and that gets
  worse at the setback (for example: the market stays dark and the cocoa goes cold; the egg grows cooler each hour).
- ANSWER EVERYTHING BY PAGE 6: put the hidden explanation and the answer to every thread into the text of a specific
  Page 2-6 beat. Page 7 may show results but must not explain anything new.
- FRESH IMAGES: avoid overused motifs such as whispering woods, sparkly feathers, glowing moss and "a shimmer of magic".
- solution_key: the ONE specific object, habit, clue or skill the child uses on Page 6 to solve it. Show it in the Page 2 or
  Page 3 beat in a memorable way (the listener should be able to say "the hairbrush!" before the climax), and set
  solution_planted_page to that page number. Never let it appear for the first time on Page 5 or 6.
- stake_for_child: what the child THEMSELF will miss, lose or let down if this fails, in words a child feels (a friend
  left waiting in the cold, a promise broken, a party that will not happen, a creature that cannot get home). Not an
  abstract or far-away loss such as "the kingdom's magic fades".
- stake_sign: the visible sign of that loss coming closer (the lantern dims, the egg grows colder, the music slows).
  Show it in the Page 2 or 3 beat and make it visibly worse in the setback beat.
- FAMILY: Only family the parent added may appear: never invent the child's mum, dad, grandparents, brothers, sisters, aunts, uncles or cousins, and never say one is away, missing or has died (not every child has them). For warmth, wisdom or a promise, use a story character instead (a kindly keeper, a neighbour, a creature friend), the child's own memory or habit, or a favourite toy. This applies to every field, including stake_for_child.
- signature_delight: one funny or wonderful thing a child will want to hear again tomorrow night (a creature's odd habit,
  a silly sound, a running joke). Use it in at least two beats, and let it return on Page 7.
- Make the listener desperate to know what happens next on every page: end each beat with a question, a surprise or a
  choice, never a summary.
- NOTHING NEW AT THE CLIMAX: everything the child uses on Page 6 (an object, a place, a helper, an ability) must
  already be on the page in an earlier beat. No chute, door or tool appears for the first time when it is needed.
- child_flaw: a small, funny, believable flaw of the child (rushes, wants to win, shows off, is too shy to ask,
  over-plans) that causes the first try to fail and that the child gets past by Page 6.
- comic_trait: one side character's strong comic trait (a grumpy dragon who insists he is never grumpy, a snail who
  narrates his own speed) that creates funny moments on several pages.
- EVERY BEAT IS A NEW EVENT: start each beat with what HAPPENS (an action, a discovery, a surprise, a choice, a
  consequence) that changes the situation. No beat may only describe a place, show getting ready, or repeat the
  problem. The stake sign may appear in a short clause, never as the beat itself. The Page 4 and Page 5 beats must be
  different events (Page 4: the first try fails in a new way; Page 5: a new surprise, second obstacle or discovery). No sequel hook on Page 7, but a warm ending that makes the child want this story again."""


PLAN_CHECK_KEYS = [
    ("stakes_visible_by_page3", True, "A concrete, visible sign of what will be lost appears in the Page 2 or Page 3 beat and gets worse at the setback."),
    ("child_causes_solution", True, "The Page 6 beat shows the child's own act causing the outcome; no adult, royal, helper, creature, magic, luck or coincidence heals, fixes, rescues or finishes it."),
    ("page7_aftermath_only", True, "The Page 7 beat contains only the result, callback and settling: no arrival, rescue, healing, repair, reveal, journey or decision."),
    ("threads_answered_by_page6", True, "The hidden explanation and every item in threads_to_close is actually answered inside a specific Page 2-6 beat (check the beat text itself, not the thread list); nothing is left to be explained on Page 7."),
    ("payoff_planted_early", True, "The decisive act uses an object, habit, clue or skill planted in the Page 2, 3 or 4 beat."),
    ("no_contradictions", True, "Nothing contradicts Page 1 or another part of the plan, and no name or fact is known before it is learned."),
    ("theme_literal", True, "The chosen theme's central subject is literally present and matters to the plot."),
    ("bedtime_landing", False, "The final image is calm and settled, ideally at home in the evening or at night."),
    ("follows_plot_shape", True, "The six beats clearly follow the plot_shape named in the plan (its description is given below), not the usual 'something fades, first try fails, child gives up a treasure' shape."),
    ("nothing_new_at_climax", True, "Everything the child uses or needs on Page 6 (objects, places, helpers, abilities) already appears in an earlier beat or on Page 1; nothing appears for the first time at the climax."),
    ("every_beat_is_an_event", True, "Every one of the six beats is a new event that changes the situation (not description, getting ready or a repeat of the problem), and the Page 4 and Page 5 beats are different events."),
    ("stake_felt_by_child", True, "stake_for_child is something the child personally feels (a friend let down, a promise broken, something they will miss), not an abstract or far-away loss, and the beats show it rather than only say it."),
    ("signature_delight", False, "signature_delight is genuinely funny or wonderful and returns in at least two beats."),
]

PLAN_CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        **{key: {"type": "boolean"} for key, _, _ in PLAN_CHECK_KEYS},
        "issues": {"type": "array", "items": {"type": "string"}},
    },
    "required": [*[key for key, _, _ in PLAN_CHECK_KEYS], "issues"],
}


def plan_check_keys() -> list:
    return _v8().plan_check_keys() if _v8() else PLAN_CHECK_KEYS


def plan_check_schema() -> dict:
    return _v8().plan_check_schema() if _v8() else PLAN_CHECK_SCHEMA


def build_plan_check_prompt(request: Any, page_one: str, plan: dict, age: int) -> str:
    if _v8():
        return _v8().build_plan_check_prompt(request, page_one, plan, age)
    theme = getattr(request, "customTheme", None) or getattr(request, "theme", "")
    checks = "\n".join(f"- {key}: {desc}" for key, _, desc in PLAN_CHECK_KEYS)
    return f"""You are a strict children's book editor checking a story plan before any page is written.
Return only JSON matching the schema. Answer false whenever you are in doubt. For every false answer, add one short,
specific issue that says exactly what to change.

STORY FACTS: theme "{theme}"; listener age {age}.

PAGE 1 (FIXED):
{page_one}

PLAN:
{plan_text(plan)}

CHECKS:
{checks}
{("PLOT SHAPE OF THIS PLAN: " + str(plan.get("plot_shape")) + " - " + _PLOT_SHAPE_TEXT[str(plan.get("plot_shape"))]) if isinstance(plan, dict) and str(plan.get("plot_shape")) in _PLOT_SHAPE_TEXT else ""}
"""


def evaluate_plan_check(result: Any) -> Dict[str, Any]:
    result = result if isinstance(result, dict) else {}
    keys = plan_check_keys()
    failed_critical = [key for key, critical, _ in keys if critical and result.get(key) is not True]
    failed_other = [key for key, critical, _ in keys if not critical and result.get(key) is not True]
    return {
        "passed": not failed_critical,
        "failed_critical": failed_critical,
        "failed_other": failed_other,
        "issues": [str(i)[:240] for i in (result.get("issues") or [])][:6],
    }


def build_plan_revision_prompt(original_prompt: str, plan: dict, check: Dict[str, Any],
                               locked_first_beat: Optional[str] = None) -> str:
    descriptions = {key: desc for key, _, desc in plan_check_keys()}
    problems = [f"- {key}: {descriptions[key]}" for key in check["failed_critical"] + check["failed_other"] if key in descriptions]
    problems += [f"- {issue}" for issue in check["issues"]]
    return (
        original_prompt
        + "\nREVISE THIS PLAN. It failed the editor's checks. Keep everything that works and Page 1 exactly; fix ONLY these problems:\n"
        + "\n".join(problems)
        + "\n\nPLAN TO REVISE:\n" + plan_text(plan) + "\n"
        + (("PAGE 2 IS ALREADY BEING WRITTEN from the first beat, so keep that beat exactly as it is and make every fix in the later beats:\n- "
            + str(locked_first_beat) + "\n") if locked_first_beat else "")
    )


# ===========================================================================
# Model routing (2026-11-10). Every Gemini call is labelled with a role, so
# each role can use its own model, set in Render's environment:
#   GEMINI_PAGES_MODEL    Pages 2+ of every story type (Bedtime, Story Worlds, ...)
#   GEMINI_PAGE1_MODEL    Page 1 (leave unset to keep the fast default)
#   GEMINI_PLANNER_MODEL  plan, plan check, Page 7 review, quality score
#   GEMINI_PAGES_THINKING_BUDGET  thinking tokens for Pages 2+ (default 0;
#                                 -1 = the model's own default)
# Unset -> GEMINI_MODEL, exactly as before. A role model that errors falls
# back to GEMINI_MODEL automatically.
# ===========================================================================
import contextvars as _contextvars

GEN_CTX: "_contextvars.ContextVar" = _contextvars.ContextVar("pillowtales_gen_ctx", default=None)

# 1 Dec 2026: on a slow Gemini evening Page 2 timed out five times on 3.8 Flash and the story stopped after Page 1
# ("Emily and the Midnight Crust"). Bedtime now retries a slow call on a backup model. While this is set, every
# Gemini call in the current task uses this model first. Only Bedtime code sets it.
SLOW_BACKUP_MODEL_CTX: "_contextvars.ContextVar" = _contextvars.ContextVar("pillowtales_slow_backup", default=None)
BEDTIME_SLOW_RETRY_TIMEOUT_SECONDS = 25.0   # a background page retry on the backup model (the child is still reading)
BEDTIME_LAST_CHANCE_TIMEOUT_SECONDS = 60.0  # one last try before a story would be left unfinished
BEDTIME_PAGE1_BACKUP_TIMEOUT_SECONDS = 15.0  # Page 1 on the backup model before the emergency page


def slow_backup_model() -> str:
    import os
    return os.getenv("GEMINI_SLOW_BACKUP_MODEL", "").strip() or "gemini-3.6-flash"


# 1 Dec 2026 (evening): "Emily and the Pillow Harbour" - the plan timed out twice on the slow model and the story ran
# with no plan (sleepy ending), and Page 2 lost 12 s on the slow model after Page 1 had already needed the backup.
# Once one Bedtime call in a story times out, the rest of that story's planner and page calls start on the backup.
# (The Pages 3-7 draft model is left alone.)
PLAN_BACKUP_TIMEOUT_SECONDS = 20.0  # the plan on the backup model (no thinking)


# 2 Dec 2026: since the evening of 1 Dec the main model's thinking plan has timed out on EVERY story, so each story
# lost 20 s and then planned on the backup with no thinking (flat payoffs, titles that don't match, odd names). A
# timeout now marks the next 30 minutes as slow for every Bedtime story on this server: they start straight on the
# backup, and the backup plan gets a short thinking budget. After 30 minutes the next story tries the main model again.
SLOW_WINDOW_SECONDS = 30 * 60
PLAN_BACKUP_THINKING_BUDGET = 1024      # thinking tokens for a plan written on the backup model
PLAN_BACKUP_THINKING_TIMEOUT_SECONDS = 18.0
# 2 Dec 2026 (c): stories are spread out, so most were "the first after a quiet spell" and still waited 20 s for the
# main model, then planned with no thinking. If the main model has not answered after this long, the backup starts too
# (with thinking) and the first good plan wins.
PLAN_RACE_AFTER_SECONDS = 8.0
_SLOW_UNTIL = 0.0


def reset_slow_window() -> None:
    global _SLOW_UNTIL
    _SLOW_UNTIL = 0.0


def slow_window_open() -> bool:
    return time.time() < _SLOW_UNTIL


def mark_slow_evening(request: Any, reason: str) -> None:
    global _SLOW_UNTIL
    _SLOW_UNTIL = time.time() + SLOW_WINDOW_SECONDS
    state = get_state(request)
    if not state.get("slow_evening"):
        state["slow_evening"] = reason
        trace_event(request, "slow_evening", reason=reason, model=slow_backup_model())


def slow_evening(request: Any) -> bool:
    state = get_state(request)
    if not state.get("slow_evening") and slow_window_open():
        # A recent story on this server timed out: start this one on the backup too.
        state["slow_evening"] = "recent"
        trace_event(request, "slow_evening", reason="recent", model=slow_backup_model())
    return bool(state.get("slow_evening"))
MODEL_ROUTING_BUILD = "model_routing=20261110"

_ROLE_ENV = {
    "pages": "GEMINI_PAGES_MODEL",
    "page1": "GEMINI_PAGE1_MODEL",
    "planner": "GEMINI_PLANNER_MODEL",   # Bedtime plan, plan check, editor, Page 7 review
    "judge": "GEMINI_JUDGE_MODEL",       # Page 1 judge (kept fast: Page 1 waits for it)
    "scorer": "GEMINI_SCORER_MODEL",     # quality score (kept stable so scores stay comparable)
    "canon_review": "GEMINI_CANON_REVIEW_MODEL",  # Story Worlds page reviews (unchanged)
    "draft": "GEMINI_DRAFT_MODEL",       # Bedtime Pages 3-7 draft + editor rewrites (12 Nov: Pro trial); unset -> pages
}


def role_model(role: Optional[str]) -> str:
    import os
    env = _ROLE_ENV.get(role or "")
    value = (os.getenv(env, "") if env else "").strip()
    if not value and role == "draft":
        # 24 Nov 2026: a backend without GEMINI_DRAFT_MODEL wrote Pages 3-7 with Flash. Locked: Pro, as signed off.
        return BEDTIME_DEFAULT_DRAFT_MODEL if bedtime_locked() else role_model("pages")
    return value


def draft_model_is_slow() -> bool:
    """Pro / flagship models think before writing: give them longer time limits."""
    name = role_model("draft").lower()
    return any(tag in name for tag in ("pro", "argon", "ultra"))


def draft_timeout_seconds() -> float:
    return DRAFT_TIMEOUT_SECONDS_SLOW if draft_model_is_slow() else DRAFT_TIMEOUT_SECONDS


def rewrite_timeout_seconds() -> float:
    return REWRITE_TIMEOUT_SECONDS_SLOW if draft_model_is_slow() else REWRITE_TIMEOUT_SECONDS


def role_thinking_budget(role: Optional[str], requested: Optional[int]) -> Optional[int]:
    """Only the pages role can be overridden; everything else keeps what the caller asked for."""
    import os
    if role not in ("pages", "draft"):
        return requested
    raw = os.getenv("GEMINI_DRAFT_THINKING_BUDGET", "").strip() if role == "draft" else ""
    if not raw and role == "draft" and draft_model_is_slow():
        # 12 Nov 2026: Pro thought 5,000-7,000 tokens per story (billed as output) and slowed Page 3.
        # A 2,048 cap keeps most of the gain; GEMINI_DRAFT_THINKING_BUDGET overrides (-1 = model default).
        return 2048
    raw = raw or os.getenv("GEMINI_PAGES_THINKING_BUDGET", "").strip()
    if not raw:
        return requested
    try:
        value = int(raw)
    except Exception:
        return requested
    return -1 if value < 0 else min(value, 8192)


def record_usage(role: Optional[str], model_name: str, response: Any, fallback_from: Optional[str] = None) -> None:
    """Add this call's model and token counts to the story's trace (best effort)."""
    try:
        ctx = GEN_CTX.get()
        request = ctx[1] if ctx else None
        if request is None:
            return
        meta = getattr(response, "usage_metadata", None)
        tokens_in = int(getattr(meta, "prompt_token_count", 0) or 0)
        tokens_out = int(getattr(meta, "candidates_token_count", 0) or 0)
        tokens_think = int(getattr(meta, "thoughts_token_count", 0) or 0)
        usage = get_trace(request).setdefault("usage", {})
        bucket = usage.setdefault(role or "other", {"model": model_name, "calls": 0, "in": 0, "out": 0, "thinking": 0})
        bucket["model"] = model_name
        bucket["calls"] += 1
        bucket["in"] += tokens_in
        bucket["out"] += tokens_out
        bucket["thinking"] += tokens_think
        if fallback_from:
            bucket["fallback_from"] = fallback_from
    except Exception:
        pass


# ===========================================================================
# Best-of-N Page 1 + draft-and-revise (2026-11-10)
#   BEDTIME_PAGE1_CANDIDATES  number of Page 1 candidates (default 3; 1 = off)
#   BEDTIME_DRAFT_REVISE      draft Pages 2-7 in one call, edit, revise (default on)
# Standard Bedtime, ages 3+, only while BEDTIME_PROMPTS_V5 is on.
# ===========================================================================
BEST_OF_BUILD = "page1_best_of=20261110 draft_revise=20261110"
PAGE1_EXTRA_WAIT_SECONDS = 3.0     # after the first candidate, wait this long for the others
PAGE1_JUDGE_TIMEOUT_SECONDS = 6
DRAFT_TIMEOUT_SECONDS = 45
DRAFT_TIMEOUT_SECONDS_SLOW = 120   # Pro draft model (thinks first)
EDITOR_TIMEOUT_SECONDS = 20
REWRITE_TIMEOUT_SECONDS = 35
PAGE3_FIX_TIMEOUT_SECONDS = 15  # 2 Dec 2026: a quick fix to Page 3 alone, so it can go live before the editor
REWRITE_TIMEOUT_SECONDS_SLOW = 90
MAX_REWRITE_PAGES = 3
EDITOR_THINKING_BUDGET = 1024

HOOK_TYPES: Dict[str, str] = {
    "funny_wish": "a funny or ambitious WISH the child badly wants to come true",
    "mistake": "a small, funny MISTAKE (by the child or a friend) that now has to be put right",
    "job": "a JOB or responsibility the child has been trusted with for the first time",
    "misunderstanding": "a MISUNDERSTANDING between characters that only the child notices",
    "rule_puzzle": "a strange RULE or PUZZLE in this world that the child must work out",
    "challenge": "a CONTEST, race or challenge the child wants to take part in",
    "promise": "a PROMISE the child made that has suddenly become hard to keep",
    "visitor": "an unexpected VISITOR who needs something that only the child can give or do",
    "found_object": "something unusual the child FINDS (only if it leads to a choice, not a simple return)",
}


def page1_candidate_count() -> int:
    import os
    try:
        return max(1, min(4, int(os.getenv("BEDTIME_PAGE1_CANDIDATES", "3"))))
    except Exception:
        return 3


def draft_revise_enabled() -> bool:
    return bedtime_switch_on("BEDTIME_DRAFT_REVISE")


def choose_hooks(count: int, recent_hooks: Iterable[str] = ()) -> List[str]:
    import random as _random
    recent = list(recent_hooks or [])
    pool = [h for h in HOOK_TYPES if h != "found_object" and h not in recent[:4]]
    if len(pool) < count:
        pool = [h for h in HOOK_TYPES if h != "found_object"]
    _random.shuffle(pool)
    hooks = pool[:count]
    # The found-object hook is allowed only occasionally, and never twice in a row.
    if count >= 3 and "found_object" not in recent[:3] and _random.random() < 0.15:
        hooks[-1] = "found_object"
    return hooks


def hook_block(hook: str) -> str:
    return (
        "HOOK FOR THIS STORY (use this kind of hook, made specific to this child, theme and world):\n"
        f"- {HOOK_TYPES.get(hook, hook)}.\n"
        "- The hook must give the child something to WANT or DO, so that later the child, not a helper, can solve it.\n"
        "- Begin the very first sentence in a fresh way: never with the child's name followed by lived, loved or visited.\n"
        "- Do not give the child a mum, dad, grandparent, brother, sister, aunt or uncle unless the parent added them above.\n"
        "- If the opening world has an unusual custom (a rocket that lands, dragons that deliver post), show in one short\n"
        "  sentence why the child is part of it: their job, their turn, their favourite place, or what they do there.\n"
        "  Start with a sound, an action, a line of dialogue, a surprising detail or the place itself.\n"
    )


def inject_hook(prompt: str, hook: str) -> str:
    marker = "PAGE 1 JOB:"
    block = hook_block(hook)
    return prompt.replace(marker, block + marker, 1) if marker in prompt else prompt + "\n" + block


PAGE1_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "best": {"type": "integer"},
        "reason": {"type": "string"},
        "story_promise": {"type": "string"},
        "childs_want": {"type": "string"},
        "stakes_seed": {"type": "string"},
        "spare_ideas": {"type": "array", "items": {"type": "string"}},
        "fresh_title": {"type": "string"},
    },
    "required": ["best", "reason", "story_promise", "childs_want", "stakes_seed", "spare_ideas", "fresh_title"],
}


def _title_key(title: Any, child_name: Any = "") -> str:
    words = re.findall(r"[a-z]+", str(title or "").lower())
    drop = {"and", "the", "a", "an", "of", "s"} | set(re.findall(r"[a-z]+", str(child_name or "").lower()))
    return " ".join(w for w in words if w not in drop)


def title_flags(title: Any, recent_titles: Iterable[str], child_name: Any = "", moral: Any = "") -> List[str]:
    """Why a Page 1 title should be replaced: repeats a recent title, overused words, the moral word."""
    flags = []
    key = _title_key(title, child_name)
    if key and any(key == _title_key(t, child_name) for t in recent_titles or []):
        flags.append("repeats a recent title")
    flags += [f"overused word '{w}'" for w in overused_title_words_in(title)]
    moral_word = str(moral or "").strip().lower()
    if moral_word and moral_word in re.findall(r"[a-z]+", str(title or "").lower()):
        flags.append("contains the moral word")
    return flags

# Each hook implies its own natural climax; the plan is told which shape to aim for.
HOOK_CLIMAX_SHAPES: Dict[str, str] = {
    "funny_wish": "the wish comes true in an unexpected way because of something the child does, not by magic alone",
    "mistake": "the child puts the mistake right with their own idea, and owns up to it",
    "job": "the child completes the job in their own clever way when the usual way fails",
    "misunderstanding": "the child works out the truth and brings the characters together",
    "rule_puzzle": "the child works out the rule and uses it at the decisive moment",
    "challenge": "the child wins, or wins something better, through a clever or kind choice rather than strength",
    "promise": "the child keeps the promise even though it costs them something",
    "visitor": "the child gives the visitor what only they could, at some cost to themselves",
    "found_object": "the child makes a real choice about the object instead of simply returning it",
}


def opening_notes_block(notes: Optional[Dict[str, Any]], hook: Optional[str]) -> str:
    """Editor notes from the Page 1 judge, passed into the plan."""
    if not notes and not hook:
        return ""
    lines = ["OPENING NOTES FROM THE EDITOR (use them):"]
    if hook and hook in HOOK_CLIMAX_SHAPES:
        lines.append(f"- Hook type: {hook}. Aim for this climax shape on Page 6: {HOOK_CLIMAX_SHAPES[hook]}.")
    for key, label in (("story_promise", "What this opening promises"), ("childs_want", "What the child wants"), ("stakes_seed", "Seed of the stakes")):
        value = str((notes or {}).get(key) or "").strip()
        if value:
            lines.append(f"- {label}: {value}")
    spare = [str(i).strip() for i in ((notes or {}).get("spare_ideas") or []) if str(i).strip()][:3]
    if spare:
        lines.append("- Strong ideas from the openings not chosen; use one or two where they genuinely fit (never contradict Page 1): " + "; ".join(spare))
    return "\n".join(lines) + "\n"


def build_page1_judge_prompt(request: Any, candidates: List[Dict[str, Any]], age: int, age_standard: str = "") -> str:
    theme = getattr(request, "customTheme", None) or getattr(request, "theme", "")
    listing = "\n\n".join(
        f"CANDIDATE {i + 1}\nTitle: {c.get('title')}"
        + (f"  (TITLE PROBLEM: {'; '.join(c.get('_title_flags') or [])})" if c.get("_title_flags") else "")
        + f"\nPage 1: {(c.get('pages') or [''])[0]}"
        for i, c in enumerate(candidates)
    )
    return f"""You are choosing the opening page for a seven-page children's bedtime story (listener age {age}, theme "{theme}").
Pick the candidate most likely to become an outstanding story. Return only JSON matching the schema:
- best: the winning candidate number; reason: why, in one sentence.
- story_promise: what the winning Page 1 promises the listener, in one sentence.
- childs_want: what the child wants or must do, in one sentence.
- stakes_seed: the bedtime-safe loss that could happen if the child fails, in one sentence.
- spare_ideas: 1-3 short, specific ideas from the OTHER candidates worth reusing later (a funny detail, image or character habit), compatible with the winner.
- fresh_title: ONLY if the winner's title has a TITLE PROBLEM, a new title for it (up to 7 words, includes the child's name,
  specific to this Page 1, none of the overused words, not the moral). Otherwise "".

JUDGE BY:
- A clear, specific hook that makes a child want to hear Page 2.
- The child has something to want or do, so the child (not a helper) can solve it later.
- Room for real but bedtime-safe stakes (something could be lost, missed or spoiled).
- Freshness: an original premise, not a generic "found something, return it" set-up.
- The theme is literally present and matters.
- Language fits the age standard below and reads aloud beautifully.
- Avoid candidates with overused names (Barnaby, Pip, Sparkle...) or overused title words (Whispering, Secret, Lost...).
{("AGE STANDARD:" + chr(10) + age_standard.strip()) if age_standard else ""}

{listing}
"""


EDITOR_SCHEMA = {
    "type": "object",
    "properties": {
        "pages_to_rewrite": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"page": {"type": "integer"}, "problem": {"type": "string"}, "fix": {"type": "string"}},
                "required": ["page", "problem", "fix"],
            },
        },
        "overall_notes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["pages_to_rewrite", "overall_notes"],
}

EDITOR_CHECKLIST = """- Family: no invented family for the child (mum, dad, grandparents, siblings, aunts, uncles, cousins) unless the parent added them.
- Stakes: by Page 3 the listener SEES what will be lost, missed or spoiled, and it nearly happens at the setback.
- The child's own idea or action causes the solution on Page 6 (planted earlier); no helper, adult, magic or luck solves it.
- Page 7 is aftermath only: result, callback, calm bedtime landing. No new events, arrivals, rescues or explanations.
- Every question and thread is answered by Page 6; the hidden explanation is revealed on the page.
- Continuity: no contradictions; nobody knows a name or fact before learning it; objects and names stay consistent.
- Age fit: words and sentences match the age standard; replace words from older bands.
- The moral is shown through action, never stated, explained or lectured.
- No stock phrases (tummy flip-flops, sparkling eyes...), no repetition of the same image or idea, no crammed page.
- The theme and title promise are delivered.
- The thing that solves the problem on Page 6 is shown clearly by Page 3, and the child can feel what they would lose.
- The signature delight from the plan returns; every page ends with a reason to turn the page.
- Momentum (most important): flag ANY page where nothing new happens, that mostly describes scenery or getting ready,
  or that repeats the previous page's problem in new words. Its fix must name the new event that should happen there.
  A page that repeats information from the page before is always a must-fix, even if everything else is good.
- Nothing new at the climax: flag Page 6 (or 7) if the solution uses an object, place, helper or ability that was
  never mentioned before; the fix plants it on an earlier page in this draft or uses something already there.
- Voice and laughs: flag pages that are plain description with no funny or delightful moment, dialogue that only
  explains the plot, adjective-stacked sentences, or any worn-out trope (fading/dimming stakes, sneeze/hiccup puffs,
  a note or inscription giving the answer, "shimmering/whispering/iridescent/velvety")."""


def _editor_age_standard(text: str) -> str:
    """v8g: the editor checks words against the same list the writer gets (moral words off it)."""
    v8 = _v8()
    return v8._G().editor_age_standard(text) if (v8 and v8._G()) else text


def build_editor_prompt(request: Any, title: str, pages: List[str], plan: Optional[dict], age: int,
                        moral_requested: bool, age_standard: str = "", final_page_number: Optional[int] = None) -> str:
    theme = getattr(request, "customTheme", None) or getattr(request, "theme", "")
    moral = getattr(request, "moral", "") if moral_requested else "none requested"
    story = "\n\n".join(f"Page {i + 1}: {p}" for i, p in enumerate(pages))
    partial = (comfort_theme_block(request) + "\n") if comfort_theme_block(request) else ""
    if final_page_number and len(pages) < final_page_number:
        partial += (f"NOTE: this draft stops at Page {len(pages)}; the story continues to Page {final_page_number} afterwards. "
                   "Do not judge the ending or ask for it to be wrapped up; judge only the pages shown.\n")
    app_kind = "PillowTales, a children's story app" if _v8() else "a children's bedtime story app"
    return f"""You are the senior editor of {app_kind}. Read this complete draft as a whole, the way a parent will hear it,
and decide which pages need rewriting before anyone hears them. Pages 1 and 2 are already published and FIXED; only Pages 3-{len(pages)} may be rewritten.
Return only JSON matching the schema. List at most {MAX_REWRITE_PAGES} pages, the ones that matter most. For each, name the specific problem and an
exact, actionable fix that keeps the rest of the story consistent. If the draft is already excellent, return an empty list. Do not rewrite for taste alone.
{partial}
STORY FACTS: title "{title}"; theme {theme}; private moral {moral}; listener age {age}.
PLAN THE STORY WAS WRITTEN FROM:
{plan_text(plan) if plan else "(none)"}

CHECKLIST:
{_v8().editor_checklist() if _v8() else EDITOR_CHECKLIST}
{("AGE STANDARD:" + chr(10) + _editor_age_standard(age_standard).strip()) if age_standard else ""}

DRAFT:
{story}
"""


REWRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "pages": {
            "type": "array",
            "items": {"type": "object", "properties": {"page": {"type": "integer"}, "text": {"type": "string"}}, "required": ["page", "text"]},
        }
    },
    "required": ["pages"],
}


def editor_rewrite_targets(result: Any, page_count: int) -> List[Dict[str, Any]]:
    targets: List[Dict[str, Any]] = []
    for item in (result or {}).get("pages_to_rewrite") or []:
        try:
            page = int(item.get("page"))
        except Exception:
            continue
        if 3 <= page <= page_count and page not in {t["page"] for t in targets}:
            targets.append({"page": page, "problem": str(item.get("problem") or "")[:400], "fix": str(item.get("fix") or "")[:600]})
    return sorted(targets, key=lambda t: t["page"])[:MAX_REWRITE_PAGES]
