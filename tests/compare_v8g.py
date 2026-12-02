"""SIDE-BY-SIDE CHECK (2 Dec 2026): today's stories (v8f) next to the new fun-first recipe (v8g), for the same children,
with real Gemini and the code in THIS folder. Nothing is saved to Supabase or shown in the app, and nothing live changes.

Run from the backend folder, in Command Prompt:
    venv\\Scripts\\python tests\\compare_v8g.py          (6 children, 12 stories, about 15-20 minutes)
    venv\\Scripts\\python tests\\compare_v8g.py quick    (first 3 children, 6 stories, about 8 minutes)

The stories go to compare_v8g_output.txt in the backend folder (open it in Notepad): for each child, the OLD story,
then the NEW one. Read them before looking at the scores. Both are marked by the same scorer.
"""
import asyncio, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_endings as L  # same in-memory setup as the live ending check (loads .env, no Supabase)  # noqa: E402

# The fixed test group. Emily 6 princess/bravery is the "Quacking Crowns" case.
CHILDREN = [
    dict(childName="Emily", age=6, theme="princess", moral="bravery", gender="girl"),
    dict(childName="Esmy", age=3, theme="animals", moral="kindness", gender="girl"),
    dict(childName="Maura", age=7, theme="dragons", moral="sharing", gender="boy"),
    dict(childName="Emily", age=6, theme="space", moral="", gender="girl"),
    dict(childName="Zoe", age=8, theme="adventure", moral="honesty", gender="girl"),
    dict(childName="Jess", age=5, theme="dinosaurs", moral="patience", gender="girl"),
]
L.CHILDREN = []  # the live ending check is not run here


async def story(kw, v8g):
    os.environ["BEDTIME_V8G"] = "1" if v8g else "0"
    build = L.V8.current_build()
    try:
        title, pages, plan, score, secs, notes = await L.one(dict(kw))
    except Exception as exc:
        return build, None, f"FAILED: {str(exc)[:300]}"
    return build, score, (title, pages, secs, notes)


def block(label, build, score, result):
    if score is None:
        return f"--- {label} ({build}) ---\n{result}\n"
    title, pages, secs, notes = result
    crit = score.get("criteria") or {}
    lines = [f"--- {label}: {title} ({build}) ---",
             f"Score {score.get('overall')} | want again {crit.get('want_again')} | pacing {crit.get('pacing')} | "
             f"age fit {crit.get('age_fit_language')} | ending {crit.get('satisfying_ending')} | {len(pages)} pages, {secs}s",
             notes, "Scorer's notes: " + " | ".join(str(i) for i in (score.get("top_issues") or [])), ""]
    lines += [f"Page {i}: {p}\n" for i, p in enumerate(pages, start=1)]
    return "\n".join(lines)


async def main():
    group = CHILDREN[:3] if "quick" in sys.argv[1:] else CHILDREN
    print(f"Side-by-side check: {len(group)} children, old (v8f) and new (v8g) story each...\n")
    out, rows = [], []
    for kw in group:
        label = f"{kw['childName']}, age {kw['age']}, {kw['theme']}, moral: {kw['moral'] or 'none'}"
        old = await story(kw, False)
        new = await story(kw, True)
        so = (old[1] or {}).get("overall") if old[1] is not None else "failed"
        sn = (new[1] or {}).get("overall") if new[1] is not None else "failed"
        rows.append(f"{label:45s} old {so}   new {sn}")
        print(rows[-1])
        out.append(f"=================== {label} ===================\n\n" + block("OLD", *old) + "\n" + block("NEW", *new) + "\n")
    os.environ["BEDTIME_V8G"] = "0"
    path = os.path.join(L.ROOT, "compare_v8g_output.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("SCORES (same scorer for both; read the stories first):\n" + "\n".join(rows) + "\n\n" + "\n".join(out))
    print(f"\nFull stories, old then new for each child: {path}")

asyncio.run(main())
