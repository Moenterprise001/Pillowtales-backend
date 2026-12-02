"""LIVE ending check (2 Dec 2026): writes a few real Bedtime stories with the code in THIS folder and real Gemini,
so the owner can read the endings BEFORE pushing. Nothing is saved to Supabase or shown in the app.

Run from the backend folder, in Command Prompt:
    venv\\Scripts\\python tests\\live_endings.py
Takes about 5 minutes (4 stories). Uses Gemini like 4 normal stories. The stories are written to
live_endings_output.txt in the backend folder (open it in Notepad); a short summary is printed here as well.
"""
import asyncio, os, sys, time, types, json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
except Exception:
    pass
if not os.getenv("GEMINI_API_KEY"):
    print("No GEMINI_API_KEY found in .env - cannot run the live check."); sys.exit(1)

from app.models.story import GenerateStoryRequest
from app.services.story_service import StoryService
from app.services import story_quality as Q, story_v8 as V8

CHILDREN = [
    dict(childName="Esmy", age=3, theme="princess", moral="kindness", gender="girl"),
    dict(childName="Emily", age=6, theme="space", moral="bravery", gender="girl"),
    dict(childName="Maura", age=7, theme="dragons", moral="sharing", gender="boy"),
    dict(childName="Zoe", age=8, theme="animals", moral="", gender="girl"),
]


class _Query:
    def __init__(self): pass
    def __getattr__(self, name): return lambda *a, **k: self
    def execute(self): return types.SimpleNamespace(data=[])


class _Table:
    def select(self, *a, **k): return _Query()
    def insert(self, row): return types.SimpleNamespace(execute=lambda: types.SimpleNamespace(data=[row]))
    def __getattr__(self, name): return lambda *a, **k: _Query()


class MemoryRepo:
    """Keeps everything in memory: nothing reaches Supabase."""
    def __init__(self):
        self.client = types.SimpleNamespace(table=lambda name: _Table())
        self.updates = []
    def update(self, story_id, user_id, values):
        values = dict(values); values["_t"] = time.time()
        self.updates.append(values); return values
    def count_since(self, *a, **k): return 0
    def count_all(self, *a, **k): return 0


async def one(kw):
    repo = MemoryRepo(); svc = StoryService(repo)
    req = GenerateStoryRequest(userId="live-check", calmLevel="calm", **kw)
    t = time.time()
    first = await svc.generate_story_first_page(req, None)
    svc.freshen_page_one_names(req, first)  # as the app's story route does (swaps overused names like Barnaby)
    t1 = time.time()  # Page 1 is on screen; the parent starts reading
    await svc.complete_story_background(request=req, user_id="live-check", story_id="live-check", title=first["title"],
                                        current_pages=first["pages"], companion=None,
                                        expected_pages=svc._intended_page_count(req))
    done = [u for u in repo.updates if u.get("pages")]
    pages = done[-1]["pages"] if done else first["pages"]
    tr = Q.get_trace(req)
    plan = tr.get("plan") if isinstance(tr.get("plan"), dict) else {}
    dr = tr.get("draft_revise") or {}
    events = ", ".join(e.get("event", "?") + (f"(p{e['page']})" if e.get("page") else "") for e in (tr.get("events") or []))
    def ready(n):
        hit = next((u["_t"] for u in repo.updates if len(u.get("pages") or []) >= n), None)
        return f"{hit - t1:.0f}s" if hit else "?"
    notes = (f"Timing after Page 1 appeared ({int(t1 - t)}s to Page 1): Page 2 {ready(2)}, Page 3 {ready(3)}, Page 7 {ready(7)}; "
             f"plan {tr.get('plan_ms')} ms, plan thinking {tr.get('plan_thinking_budget')}, plan {tr.get('plan_status')}\n"
             f"Behind the scenes: draft={dr.get('status')} draft_pages={dr.get('draft_pages')} "
             f"page3_early={dr.get('page3_early')} rewritten={dr.get('rewritten_pages')} events=[{events}]")
    return first["title"], pages, plan, tr.get("score") or {}, int(time.time() - t), notes


async def main():
    print(f"Live check with {V8.current_build()} - writing {len(CHILDREN)} stories...\n")
    out = []
    for kw in CHILDREN:
        label = f"{kw['childName']}, age {kw['age']}, {kw['theme']}, moral: {kw['moral'] or 'none'}"
        try:
            title, pages, plan, score, secs, notes = await one(kw)
        except Exception as exc:
            print(f"FAILED {label}: {str(exc)[:200]}"); out.append(f"FAILED {label}: {exc}\n"); continue
        ending = (score.get("criteria") or {}).get("satisfying_ending")
        print(f"{title}  ({label})  {len(pages)} pages, {secs}s, score {score.get('overall')}, ending {ending}")
        block = [f"=== {title} ({label}) ===", f"Planned big moment: {plan.get('final_image')}",
                 f"Score: {score.get('overall')}  ending: {ending}", notes,
                 "Scorer's notes: " + " | ".join(str(i) for i in (score.get("top_issues") or [])), ""]
        block += [f"Page {i}: {p}\n" for i, p in enumerate(pages, start=1)]
        out.append("\n".join(block) + "\n")
    path = os.path.join(ROOT, "live_endings_output.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))
    print(f"\nFull stories: {path}")

if __name__ == "__main__":
    asyncio.run(main())
