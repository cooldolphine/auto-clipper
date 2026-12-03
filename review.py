"""The AI watches each FINISHED clip (small preview with sound) and says whether it is good enough to post."""
import base64
import re

import ai_pick


def _prompt(batch, title):
    blocks = "\n".join(f'--- CLIP [{b["id"]}] ({b["dur"]:.0f} s). Headline shown: "{b.get("hook", "")}". Speech with times:\n{b.get("lines") or "(no clear speech)"}'
                       for b in batch)
    return f"""You are a strict editor of a gaming Shorts channel. Source video: "{title}".
You get {len(batch)} FINISHED clips (picture and sound). Judge each one as a stand-alone YouTube Short from 0 to 100:
- hook: is the first 3 seconds gripping?
- pacing: no dead air, nothing drags?
- clarity: does it make sense without context?
- ending: does it end cleanly, after the reaction?
- funny: how funny or exciting is it really?
- overall: your honest total. Be strict: 60 means "fine to post", under 50 means "do not post".
- verdict: "post", "fix" (small problems that trimming solves) or "drop" (not worth posting).
- issues: up to 3 short problems.
- trim_start / trim_end: seconds (0 to 3) of dead or weak material to cut from the start or end; 0 if none.
{blocks}

Return ONLY JSON: {{"clips":[{{"id":<int>,"hook":<int>,"pacing":<int>,"clarity":<int>,"ending":<int>,"funny":<int>,"overall":<int>,"verdict":"post|fix|drop","issues":["<text>"],"trim_start":<sec>,"trim_end":<sec>}}]}}"""


def _num(v, lo, hi, default=0):
    try:
        return max(lo, min(hi, float(v)))
    except Exception:
        return default


def _parse(text, batch):
    import json
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    data = json.loads(text)
    if isinstance(data, dict):
        data = data.get("clips") or []
    ids = {b["id"] for b in batch}
    out = {}
    for c in (data if isinstance(data, list) else []):
        if not isinstance(c, dict):
            continue
        try:
            i = int(c["id"])
        except Exception:
            continue
        if i not in ids:
            continue
        scores = {k: int(_num(c.get(k), 0, 100)) for k in ("hook", "pacing", "clarity", "ending", "funny", "overall")}
        verdict = str(c.get("verdict", "post")).lower()
        out[i] = {**scores, "verdict": verdict if verdict in ("post", "fix", "drop") else "post",
                  "issues": [re.sub(r"[<>]", "", str(x))[:120] for x in (c.get("issues") or [])][:3],
                  "trim_start": round(_num(c.get("trim_start"), 0, 3), 1), "trim_end": round(_num(c.get("trim_end"), 0, 3), 1)}
    return out or None


def review(items, title, batch_size=3):
    """items: [{"id", "dur", "preview": bytes, "lines", "hook"}] -> {id: review} (may be partial)."""
    results = {}
    usable = [i for i in items if i.get("preview")]
    for k in range(0, len(usable), batch_size):
        batch = usable[k:k + batch_size]
        parts = [{"text": _prompt(batch, title)}]
        for b in batch:
            parts.append({"text": f"Finished clip [{b['id']}]:"})
            parts.append({"inline_data": {"mime_type": "video/mp4", "data": base64.b64encode(b["preview"]).decode()}})
        got = ai_pick.generate(parts, lambda t, bb=batch: _parse(t, bb), f"Quality review {k // batch_size + 1}", timeout=240)
        if got:
            results.update(got)
    return results or None
