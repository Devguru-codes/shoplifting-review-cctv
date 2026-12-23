"""The review page's HTML. Looks are in web/style.css, behaviour in web/app.js."""
import time
from html import escape

VERDICTS = {"correct": ("Needs follow-up", "f"), "false": ("False alarm", "x")}
ICONS = {"fault": '<path d="M12 4 2.5 20h19zM12 10v4M12 17v.01"/>', "correct": '<path d="M5 21V4h13l-3 4.5 3 4.5H5"/>', "false": '<path d="m6 6 12 12M18 6 6 18"/>'}
VIEWS = {"waiting": "To review", "reviewed": "Reviewed", "live": "Live cameras"}


def icon(name): return f'<svg viewBox="0 0 24 24" aria-hidden="true">{ICONS[name]}</svg>'


def day(t):
    d, now = time.localtime(t), time.localtime()
    if d[:3] == now[:3]: return "Today"
    if d[:3] == time.localtime(time.time() - 86400)[:3]: return "Yesterday"
    return time.strftime("%A %d %B" if d[0] == now[0] else "%d %B %Y", d).replace(" 0", " ")


def clock(t): return time.strftime("%H:%M:%S", time.localtime(t))


def summary(states):
    """One line about every camera; states: [(name, "ok" | "idle" | "slow" | "fault", text)]."""
    bad = [(name, text) for name, s, text in states if s in ("slow", "fault")]
    if len(bad) == 1: return f"<strong>{icon('fault')}<span>{escape(bad[0][0])}: {escape(bad[0][1])}</span></strong>"
    if bad: return f"<strong>{icon('fault')}<span>{len(bad)} of {len(states)} cameras have a problem</span></strong>"
    on = sum(s == "ok" for _, s, _ in states)
    return f"Watching {on} camera{'s' * (on != 1)}" if on else escape(f"{states[0][0]}: {states[0][2]}") if len(states) == 1 else "No camera is being watched"


def label(name, text): return f"<b>{escape(name)}</b><span>{escape(text[:1].upper() + text[1:])}</span>"


def film(row): return f"/strip/{row[0]}?t={int(row[1])}"    # the time keeps a browser from reusing an old picture if ids restart


def stage(row, has_file):
    i, t, cam, score, verdict = row
    when = day(t).lower() if day(t) in ("Today", "Yesterday") else day(t)
    player = f'''<video controls muted playsinline preload="auto" src="/clip/{i}" aria-label="Clip from {escape(cam)}"></video>
<div class="film"><img src="{film(row)}" width="1280" height="96" alt=""><div class="ahead"></div><input type="range" min="0" max="1000" step="10" value="0" aria-label="Position in the clip" hidden></div>''' if has_file else \
        '<p class="gone">The video file for this clip is missing from the events folder. It may have been deleted by hand. You can still record a decision.</p>'
    buttons = "".join(f'<button class="big" name="verdict" value="{k}" data-key="{key}" aria-pressed="{str(verdict == k).lower()}">{icon(k)}{words}<kbd>{key.upper()}</kbd></button>'
                      for k, (words, key) in VERDICTS.items())
    return f'''<main id="clip"><div class="player">{player}</div><div class="verdict"><div><h2>{escape(cam)}, {when} at {clock(t)}</h2>
<p>The yellow box at the end marks who the software picked out. It scored {score:.2f} of 1 and is often wrong, so this is a reason to look, not proof.</p></div>
<form method="post" action="/review/{i}">{buttons}</form></div></main>'''


def wall(title, text, states, notices):
    tiles = "".join(f'<li id="cam{k}" class="{s}"><div>No picture<img data-src="/live/{k}" alt="Live picture from {escape(name)}" hidden></div><p>{label(name, words)}</p></li>'
                    for k, (name, s, words) in enumerate(states))
    return f'<main id="clip" class="watch">{notices}<h2>{title}</h2><p>{text}</p><ul class="wall">{tiles}</ul></main>'


def listing(rows, total, show, chosen):
    out, last = [], None
    for row in rows:
        i, t, cam, _, verdict = row
        if day(t) != last:
            out.append(("</ul>" if last else "") + f'<h3>{day(t)}</h3><ul class="clips">'); last = day(t)
        note = f", {VERDICTS[verdict][0].lower()}" if verdict in VERDICTS else ""
        out.append(f'<li><a href="/?show={show}&amp;clip={i}"{" aria-current=true" if chosen[0] == i else ""}><img src="{film(row)}" alt="" loading="lazy" width="112" height="72"><div><b>{escape(cam)}</b><span>{clock(t)}{note}</span></div></a></li>')
    more = f"<p>Showing the newest {len(rows)} of {total[show]}.</p>" if total[show] > len(rows) else ""
    return "".join(out) + "</ul>" * bool(out) + more


def render(rows, total, show, chosen, done, states, has_file, newest):
    """rows: this view's newest clips as (id, time, camera, score, verdict); chosen: the open one; done: (id, verdict) just decided."""
    views = "".join(f'<a href="/?show={k}"{" aria-current=page" if show == k else ""}>{words}' + (f'<span{" id=waiting" if k == "waiting" else ""}>{total[k]}</span>' if k in total else "") + "</a>"
                    for k, words in VIEWS.items())
    saved = f'<form class="saved" role="status" method="post" action="/review/{done[0]}"><span>Saved: {VERDICTS[done[1]][0].lower()}</span><button name="verdict" value="undo">Undo</button></form>' if done else ""
    new = '<div id="new" aria-live="polite"></div>'
    if chosen and show != "live": body = f'<div class="review">{stage(chosen, has_file)}<nav aria-label="Clips">{new}{saved}{listing(rows, total, show, chosen)}</nav></div>'
    else:
        title, text = {"waiting": ("Nothing to review", "New clips turn up here by themselves. Until then, this is what the cameras see."),
                       "reviewed": ("No reviewed clips yet", "Clips move here once you decide on them. Until then, this is what the cameras see."),
                       "live": ("Live cameras", "White boxes show the people being followed right now. A box is not a suspicion.")}[show]
        body = wall(title, text, states, new + saved)
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="theme-color" content="#1d1f21">
<title>{VIEWS[show]} ({total["waiting"]} waiting)</title><link rel="icon" href="/web/icon.svg"><link rel="stylesheet" href="/web/style.css"><script defer src="/web/app.js"></script></head><body data-newest="{newest}">
<a class="skip" href="#clip">Skip to the clip</a><header><h1>Shop review</h1><div class="views" role="navigation" aria-label="Views">{views}</div><p id="cameras">{summary(states)}</p></header>
<p id="lost" role="alert" hidden>This page has lost contact with the program, so nothing new will show. Check that it is still running, then reload.</p>
{body}</body></html>'''
