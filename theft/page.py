"""The review page's HTML. Looks are in web/style.css, behaviour in web/app.js."""
import time
from html import escape

VERDICTS = {"correct": ("Needs follow-up", "f"), "false": ("False alarm", "x")}
ICONS = {"ok": '<circle cx="12" cy="12" r="5" fill="currentColor"/>', "idle": '<circle cx="12" cy="12" r="5"/>', "fault": '<path d="M12 4 2.5 20h19zM12 10v4M12 17v.01"/>',
         "correct": '<path d="M5 21V4h13l-3 4.5 3 4.5H5"/>', "false": '<path d="m6 6 12 12M18 6 6 18"/>'}


def icon(name): return f'<svg viewBox="0 0 24 24" aria-hidden="true">{ICONS[name]}</svg>'


def day(t):
    d, now = time.localtime(t), time.localtime()
    if d[:3] == now[:3]: return "Today"
    if d[:3] == time.localtime(time.time() - 86400)[:3]: return "Yesterday"
    return time.strftime("%A %d %B" if d[0] == now[0] else "%d %B %Y", d).replace(" 0", " ")


def clock(t): return time.strftime("%H:%M:%S", time.localtime(t))


def cameras(states):
    """states: [(name, "ok" | "idle" | "fault", text)]; a camera that is fine needs no words beyond its name."""
    return "".join(f'<li class="{s}">{icon(s)}<span>{escape(name)}{"" if s == "ok" else ": " + escape(text)}</span></li>' for name, s, text in states)


def stage(row, has_file):
    i, t, cam, score, verdict = row
    when = day(t).lower() if day(t) in ("Today", "Yesterday") else day(t)
    if has_file:
        jumps = "".join(f'<button type="button" aria-label="Jump to frame {n} of 8"></button>' for n in range(1, 9))
        clip = f'''<div class="clip"><video controls muted playsinline preload="auto" src="/clip/{i}" aria-label="Clip from {escape(cam)}"></video>
<div class="strip"><img src="/strip/{i}" width="1280" height="96" alt="Eight frames from the clip, first to last"><div>{jumps}</div></div></div>'''
    else: clip = '<p class="gone">The video file for this clip is missing from the events folder. It may have been deleted by hand. You can still record a decision.</p>'
    buttons = "".join(f'<button name="verdict" value="{k}" data-key="{key}" aria-pressed="{str(verdict == k).lower()}">{icon(k)}{label} <kbd>{key.upper()}</kbd></button>'
                      for k, (label, key) in VERDICTS.items())
    return f'''<h2>{escape(cam)}, {when} at {clock(t)}</h2>
<p class="about">The yellow box at the end marks the person the software picked out. It scored {score:.2f} out of 1, and it is often wrong: this is a reason to look, not evidence of theft.</p>
<div class="work">{clip}<form class="decide" method="post" action="/review/{i}">{buttons}</form></div>'''


def nothing(show, states):
    if show == "reviewed": return '<div class="empty"><h2>No reviewed clips yet</h2><p>Clips move here once you decide on them.</p></div>'
    faults = [name for name, s, _ in states if s == "fault"]
    watching = any(s == "ok" for _, s, _ in states)
    text = f"But {escape(', '.join(faults))} cannot be watched right now. Check the camera's power, network and address." if faults else \
        "New clips appear here when the software picks something out." if watching else "No camera is being watched at the moment."
    return f'<div class="empty"><h2>No clips waiting</h2><p>{text}</p></div>'


def render(rows, total, show, chosen, done, states, has_file, newest):
    """rows: this view's newest clips as (id, time, camera, score, verdict); chosen: the open one; done: (id, verdict) just decided."""
    items, last = [], None
    for i, t, cam, _, verdict in rows:
        if day(t) != last:
            items.append(("</ul>" if last else "") + f'<h2>{day(t)}</h2><ul class="queue">'); last = day(t)
        note = f"<small>{VERDICTS[verdict][0]}</small>" if verdict in VERDICTS else ""
        items.append(f'<li><a href="/?show={show}&amp;clip={i}"{" aria-current=true" if chosen and chosen[0] == i else ""}>{clock(t)}<span>{escape(cam)}</span>{note}</a></li>')
    queue = "".join(items) + ("</ul>" if items else "<p>Nothing here.</p>")
    if total[show] > len(rows): queue += f"<p>Showing the newest {len(rows)} of {total[show]}.</p>"
    views = "".join(f'<a href="/?show={k}"{" aria-current=page" if show == k else ""}>{label} <span{" id=waiting" if k == "waiting" else ""}>{total[k]}</span></a>'
                    for k, label in (("waiting", "Waiting"), ("reviewed", "Reviewed")))
    notice = f'''<form class="notice" role="status" method="post" action="/review/{done[0]}"><span>Saved: {VERDICTS[done[1]][0].lower()}.</span><button name="verdict" value="undo">Undo</button></form>''' if done else ""
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="theme-color" content="#0b3b47">
<title>Clips to review</title><link rel="stylesheet" href="/web/style.css"><script defer src="/web/app.js"></script></head><body data-newest="{newest}">
<a class="skip" href="#clip">Skip to the clip</a><header><h1>Clips to review</h1><ul id="cameras" aria-label="Cameras">{cameras(states)}</ul></header>
<p id="lost" role="alert" hidden>This page has lost contact with the program, so nothing new will show. Check that it is still running, then reload.</p>
<nav aria-label="Clips"><div class="views">{views}</div><div id="new" aria-live="polite"></div>{queue}</nav>
<main id="clip">{stage(chosen, has_file) if chosen else nothing(show, states)}{notice}</main></body></html>'''
