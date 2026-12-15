#!/usr/bin/env python3
"""
Clock car (runs on the laptop).

  MQTT message  ->  direct time ("turn to 6:30")  or  LLM picks a time ("when should I wake up...")
                ->  car turns to where the HOUR hand would be, drives out, comes back
                ->  replies with the explanation, then "I am done"

Needs running:
  1. llama-server on this laptop:  cd C:\\llama; .\\llama-server.exe -m Qwen3.5-0.8B-Q4_0.gguf --port 9999 -c 2048
  2. the board server on the UNO Q: sg arduino-router -c "python3 ~/cardbot/server.py"
Install once:  pip install paho-mqtt requests
Run:           python clock_main.py
Talk to it:    python clock_send.py   (or anything that publishes to CMD_TOPIC)

Commands:  "turn to 6:30", "go to noon", "half past 3", "9"   -> moves straight there
           any question                                        -> the LLM picks a time
           /status   /stop   /set12 (current direction becomes 12 o'clock)
"""
import json
import queue
import random
import re
import threading
import time

import requests
import paho.mqtt.client as mqtt

# ======================= settings (change freely) =======================
BROKER = "test.mosquitto.org"         # the broker named in the ME193 brief (checked Dec 14: tcp 1883 and ws 8080 both work)
PORT = 1883               # plain MQTT; the grader can still send over ws 8080, same broker
TRANSPORT = "tcp"
CMD_TOPIC = "ME193/q/kabir/cmd"
REPLY_TOPIC = "ME193/q/kabir/reply"      # default; a JSON message {"text": ..., "reply": "fred"} overrides it

BOARD_URL = "http://127.0.0.1:8000"       # the board server, forwarded by the VS Code SSH window
LLM_URL = "http://localhost:9999/v1/chat/completions"

DRY_RUN = False           # True: don't move the car, just print what it would do
LLM_TIMEOUT = 300               # s: the first answer after a restart reads the whole prompt (2-3 min)
LLM_TEMPERATURE = 0.0           # 0 = always the model's top answer (same question, same answer)

# The LLM does NOT do time math (small models are bad at it). It picks out the key time, whether the
# answer is before/after/at that time, and by how many hours and minutes. Python does the arithmetic.
SYSTEM_PROMPT = """You help a robot car that acts as the HOUR HAND of a clock.
For the user's question, give (in this order):
  reason: FIRST, one short, friendly sentence about what time of day fits and why. Do not state the final time.
  anchor_hour, anchor_minute: the key time in the question. If the question has no time, use a typical time for that activity.
  direction: "before", "after", or "at" (at = the answer is the anchor time itself).
    If the user asks when to wake up, leave, start, or get ready FOR something at a time, it is "before".
    Use "at" only when the answer really is the anchor time (a good time for lunch, point to 3:15).
  hours, minutes: how far before or after the anchor. Copy the amounts from the question (travel time, sleep, study time, etc.). Use 0 and 0 for "at".
Do not do any arithmetic yourself.
If the question has no time for the activity, use the typical time from this table as the anchor:
  wake up 7:00, breakfast 7:30, brunch 11:00, morning run 7:00, gym or workout 5:30 pm, start work or class 9:00, coffee break 10:30,
  lunch 12:30, nap 2:00, afternoon snack 3:30, homework or study 4:00, dinner 6:30, walk the dog 7:30,
  relax or TV 8:30, bedtime 10:30.
If the question gives a free window ("free from 12 to 8"), pick the typical time for the activity that falls
inside that window, not the start of the window.

First pick ONE skill for the message:
  time_question: a question about WHEN to do something -> the fields above.
  turn_to: an order to point at a clock time ("turn to 4", "point at quarter past 3") -> hour, minute.
  show_text: write, type, show or scroll words on the LED matrix or display -> text, copied exactly.
  report: asks for the car's yaw, its heading (where it points), the card map, or its status -> what.
  scan: look around, find or map the cards.
  cant_do: anything else (other machines, food, weather, chatting, computer commands, unclear text) -> reason.
For time_question, turn_to and show_text, also set report_after: yaw or heading if the user asks to be told it
afterwards, otherwise nothing. Never invent a time for a message that is not about time."""

# Example questions and answers. Add or edit these to change how the LLM behaves.
EXAMPLES = [
    ("What time should I wake up to make my 9 am meeting?",
     {"anchor_hour": 9, "anchor_minute": 0, "direction": "before", "hours": 1, "minutes": 30,
      "reason": "That gives you an hour and a half to get ready, eat and travel."}),
    ("I need 8 hours of sleep and have to get up at 7. When should I go to bed?",
     {"anchor_hour": 7, "anchor_minute": 0, "direction": "before", "hours": 8, "minutes": 0,
      "reason": "That gets you a full 8 hours of sleep."}),
    ("My shift starts at 10 and the drive takes 20 minutes. When should I leave?",
     {"anchor_hour": 10, "anchor_minute": 0, "direction": "before", "hours": 0, "minutes": 20,
      "reason": "Leaving 20 minutes early gets you there right as your shift starts."}),
    ("When is a good time for lunch?",
     {"anchor_hour": 12, "anchor_minute": 30, "direction": "at", "hours": 0, "minutes": 0,
      "reason": "Half past noon is a classic lunch time, right in the middle of the day."}),
    ("When should I eat dinner?",
     {"anchor_hour": 6, "anchor_minute": 30, "direction": "at", "hours": 0, "minutes": 0,
      "reason": "Half past six is a normal dinner time, not too early and not too late."}),
    ("Sam is free from 1 to 9 pm. When should we get dinner together?",
     {"anchor_hour": 6, "anchor_minute": 30, "direction": "at", "hours": 0, "minutes": 0,
      "reason": "Dinner time falls inside Sam's free window, so you both get a proper meal."}),
    ("When should I go to bed?",
     {"anchor_hour": 10, "anchor_minute": 30, "direction": "at", "hours": 0, "minutes": 0,
      "reason": "Around 10:30 gets you a full night's sleep before a normal morning."}),
    ("When should I go for a morning run?",
     {"anchor_hour": 7, "anchor_minute": 0, "direction": "at", "hours": 0, "minutes": 0,
      "reason": "Early morning is cool and quiet, a good time to run."}),
    ("My flight is at 6 pm and I want to be at the airport 2 hours early. When should I get there?",
     {"anchor_hour": 6, "anchor_minute": 0, "direction": "before", "hours": 2, "minutes": 0,
      "reason": "Two hours early leaves time for security and boarding."}),
    ("Class ends at 4:30. I want a snack 15 minutes after. When is snack time?",
     {"anchor_hour": 4, "anchor_minute": 30, "direction": "after", "hours": 0, "minutes": 15,
      "reason": "A quarter hour after class gives you time to pack up first."}),
    ("Point to a quarter past three",
     {"anchor_hour": 3, "anchor_minute": 15, "direction": "at", "hours": 0, "minutes": 0,
      "reason": "A quarter past three, coming right up."}),
]
# ========================================================================

NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}


def parse_direct(text):
    """Return (hour, minute) if the message is just a time or 'turn/go/point to <time>', else None."""
    t = text.lower().strip().rstrip("?.!")
    for w, n in NUM_WORDS.items():
        t = re.sub(rf"\b{w}\b", str(n), t)
    m = re.match(r"^(?:(?:turn|go|point|drive|move|head)\s+)?(?:to\s+)?(?:the\s+)?(.+)$", t)
    if not m:
        return None
    rest = m.group(1).strip().replace("o'clock", "").replace("oclock", "").strip()
    if rest in ("noon", "midnight", "12 noon"):
        return 12, 0
    m = re.match(r"^(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?$", rest)
    if m:
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        return (h, mi) if h <= 24 and mi < 60 else None
    m = re.match(r"^(half|quarter)\s+past\s+(\d{1,2})$", rest)
    if m:
        return int(m.group(2)), 30 if m.group(1) == "half" else 15
    m = re.match(r"^quarter\s+to\s+(\d{1,2})$", rest)
    if m:
        return (int(m.group(1)) - 2) % 12 + 1, 45
    return None


def clock_label(h, m):
    h = h % 12 or 12
    return f"{h}:{m:02d}"


# ---------------- LLM ----------------
_AFTER = {"type": "string", "enum": ["nothing", "yaw", "heading"]}
_HOUR, _MIN5 = {"type": "integer", "enum": list(range(1, 13))}, {"type": "integer", "enum": list(range(0, 60, 5))}
_MIN1 = {"type": "integer", "enum": list(range(0, 60))}


def _branch(name, props):
    props = {"skill": {"type": "string", "enum": [name]}, **props}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


# The grammar lets the model write ONLY one of these shapes, so it can't answer with free text.
SCHEMA = {"anyOf": [
    _branch("time_question", {          # reason first: the model "explains" before it picks numbers
        "reason": {"type": "string", "maxLength": 200},
        "anchor_hour": _HOUR, "anchor_minute": _MIN5,
        "direction": {"type": "string", "enum": ["before", "after", "at"]},
        "hours": {"type": "integer", "enum": list(range(0, 13))}, "minutes": _MIN5,
        "report_after": _AFTER}),
    _branch("turn_to", {"hour": _HOUR, "minute": _MIN1, "report_after": _AFTER}),
    _branch("show_text", {"text": {"type": "string", "minLength": 1, "maxLength": 40}, "report_after": _AFTER}),
    _branch("report", {"what": {"type": "string", "enum": ["yaw", "heading", "map", "status"]}}),
    _branch("scan", {}),
    _branch("cant_do", {"reason": {"type": "string", "maxLength": 150}}),
]}


def as_skill(a):
    """Time examples above are stored in the old shape; give them the skill fields, reason first."""
    if "skill" in a:
        return a
    return {"skill": "time_question", "reason": a["reason"],
            **{k: v for k, v in a.items() if k != "reason"}, "report_after": "nothing"}


reason_first = as_skill          # old name, still used by other scripts

SKILL_EXAMPLES = [
    ("Type Hi on the LED matrix and then tell me that it is done",
     {"skill": "show_text", "text": "Hi", "report_after": "nothing"}),
    ("scroll 'ME193 rocks' across the display",
     {"skill": "show_text", "text": "ME193 rocks", "report_after": "nothing"}),
    ("What is your yaw right now?", {"skill": "report", "what": "yaw"}),
    ("Turn to 3 and then tell me your heading",
     {"skill": "turn_to", "hour": 3, "minute": 0, "report_after": "heading"}),
    ("Where are the cards?", {"skill": "report", "what": "map"}),
    ("Look around and find your number cards", {"skill": "scan"}),
    ("Make me a sandwich", {"skill": "cant_do", "reason": "I'm a clock car, I can't make food."}),
    ("What will the weather be tomorrow?", {"skill": "cant_do", "reason": "I don't have weather data."}),
    ("python clock_send.py /status",
     {"skill": "cant_do", "reason": "That looks like a computer command, not a request for me."}),
]


# ---------------- typical-time table (Python, not the LLM) ----------------
# If a question names one of these and gives no time of its own, this time is used, whatever the LLM picked.
# (24-hour clock here so windows like "free from noon to 8 pm" can be checked.) Add your own freely.
TYPICAL = [   # (words to look for, hour, minute, reason if the LLM's reason doesn't fit)
    (("wake up", "get up"), 7, 0, "Seven is an easy, normal time to start the day."),
    (("breakfast",), 7, 30, "Half past seven leaves time to eat before the day gets going."),
    (("brunch",), 11, 0, "Brunch is a late-morning meal, and eleven is right in its sweet spot."),
    (("coffee break", "coffee"), 10, 30, "Mid-morning is the classic coffee break."),
    (("lunch",), 12, 30, "Half past twelve is a classic lunch time."),
    (("nap",), 14, 0, "Early afternoon is when energy dips, so it's the best time for a short nap."),
    (("afternoon snack", "snack"), 15, 30, "Mid-afternoon is a good time for a snack to bridge to dinner."),
    (("homework", "study", "studying"), 16, 0, "Late afternoon, after a break from class, is a good time to study."),
    (("morning run", "morning workout", "morning jog"), 7, 0, "Early morning is cool and quiet, good for a run."),
    (("gym", "workout", "work out", "exercise", "run", "jog", "go running"), 17, 30,
     "Late afternoon is when your body is warmed up and the day's work is done."),
    (("happy hour",), 17, 0, "Five o'clock is when happy hour usually starts."),
    (("dinner", "supper"), 18, 30, "Half past six is a normal dinner time, not too early and not too late."),
    (("walk the dog", "dog walk", "evening walk"), 19, 30, "An evening walk after dinner is good for you both."),
    (("movie", "movie night", "date night"), 19, 30, "Half past seven is a good evening start for a movie or a date."),
    (("relax", "watch tv", "tv"), 20, 30, "Half past eight is a good time to wind down."),
    (("go to bed", "bedtime", "bed", "go to sleep", "sleep"), 22, 30,
     "Around ten thirty gets you a full night's sleep before a normal morning."),
]
_TIME = r"(noon|midnight|\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)?)"


def _to24(txt, pm_hint=False):
    """'8 pm' -> 20:00, 'noon' -> 12:00, '8' -> 8 or 20 (pm_hint). Minutes of the day."""
    txt = txt.strip().lower().replace(".", "")
    if txt == "noon":
        return 12 * 60
    if txt == "midnight":
        return 0
    m = re.match(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", txt)
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    if ap == "pm" and h < 12:
        h += 12
    elif ap == "am" and h == 12:
        h = 0
    elif ap is None and pm_hint and h < 12:
        h += 12
    return h * 60 + mi


def typical_time(question):
    """(hour, minute, reason) from the table, or None if the question has its own time or no known activity."""
    q = " " + question.lower() + " "
    hit = None
    for words, h, m, why in TYPICAL:
        if any(re.search(rf"\b{re.escape(w)}\b", q) for w in words):
            hit = (h * 60 + m, why)
            break
    if not hit:
        return None
    t, why = hit
    win = re.search(rf"(?:from|between)\s+{_TIME}\s+(?:to|and|until|till)\s+{_TIME}", q)
    if win:                                   # free window: keep the usual time if it fits, else stay inside
        a = _to24(win.group(1))
        b = _to24(win.group(2), pm_hint=True)
        if b <= a:
            b += 12 * 60
        if not (a <= t <= b):
            t = min(max(t, a + 30), b - 30)
            why = "That's the closest normal time for it inside the free window."
        return t // 60, t % 60, why
    if re.search(rf"\b{_TIME[1:-1]}\b", q) and re.search(r"\d|noon|midnight", q):
        return None                           # the question has its own time (a 9 am meeting): the LLM handles it
    return t // 60, t % 60, why


_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
        "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
        "forty-five": 45, "ninety": 90}


def durations(question):
    """Total of the durations written in the question, in minutes ('3 hours', '30 minutes',
    'an hour and a half', 'half an hour'). 0 if none."""
    q = question.lower()
    total = 0
    if re.search(r"\bhalf an? hour\b", q):
        total += 30
        q = re.sub(r"\bhalf an? hour\b", " ", q)
    for n, unit in re.findall(r"\b(\d+(?:\.\d+)?|" + "|".join(sorted(_NUM, key=len, reverse=True)) +
                              r")\s*(hours?|hrs?|minutes?|mins?)\b", q):
        v = float(n) if n[0].isdigit() else _NUM[n]
        total += v * 60 if unit.startswith("h") else v
    if re.search(r"\bhours? and a half\b", q):
        total += 30
    return int(round(total))


def clock_times(question):
    """Clock times written in the question, as minutes on a 12-hour clock: '2 pm', '9am', 'at 6:30', 'noon',
    'ends at 5'. Durations like '3 hours' or '25 minutes' are not times."""
    q = question.lower()
    found = []
    for mt in re.finditer(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)\b"
                          r"|\b(\d{1,2}):(\d{2})\b"
                          r"|\b(?:at|by|until|till)\s+(\d{1,2})\b(?![:\d])(?!\s*(?:hours?|hrs?|minutes?|mins?|am|pm|a\.m|p\.m))"
                          r"|\b(noon|midnight)\b", q):
        if mt.group(1):
            h, m = int(mt.group(1)), int(mt.group(2) or 0)
        elif mt.group(4):
            h, m = int(mt.group(4)), int(mt.group(5))
        elif mt.group(6):
            h, m = int(mt.group(6)), 0
        else:
            h, m = 12, 0
        if 1 <= h <= 24 and m < 60:
            v = (h % 12) * 60 + m
            if v not in found:
                found.append(v)
    return found


CAPABILITIES = ("I can answer when-to questions, turn to a time, write on the LED matrix, "
                "report my yaw, heading or card map, or scan for the cards.")


def call_llm(question):
    """The LLM's raw JSON plan for one message."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for q, a in EXAMPLES + SKILL_EXAMPLES:
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": json.dumps(as_skill(a))}]
    msgs.append({"role": "user", "content": question})
    r = requests.post(LLM_URL, timeout=LLM_TIMEOUT, json={
        "messages": msgs,
        "temperature": LLM_TEMPERATURE,
        "max_tokens": 160,
        "response_format": {"type": "json_schema", "json_schema": {"name": "clock", "schema": SCHEMA}},
        "chat_template_kwargs": {"enable_thinking": False},
    })
    r.raise_for_status()
    d = r.json()
    LAST["timings"] = d.get("timings", {})
    out = json.loads(d["choices"][0]["message"]["content"])
    print(f"   LLM said: {out}")
    return out


LAST = {"timings": {}}           # llama-server's speed numbers for the last answer (compare_models.py reads them)


def quoted_text(question):
    """Text the user put in quotes ("Hi", 'ME193 rocks'), or None."""
    m = re.search(r"""(?:^|\s)["\u201c'\u2018]([^"\u201d'\u2019]{1,40})["\u201d'\u2019](?=\s|$|[.,!?])""", question)
    return m.group(1).strip() if m else None


TIME_WORDS = re.compile(r"\b(when|what time|time|wake|get up|leave|start|begin|bed|bedtime|sleep|nap|o'?clock|"
                        r"morning|afternoon|evening|night|tonight|today|tomorrow|noon|midnight|early|late|before|"
                        r"after|until|till|by|schedule|meeting|appointment|class|exam|flight|train|bus|alarm|"
                        r"hours?|minutes?|mins?|hrs?|half past|quarter)\b", re.I)


def about_time(question):
    """Is this message really about time? (A clock time, a time word, or an activity from the table.)
    Stops answers like '17 times 23' -> 1:00. Note: 'times' is not 'time'."""
    return bool(clock_times(question) or TIME_WORDS.search(question) or typical_time(question))


def ask_brain(question, out=None):
    """Ask the LLM which skill the message needs, check its answer, and return a plan:
       {"skill": "move", "h", "m", "say", "after"} | {"skill": "show_text", "text", "after"} |
       {"skill": "report", "what"} | {"skill": "scan"} | {"skill": "cant_do", "reason"}"""
    if out is None:
        out = call_llm(question)
    skill = out.get("skill")
    after = out.get("report_after", "nothing")
    if skill == "time_question" and not about_time(question):
        print("   check: the LLM picked a time, but the message isn't about time")
        return {"skill": "cant_do", "reason": "That doesn't sound like a question about time."}
    if skill == "time_question":
        h, m, say = time_answer(question, out)
        return {"skill": "move", "h": h, "m": m, "say": f"{clock_label(h, m)}: {say}", "after": after}
    if skill == "turn_to":
        h, m = int(out["hour"]), int(out["minute"])
        times = clock_times(question)
        if len(times) == 1 and times[0] != (h % 12) * 60 + m:      # copy check, like the anchor check
            print(f"   check: LLM said {clock_label(h, m)}, the message says {clock_label(times[0] // 60, times[0] % 60)}")
            h, m = times[0] // 60 or 12, times[0] % 60
        return {"skill": "move", "h": h, "m": m, "say": f"Going to {clock_label(h, m)}.", "after": after}
    if skill == "show_text":
        text = quoted_text(question) or str(out.get("text", ""))  # quotes in the message win: copied exactly
        text = "".join(ch for ch in text if 32 <= ord(ch) <= 126).strip()[:40]
        if not text:
            return {"skill": "cant_do", "reason": "I couldn't tell what text to show."}
        return {"skill": "show_text", "text": text, "after": after}
    if skill in ("report", "scan"):
        return {"skill": skill, "what": out.get("what", "status")}
    return {"skill": "cant_do", "reason": str(out.get("reason", "")).strip() or "That's outside what I can do."}


def ask_llm(question):
    """Old interface (start.py warm-up, test_llm.py): (hour, minute, say) for a time question."""
    plan = ask_brain(question)
    if plan["skill"] != "move":
        raise ValueError(f"not a time question: the LLM chose {plan['skill']}")
    say = plan["say"]
    return plan["h"], plan["m"], say.split(": ", 1)[1] if ": " in say else say


def time_answer(question, out):
    """Python checks and arithmetic for a time_question. Returns (hour, minute, explanation)."""
    ah, am = int(out["anchor_hour"]), int(out["anchor_minute"])
    direction = out["direction"]
    span_min = int(out["hours"]) * 60 + int(out["minutes"])
    fixed = False
    # check 1: if the question has exactly one clock time, that IS the anchor (the LLM sometimes does its own
    # arithmetic in the reason and then copies its wrong result, e.g. "3 hours before 2 pm, which is 4 pm")
    times = clock_times(question)
    if len(times) == 1 and times[0] != ((ah % 12) * 60 + am):
        print(f"   check: LLM anchored on {clock_label(ah, am)}, the question says {clock_label(times[0] // 60, times[0] % 60)}")
        ah, am = times[0] // 60 or 12, times[0] % 60
        fixed = True
    # check 2: one clock time + a duration in the question = pure arithmetic, so take both from the question.
    # (The LLM sometimes folds the offset into its anchor: "ends at 5, eat 30 min after" -> anchor 5:30, at.)
    dur = durations(question)
    if len(times) == 1 and dur:
        if dur != span_min or direction == "at":
            new_dir = direction if direction != "at" else ("after" if re.search(r"\bafter\b", question.lower()) else "before")
            print(f"   check: the question says {dur} min, using {new_dir} {clock_label(ah, am)} by {dur} min")
            span_min, direction = dur, new_dir
            fixed = True
    # check 3: a non-zero amount can't be "at" ("8 hours of sleep, up at 6:30" means before)
    if span_min and direction == "at":
        direction = "after" if re.search(r"\bafter\b", question.lower()) else "before"
        print(f"   check: LLM said 'at' with {span_min} min, using '{direction}'")
        fixed = True
    if fixed and re.search(r"\d|noon|midnight|o'clock|half past|quarter", str(out["reason"]).lower()):
        out["reason"] = ""                    # its reason quoted the wrong time; the "how" line explains it instead
    if direction == "at":
        span_min = 0
    sign = -1 if direction == "before" else 1
    total = ((ah % 12) * 60 + am + sign * span_min) % 720
    h, m = total // 60 or 12, total % 60
    typ = typical_time(question)
    if typ:
        th, tm, why = typ
        llm_min, typ_min = (h % 12) * 60 + m, (th % 12) * 60 + tm
        if min(abs(llm_min - typ_min), 720 - abs(llm_min - typ_min)) > 45:
            print(f"   table: LLM said {clock_label(h, m)}, using the usual time {clock_label(th, tm)} instead")
            h, m = th % 12 or 12, tm
            said = str(out["reason"])
            # keep the LLM's reason unless it names a time (it would contradict the new one)
            out["reason"] = why if re.search(r"\d|noon|midnight|o'clock|half past|quarter", said.lower()) else said
            return h, m, out["reason"].strip()
    if span_min:
        hrs, mins = divmod(span_min, 60)
        span = " ".join(p for p in (f"{hrs} h" if hrs else "", f"{mins} min" if mins else "") if p)
        how = f"{span} {direction} {clock_label(ah, am)}. "
    else:
        how = ""
    return h, m, (how + str(out["reason"]).strip()).strip()


# ---------------- Car (board server over HTTP) ----------------
def car_go(h, m):
    if DRY_RUN:
        print(f"   (dry run) would drive to {clock_label(h, m)}")
        time.sleep(1)
        return True, "dry run"
    r = requests.post(f"{BOARD_URL}/api/clock", json={"hour": h, "minute": m}, timeout=60)
    d = r.json()
    return d.get("ok", False), d.get("msg", "")


def matrix_show(text, loops=2):
    """Write text on the UNO Q's LED matrix. Returns (ok, seconds until it has finished scrolling)."""
    if DRY_RUN:
        print(f"   (dry run) would show {text!r}")
        return True, 0
    d = requests.post(f"{BOARD_URL}/api/matrix", json={"text": text, "loops": loops}, timeout=10).json()
    return d.get("ok", False), float(d.get("seconds", 0))


def report_text(what):
    """The answer to 'what is your yaw / heading / card map / status'."""
    try:
        if what == "yaw":
            s = requests.get(f"{BOARD_URL}/api/status", timeout=3).json()
            return f"My yaw is {s['yaw']:+.1f} degrees (gyro, + = left)."
        if what == "heading":
            d = requests.get(f"{BOARD_URL}/api/clock", timeout=3).json()
            hd = d["heading"] % 360
            h, m = int(hd // 30) or 12, int(round((hd % 30) * 2)) % 60
            return f"I'm pointing {hd:.0f} degrees clockwise from 12, about {clock_label(h, m)} on the clock."
        if what == "map":
            d = requests.get(f"{BOARD_URL}/api/cardmap", timeout=3).json()
            cards = d.get("cards") or {}
            if not cards:
                return "I don't have a card map yet. Ask me to scan for the cards."
            order = [k for k in ("12", "3", "6", "9") if k in cards]
            missing = [k for k in ("12", "3", "6", "9") if k not in cards]
            txt = "Card map: " + ", ".join(f"{k} at {cards[k]['deg']:.0f} degrees" for k in order)
            return txt + (f". Not found: {', '.join(missing)}." if missing else ".")
    except Exception as e:
        return f"couldn't reach the car: {e.__class__.__name__}"
    doing = f"working on: {busy['now']}" if busy["now"] else "idle"
    return f"{doing} | {car_status()} | {llm_status()} | {jobs.qsize()} waiting"


def car_scan(timeout=240):
    """Start the 360 card scan and wait for it to finish."""
    if DRY_RUN:
        print("   (dry run) would scan")
        return True
    requests.post(f"{BOARD_URL}/api/cardmap/scan", timeout=5)
    time.sleep(2)
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(f"{BOARD_URL}/api/status?since=999999999", timeout=5).json().get("task") == "idle":
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def car_status():
    try:
        d = requests.get(f"{BOARD_URL}/api/clock", timeout=3).json()
        return f"car: pointing at {d['heading']:.0f} deg from 12, last time {d['last']}, task {d['task']}"
    except Exception as e:
        return f"car: not reachable ({e.__class__.__name__})"


def llm_status():
    try:
        requests.get(LLM_URL.replace("/v1/chat/completions", "/health"), timeout=3).raise_for_status()
        return "LLM: ok"
    except Exception:
        return "LLM: not reachable"


# ---------------- MQTT ----------------
jobs = queue.Queue()
busy = {"now": None}


def make_client(name="clockcar-main"):
    cid = f"{name}-{random.randint(10000, 99999)}"      # unique name, so the broker doesn't kick us off
    try:
        return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid, transport=TRANSPORT)  # paho 2.x
    except AttributeError:
        return mqtt.Client(client_id=cid, transport=TRANSPORT)                                     # paho 1.x


client = make_client()


def reply(topic, text):
    print(f"-> [{topic}] {text}")
    client.publish(topic, text)


def on_connect(c, *args):
    c.subscribe(CMD_TOPIC)
    print(f"connected to {BROKER}, listening on {CMD_TOPIC}, replying on {REPLY_TOPIC}")


def on_disconnect(c, *args):
    print("MQTT connection dropped, reconnecting...")


def on_message(c, userdata, msg):
    raw = msg.payload.decode(errors="replace").strip()
    text, topic = raw, REPLY_TOPIC
    try:
        d = json.loads(raw)
        if isinstance(d, dict):
            text, topic = str(d.get("text", "")), str(d.get("reply") or REPLY_TOPIC)
    except ValueError:
        pass
    if not text:
        return
    print(f"<- {text}")
    cmd = text.lower().strip()
    if cmd == "/status":                      # answered right away, even while the car is moving
        doing = f"working on: {busy['now']}" if busy["now"] else "idle"
        reply(topic, f"{doing} | {car_status()} | {llm_status()} | {jobs.qsize()} waiting")
    elif cmd == "/stop":
        try:
            requests.post(f"{BOARD_URL}/api/stop", timeout=3)
        except Exception:
            pass
        while not jobs.empty():
            jobs.get_nowait()
        reply(topic, "stopped")
    elif cmd == "/set12":
        try:
            requests.post(f"{BOARD_URL}/api/clock/set12", timeout=3)
            reply(topic, "12 o'clock is now the direction the car is facing")
        except Exception as e:
            reply(topic, f"couldn't reach the car: {e.__class__.__name__}")
    else:
        jobs.put((text, topic))


def handle(text, topic):
    direct = parse_direct(text)
    if direct:                                # a plain time ("turn to 4:15") needs no LLM
        h, m = direct
        plan = {"skill": "move", "h": h, "m": m, "say": f"Going to {clock_label(h, m)}.", "after": "nothing"}
    else:
        try:
            t0 = time.time()
            plan = ask_brain(text)
            print(f"   LLM took {time.time() - t0:.1f} s, plan: {plan}")
        except Exception as e:
            reply(topic, f"Sorry, my brain (the LLM) isn't answering: {e.__class__.__name__}")
            return
    run_plan(plan, topic)


def run_plan(plan, topic):
    skill = plan["skill"]
    try:
        if skill == "move":
            reply(topic, plan["say"])
            ok, msg = car_go(plan["h"], plan["m"])
            if not ok:
                reply(topic, f"didn't finish ({msg})")
                return
        elif skill == "show_text":
            ok, secs = matrix_show(plan["text"])
            if not ok:
                reply(topic, "couldn't reach the LED matrix (is the sketch running?)")
                return
            reply(topic, f'Showing "{plan["text"]}" on the LED matrix.')
            time.sleep(min(secs, 30))         # "done" means it has finished scrolling
        elif skill == "report":
            reply(topic, report_text(plan["what"]))
            return                            # the answer is the reply
        elif skill == "scan":
            reply(topic, "Scanning for the cards, about a minute...")
            if not car_scan():
                reply(topic, "the scan didn't finish")
                return
            reply(topic, report_text("map"))
        else:
            reply(topic, f"I can't do that: {plan['reason']} {CAPABILITIES}")
            return
    except Exception as e:
        reply(topic, f"couldn't reach the car: {e.__class__.__name__}")
        return
    if plan.get("after") in ("yaw", "heading"):
        reply(topic, report_text(plan["after"]))
    reply(topic, "I am done")


def worker():
    while True:
        text, topic = jobs.get()
        busy["now"] = text
        try:
            handle(text, topic)
        finally:
            busy["now"] = None


if __name__ == "__main__":
    print(car_status())
    print(llm_status())
    threading.Thread(target=worker, daemon=True).start()
    client.on_connect = on_connect
    client.on_message = on_message
    client.on_disconnect = on_disconnect
    print(f"connecting to {BROKER}:{PORT} ...")
    client.connect(BROKER, PORT, keepalive=60)
    client.loop_forever()
