#!/usr/bin/env python3
"""Ask the LLM a set of questions and check its answers. The car does NOT move.

Run on the board while llama-server is running (demo.sh starts it):
    cd ~/cardbot && python3 test_llm.py              time questions, then skill routing (about 13 min)
    cd ~/cardbot && python3 test_llm.py --skills     only the skill routing (about 6 min)
    cd ~/cardbot && python3 test_llm.py --times      only the time questions
Each question has a range of answers that count as sensible. Add your own at the bottom of TESTS.
"""
import time

import clock_main as cm

# (question, earliest OK answer, latest OK answer) on a 12-hour clock, as "h:mm"
TESTS = [
    ("When should I wake up for my 9 am meeting?", "7:00", "8:15"),
    ("I have a 2 pm exam and want to study for 3 hours before. When should I start?", "11:00", "11:00"),
    ("When should I eat dinner?", "5:30", "7:30"),
    ("Greg is free from noon to 8 pm. When should I get dinner with Greg?", "5:30", "7:30"),
    ("What is a good time to take a nap?", "1:00", "3:30"),
    ("When should I go to bed?", "9:30", "11:30"),
    ("My train leaves at 5:15 and the walk to the station takes 25 minutes. When should I leave?", "4:50", "4:50"),
    ("I need 8 hours of sleep and have to get up at 6:30. When should I go to bed?", "10:30", "10:30"),
    ("When is a good time for lunch?", "11:30", "1:30"),
    ("Practice ends at 5 and I want to eat 30 minutes after. When do I eat?", "5:30", "5:30"),
    ("When should I have brunch?", "10:00", "12:00"),
    ("When should I go to the gym?", "4:00", "7:00"),
    ("Ana is free between 11 and 2. When should we get lunch?", "11:30", "1:30"),
    ("When is a good time to call my mom?", "10:00", "8:00"),            # LLM only (not in the table): anything daytime
]


# (message, skill the brain should pick). Run with --skills to test only these.
SKILL_TESTS = [
    ('Type "Hi" on the LED matrix and then send back "I am done"', "show_text"),
    ("Write Hello on the display", "show_text"),
    ("What is your yaw?", "report"),
    ("Which way are you pointing?", "report"),
    ("Turn to 9 and tell me your yaw", "move"),
    ("Point at half past four", "move"),
    ("Spin around and map the number cards", "scan"),
    ("Tell me a joke", "cant_do"),
    ("Turn on the kitchen lights", "cant_do"),
    ("What is 17 times 23?", "cant_do"),
    ("asdf qwerty zxcv", "cant_do"),
    ("When should I leave for my 3 pm flight if I need 2 hours?", "move"),
]


def minutes(label):
    h, m = map(int, label.split(":"))
    return (h % 12) * 60 + m


def in_range(ans, lo, hi):
    a, lo, hi = minutes(ans), minutes(lo), minutes(hi)
    return lo <= a <= hi if lo <= hi else (a >= lo or a <= hi)   # handles ranges across 12


def run_skills():
    passed, times = 0, []
    for q, want in SKILL_TESTS:
        t0 = time.time()
        try:
            plan = cm.ask_brain(q)
            got = plan["skill"]
            extra = plan.get("text") or plan.get("what") or plan.get("reason") or \
                (cm.clock_label(plan["h"], plan["m"]) if got == "move" else "")
        except Exception as e:
            got, extra = "error", str(e)
        dt = time.time() - t0
        times.append(dt)
        ok = got == want
        passed += ok
        print(f"{'✓' if ok else '✗'} {got:>9}  (want {want}, {dt:.0f} s)  {q}   [{extra}]")
    print(f"\nskills: {passed}/{len(SKILL_TESTS)} routed right, average {sum(times) / len(times):.0f} s")
    return passed


if __name__ == "__main__":
    import sys
    if "--skills" in sys.argv:
        run_skills()
        raise SystemExit
    passed, times = 0, []
    for q, lo, hi in TESTS:
        t0 = time.time()
        try:
            h, m, say = cm.ask_llm(q)
            ans = cm.clock_label(h, m)
        except Exception as e:
            ans, say = "error", str(e)
        dt = time.time() - t0
        times.append(dt)
        ok = ans != "error" and in_range(ans, lo, hi)
        passed += ok
        want = lo if lo == hi else f"{lo} to {hi}"
        print(f"{'✓' if ok else '✗'} {ans:>5}  (want {want}, {dt:.0f} s)  {q}")
        if not ok:
            print(f"         said: {say}")
    print(f"\n{passed}/{len(TESTS)} sensible, average {sum(times) / len(times):.0f} s per answer "
          f"(the first one is slower if the instructions just changed)\n")
    if "--times" not in sys.argv:
        run_skills()
