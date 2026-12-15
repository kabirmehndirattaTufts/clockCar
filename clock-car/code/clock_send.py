#!/usr/bin/env python3
"""Send messages to the clock car over MQTT and see its replies.

  python clock_send.py                       type messages at the > prompt (Ctrl+C to quit)
  python clock_send.py "turn to 3"           send one message, print the replies, then exit
"""
import sys
import time

from clock_main import BROKER, PORT, CMD_TOPIC, REPLY_TOPIC, make_client

WAIT_S = 120              # one-shot mode: how long to wait for the car's replies

done = {"t": None}


def on_message(cl, u, m):
    text = m.payload.decode(errors="replace")
    print(f"\n  car: {text}")
    finished = "I am done" in text or "didn't finish" in text or " | " in text   # " | " = a /status answer
    if one_shot and finished:
        done["t"] = time.time()
    elif not one_shot:
        print("> ", end="", flush=True)


one_shot = " ".join(sys.argv[1:]).strip()
c = make_client("clockcar-send")
c.on_connect = lambda cl, *a: (cl.subscribe(REPLY_TOPIC), print(f"connected to {BROKER}, sending to {CMD_TOPIC}"))
c.on_message = on_message
c.connect(BROKER, PORT, keepalive=60)
c.loop_start()
time.sleep(1.5)                                   # let the subscribe go through first

if one_shot:
    print(f"> {one_shot}")
    t0 = time.time()
    c.publish(CMD_TOPIC, one_shot)
    while time.time() - t0 < WAIT_S and not (done["t"] and time.time() - done["t"] > 1):
        time.sleep(0.2)
    if not done["t"]:
        print(f"\n(no 'I am done' within {WAIT_S} s. Is start.py running on the board?)")
    else:
        print(f"\n(took {done['t'] - t0:.0f} s)")
    c.loop_stop()
    sys.exit(0)

print("Try: /status | turn to 6:30 | what time should I wake up for my 9 am meeting?   (Ctrl+C to quit)")
try:
    while True:
        line = input("> ").strip()
        if line:
            c.publish(CMD_TOPIC, line)
except (KeyboardInterrupt, EOFError):
    pass
