#!/usr/bin/env python3
"""Talk to the clock car exactly the way the ME193 brief says:
ws://test.mosquitto.org:8080, topic ME193/q/kabir/cmd. Replies come back on ME193/q/kabir/reply.

  python send_ws.py                  type messages at the > prompt (Ctrl+C to quit)
  python send_ws.py /status          send one message, print the replies, then exit

Standalone: needs only paho-mqtt (pip install paho-mqtt), not the rest of the project.
"""
import sys
import time

import paho.mqtt.client as mqtt

BROKER, PORT, TRANSPORT = "test.mosquitto.org", 8080, "websockets"
CMD_TOPIC = "ME193/q/kabir/cmd"
REPLY_TOPIC = "ME193/q/kabir/reply"
WAIT_S = 120

done = {"t": None}
one_shot = " ".join(sys.argv[1:]).strip()


def on_connect(cl, *a):
    cl.subscribe(REPLY_TOPIC)
    print(f"connected to ws://{BROKER}:{PORT}, sending to {CMD_TOPIC}")


def on_message(cl, u, m):
    text = m.payload.decode(errors="replace")
    print(f"\n  car: {text}")
    if one_shot and ("I am done" in text or "didn't finish" in text or " | " in text):
        done["t"] = time.time()
    elif not one_shot:
        print("> ", end="", flush=True)


try:
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport=TRANSPORT)   # paho 2.x
except AttributeError:
    c = mqtt.Client(transport=TRANSPORT)                                     # paho 1.x
c.on_connect = on_connect
c.on_message = on_message
c.connect(BROKER, PORT, keepalive=60)
c.loop_start()
time.sleep(2)                                    # let the subscribe go through first

if one_shot:
    print(f"> {one_shot}")
    t0 = time.time()
    c.publish(CMD_TOPIC, one_shot)
    while time.time() - t0 < WAIT_S and not (done["t"] and time.time() - done["t"] > 1):
        time.sleep(0.2)
    print(f"\n(took {done['t'] - t0:.0f} s)" if done["t"] else
          f"\n(no reply within {WAIT_S} s. Is demo.sh running on the board?)")
    c.loop_stop()
    sys.exit(0)

print('Try: /status | Type "Hi" on the LED matrix | turn to 4:30 | when should I go to bed?   (Ctrl+C to quit)')
try:
    while True:
        line = input("> ").strip()
        if line:
            c.publish(CMD_TOPIC, line)
except (KeyboardInterrupt, EOFError):
    pass
