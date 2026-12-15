# Clock Car

A small robot car that answers scheduling questions by turning to the time, like the hour hand of a clock. A 0.8B-parameter LLM (Qwen3.5-0.8B) runs entirely on the car's Arduino UNO Q, with no cloud. Four number cards (12, 3, 6, 9) sit around the car; a small CNN finds them with the camera, so the car can map where they really are and lock its heading before each turn.

ME193 final project, Tufts University. Kabir Mehndiratta.

Ask it *"When should I wake up for my 9 am meeting?"* over MQTT and it replies `7:30: 1 h 30 min before 9:00`, turns to 7:30, and sends `I am done`.

![Architecture](docs/diagrams/D1_architecture.png)

## How it works

1. A message arrives on MQTT topic `ME193/q/kabir/cmd` (broker `test.mosquitto.org`) or from the clock web page.
2. The LLM picks one skill and writes JSON. A grammar only allows valid JSON: one of 6 skills, hours 1 to 12, and so on.
3. Python checks the JSON: the anchor time against the question, the direction, the amount, a table of typical times, and whether the message is about time at all.
4. The car turns: a gyro turn to the nearest card, a camera lock on that card, then a short turn to the target.
5. The reply goes back on `ME193/q/kabir/reply`, ending with `I am done`. `/status` answers at any time.

![From a message to an action](docs/diagrams/D2_llm_flow.png)

**Skills:** answer a time question, turn to a time, write text on the LED matrix, report yaw, heading or the card map, scan the cards, and refuse anything else ("I can't do that").

## Results

| Test | Result |
| --- | --- |
| Time questions (`test_llm.py`) | 14/14 sensible; 10 right from the model alone, 4 fixed by the Python checks |
| Skill routing (`test_llm.py --skills`) | 12/12 |
| Brief's example over `ws://test.mosquitto.org:8080` | "Hi" on the matrix, then `I am done`, in 17 s |
| Speed on the UNO Q | commands 8 to 22 s, scheduling questions 37 to 47 s with the camera running |
| Turning to a card, then locking on it | 0.2 to 0.8 degrees |

Model comparison (offline, same prompt, same checks, 26 tests):

| Model | Size | Model alone | With checks | Seconds per answer on the UNO Q |
| --- | --- | --- | --- | --- |
| Qwen3.5-0.8B Q4_0 (used) | 507 MB | 24/26 | 26/26 | 31 (measured) |
| Qwen3.5-2B Q4_K_M | 1281 MB | 24/26 | 26/26 | about 65 (estimated) |
| Llama 3.2 1B Q4_K_M | 808 MB | 16/26 | 18/26 | about 17 (estimated) |

## Hardware

| Part | Notes |
| --- | --- |
| Arduino UNO Q (4 GB) | Linux side runs everything; the STM32 drives the motors, reads the gyro and drives the 8x13 LED matrix |
| 2 x Cytron Maker Drive | Left side (FL, RL) and right side (FR, RR) |
| 4 yellow DC motors | Skid steering |
| MPU-6050 | I2C, gyro Z at 200 Hz |
| USB camera | 640x480 |
| 5 V battery | Powers the UNO Q over USB-C |
| 6 V battery | Powers the motors only; grounds joined |
| 4 number cards | 12, 3, 6, 9, about 6 in from the car |

![Wiring](docs/diagrams/D5_wiring.png)

## Files

All the Python lives in one folder, `code/`, because the board and the laptop both run it from a flat folder (`~/cardbot/` on the board).

| File | Runs on | What it does |
| --- | --- | --- |
| `sketch/sketch.ino` | UNO Q microcontroller | Motors, gyro filter, LED matrix font, RPC calls |
| `server.py` | UNO Q | Car server: driving, turns, camera, web pages on port 8000 |
| `cards.py` | UNO Q | Card data collection sweeps and the crop review page |
| `detect.py` | UNO Q | Sliding-window card detector (ONNX through OpenCV) |
| `clockmap.py` | UNO Q | 360 scan, card map, lock-then-turn, `/frame.jpg` |
| `carmodel.py` | UNO Q | Turn model learned from calibration runs |
| `clock_main.py` | UNO Q | LLM prompt, grammar, Python checks, skills, MQTT |
| `start.py` | UNO Q or laptop | Starts llama-server, the brain and the clock web page on port 5050 |
| `index.html` | UNO Q | Car controls page |
| `demo.sh`, `demo_stop.sh` | UNO Q | Start or stop everything |
| `test_llm.py` | UNO Q or laptop | The 14 time tests and 12 skill tests |
| `cards.onnx`, `cards_labels.json` | UNO Q | The trained card network |
| `train_cards.py` | Laptop | Trains the card CNN, exports `cards.onnx` |
| `gradcam_cards.py` | Laptop | Grad-CAM heat maps and the sweep video |
| `compare_models.py` | Laptop | The offline model comparison and its chart |
| `bench_laptop.py` | Laptop | Laptop speed numbers for the UNO Q vs laptop table |
| `send_ws.py` | Laptop | Talk to the car over `ws://test.mosquitto.org:8080` |
| `clock_send.py` | Laptop | Same, using the settings in `clock_main.py` |

## Set it up

**On the UNO Q**

1. Build llama.cpp:
   ```bash
   git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
   cd ~/llama.cpp && cmake -B build -DLLAMA_CURL=OFF && cmake --build build -j 4 --target llama-server
   ```
2. Put the model at `~/models/Qwen3.5-0.8B-Q4_0.gguf` (a Q4_0 GGUF of [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), about 0.5 GB).
3. Copy everything in `code/` to `~/cardbot/` and install the packages: `pip install -r requirements-board.txt`.
4. Make an App Lab app (this project used `user:playing-cards-final`), put `sketch/sketch.ino` in its `sketch/` folder and upload it. If your app has another name, change `APP=` in `demo.sh`.
5. Run `~/cardbot/demo.sh`, then open `http://<board ip>:5050`. The first start takes about a minute while the LLM reads its instructions; after that it loads from a saved cache.
6. Set the car in the middle of the cards and press **Scan for cards** once.

**On the laptop**

```powershell
pip install -r requirements-laptop.txt
python send_ws.py /status
python send_ws.py "When should I wake up for my 9 am meeting?"
```

**Retrain the card network** (optional): collect sweeps with the Collect page, download the zip from the Review page, then run `python train_cards.py --data cards.zip` and copy `cards.onnx` and `cards_labels.json` to the board.

## Limitations

- Scheduling answers take 37 to 47 s on the board while the camera runs.
- The model alone still guesses outside its domain; Python checks catch the cases tested, but not every possible one.
- The cards fix the heading, not the position: after many turns the car drifts off the center.
- Times far from a card rely on the gyro alone and can be 2 to 5 degrees off.
- One room, one card design, cards about 6 in away.

## Credits

- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) and [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (Apache 2.0).
- The LED matrix font in `sketch.ino` is the 5x7 font from the Adafruit GFX Library (BSD license).
