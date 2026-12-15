#!/bin/bash
# Start the whole clock car on the board: sketch, car server, LLM and the MQTT/web brain.
# Run:  ~/cardbot/demo.sh        Stop: ~/cardbot/demo_stop.sh
# Then open http://127.0.0.1:5050 on the laptop (VS Code forwards the port).
# setsid: the car keeps running if the VS Code / SSH connection drops.
APP=user:playing-cards-final
D=$HOME/cardbot
mkdir -p $D/logs

echo "stopping anything already running..."
$D/demo_stop.sh quiet

echo "restarting the sketch..."
arduino-app-cli app stop $APP >/dev/null 2>&1
arduino-app-cli app start $APP >/dev/null 2>&1
sleep 3

echo "starting the car server (log: logs/car.log)..."
setsid nohup sg arduino-router -c "python3 -u $D/server.py" > $D/logs/car.log 2>&1 &
for i in $(seq 1 30); do
  curl -s -o /dev/null http://127.0.0.1:8000/api/clock && break
  sleep 1
done
curl -s -o /dev/null http://127.0.0.1:8000/api/clock && echo "  car server up" || echo "  car server NOT up, see logs/car.log"

echo "starting the LLM + MQTT brain + web page (log: logs/brain.log)..."
cd $D && setsid nohup python3 -u $D/start.py > $D/logs/brain.log 2>&1 &
for i in $(seq 1 60); do
  curl -s -o /dev/null http://127.0.0.1:5050/ && break
  sleep 1
done
curl -s -o /dev/null http://127.0.0.1:5050/ && echo "  brain up" || echo "  brain NOT up, see logs/brain.log"

echo
echo "All started. Open http://127.0.0.1:5050 and wait for 'LLM warm' (about 1 min)."
echo "Watch it live:  tail -f ~/cardbot/logs/brain.log      (Ctrl+C stops watching, not the car)"
