#!/bin/bash
# Stop everything demo.sh started.
pkill -f "$HOME/cardbot/start.py"
pkill -f "llama.cpp/build/bin/llama-server"
pkill -f "$HOME/cardbot/server.py"
pkill -f "python3 -u $HOME/cardbot/server.py"
pkill -f "python3 ~/cardbot/server.py"
sleep 1
[ "$1" = "quiet" ] || echo "stopped the car server, LLM and brain"
