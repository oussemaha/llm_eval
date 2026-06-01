#!/bin/bash

# Name of the tmux session
SESSION="llm_framework"

# Check if the session already exists
tmux has-session -t $SESSION 2>/dev/null

if [ $? -eq 0 ]; then
    echo "Session $SESSION already exists. Attaching..."
    tmux attach-session -t $SESSION
    exit 0
fi

# Start a new tmux session (Terminal 1)
# -d prevents tmux from immediately attaching to the terminal
tmux new-session -d -s $SESSION -n "vllm-serve"

# Send commands to Terminal 1
tmux send-keys -t $SESSION:0 "conda activate vllm_mineru" C-m
tmux send-keys -t $SESSION:0 "vllm serve Qwen/Qwen3-VL-8B-Instruct --port 2000 --host 127.0.0.1 --gpu-memory-utilization 0.75 --max-model-len 64000 --enable-prefix-caching" C-m

# Create Terminal 2 (Window 1)
tmux new-window -t $SESSION:1 -n "mineru-server"
tmux send-keys -t $SESSION:1 "conda activate vllm_mineru" C-m
tmux send-keys -t $SESSION:1 "sleep 60" C-m
tmux send-keys -t $SESSION:1 "mineru-vllm-server --gpu-memory-utilization 0.25" C-m

# Create Terminal 3 (Window 2)
tmux new-window -t $SESSION:2 -n "mineru-api"
tmux send-keys -t $SESSION:2 "conda activate vllm_mineru" C-m
tmux send-keys -t $SESSION:2 "mineru-api" C-m

# Create Terminal 4 (Window 3)
tmux new-window -t $SESSION:3 -n "eval-main"
tmux send-keys -t $SESSION:3 "conda activate archi_v3" C-m
tmux send-keys -t $SESSION:3 "cd ~/llm_eval" C-m
# Added a small sleep to ensure servers have a moment to initialize before eval starts
tmux send-keys -t $SESSION:3 "sleep 5 && python3 main.py" C-m

# Attach to the created tmux session
tmux attach-session -t $SESSION
