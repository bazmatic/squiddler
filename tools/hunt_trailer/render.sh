#!/bin/sh
# From the project root, using the training clip and the recordings in sources.json
set -eu
venv/bin/python -m tools.hunt_trailer.cut audio
venv/bin/python -m tools.hunt_trailer.cut full
ffmpeg -y -loglevel error -i demo-out/hunt-player/wide.mp4 -f f32le -ar 48000 -ac 2 -i demo-out/hunt-player/mix.raw -af volume=-2.6dB,aresample=192000,alimiter=limit=0.71:level=false:latency=true,aresample=48000 -c:v copy -c:a aac -b:a 256k -movflags +faststart -metadata title='Squiddler | The Hunt (Player Cut)' demo-out/hunt-player/Squiddler-The-Hunt-Player-Wide.mp4
