# The Hunt

Run `sh tools/hunt_trailer/render.sh` from the project root with the game dependencies installed and FFmpeg on PATH. This produces a 46-second 1080p player cut in `demo-out/hunt-player/`. For a silent framing preview run `venv/bin/python -m tools.hunt_trailer.cut preview`.

The original footage stays local. The opening uses `demo-out/promo/train/inchworm-demo.mp4`. In `demo-out/hunt-player/sources.json`, map the starting level of each recording to a filename inside `~/Squiddler/Recordings`. For example:

```json
{"11": "campaign.mp4", "15": "flock.mp4", "16": "spotlights.mp4", "20": "gates.mp4"}
```

The camera paths and in-points in `cut.py` are specific to the original takes. Adjust them for replacement footage. Each shot specifies the recording key, start time, duration in seconds and camera keys. The music and final mix assume a 46-second timeline.
