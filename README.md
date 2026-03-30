# FaceEQ

Control audio playback with your head. No hands. No keyboard.

## What it does

| Head movement | Action |
|---|---|
| Turn left | Rewind |
| Turn right | Fast forward |
| Tilt up | Speed up |
| Tilt down | Slow down |

## Setup

1. Drop any `.mp3` file in this folder and name it `track.mp3`
2. Run:
```
.\run.bat FaceEQ
```

## Requirements

- Python 3.11
- Webcam
- ## Audio
Drop a `track.ogg` file in the folder (OGG format works best with pygame on Windows).

## Tips

- Stay centered in frame for best tracking
- Small movements — 30° yaw is full scrub speed
- The dead zone (±5° yaw, ±4° pitch) prevents drift when sitting still

## Hardware concept

A rotary encoder outputs pulses as it rotates — each pulse = a fixed position change.  
Your head works the same way: yaw angle maps directly to scrub position delta per frame.  
Pitch maps to playback speed — two axes, two controls, zero hardware.
