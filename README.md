# Hand Gesture Recognition and Rock, Paper, Scissors

Real-time hand gesture recognition with a webcam, built with **OpenCV** and **MediaPipe Hands**.
It counts raised fingers, recognizes **17 gestures**, and includes a best-of-three **Rock, Paper, Scissors** game against the computer.

[Demo video](https://youtu.be/Lc0nyx4h4Q4)

## Features

- Finger counting (0 to 5) that works at any hand orientation (tilted, rotated, left or right hand)
- 17 gestures with names and icons loaded from `gesture_db.json`
- Rock, Paper, Scissors game with countdown, live move preview, and score
- Smoothing over the last 5 frames to avoid flickering
- HUD that scales with the webcam resolution

## Setup

```bash
pip install opencv-python mediapipe numpy
python Finger_reader.py
```

Requirements: Python, a webcam, and a MediaPipe version that still includes the legacy `mp.solutions` API (the 0.10.x releases do).

Keep `Finger_reader.py`, `gesture_db.json` and the `assets/` folder in the same directory.

## Controls

| Key | Action |
| --- | --- |
| `S` | Start the game (also restarts it from the final screen) |
| `ESC` | Leave the game and go back to the finger counter |
| `Q` | Quit the program (closing the window works too) |

## Game rules

Three rounds. Each round starts with a 3 second countdown: show **Rock**, **Paper** or **Scissors** to the camera.
The move detected when the countdown ends is compared with a random choice of the computer.
If no valid move is detected, the round is replayed; too many invalid rounds in a row (`MAX_INVALID_RETRIES`) end the game.

## Gestures

The five numbers are thumb, index, middle, ring, pinky (1 = raised).

| Gesture | How to do it |
| --- | --- |
| Rock / Fist | `0,0,0,0,0` closed fist |
| Paper / Open Hand | `1,1,1,1,1` all fingers raised |
| Scissors / Victory | `0,1,1,0,0` index and middle raised (a slightly open thumb also works in the game) |
| One | `0,1,0,0,0` only the index raised |
| Three | `0,1,1,1,0` index, middle, ring |
| Four | `0,1,1,1,1` four fingers, thumb folded |
| Thumbs Up | `1,0,0,0,0` only the thumb raised |
| Pinky Up | `0,0,0,0,1` only the pinky raised |
| Shaka / Call Me | `1,0,0,0,1` thumb and pinky |
| Horns / Rock | `0,1,0,0,1` index and pinky |
| I Love You / Spider-Man | `1,1,0,0,1` thumb, index, pinky |
| Thumbs Down | thumb only, with its tip below the wrist |
| Point Right / Point Left | index (thumb optional) pointing sideways, as seen on screen |
| OK | thumb and index tips touching, other three fingers raised |
| Pinch | thumb and index tips touching, other three fingers closed |
| Vulcan Salute | all fingers raised, with a clear gap between middle and ring finger |

## How it works

1. `enhance_image()` improves the frame (contrast, CLAHE on the lightness channel, saturation, unsharp mask).
2. MediaPipe Hands finds the 21 landmarks of one hand.
3. `raise_fingers()` decides which fingers are up using 3D distances: fingertips farther from the wrist than the middle joint, and the thumb tip farther from the pinky base than its own joint.
4. `recognize_gesture()` looks up the finger tuple in the database and applies geometric rules for OK, Pinch, Point, Thumbs Down and Vulcan.
5. A majority vote over the last 5 frames (`HISTORY`) gives a stable result for the HUD and the game.

## Add your own gesture

Add an entry to `gesture_db.json`:

```json
"0,1,0,1,0": {
    "id": "MY_GESTURE",
    "name": "My Gesture",
    "image": "assets/my_gesture.png"
}
```

Keys are `thumb,index,middle,ring,pinky`. Gestures that need geometry (like OK or Point Left) use a name as key and a rule in `recognize_gesture()`.

## Project files

```
Finger_reader.py   main program
gesture_db.json    gesture names, ids and icon paths
assets/            PNG icons for each gesture
```

## Credits

- Based on [d-kleine/finger_counter_webcam](https://github.com/d-kleine/finger_counter_webcam)
- [OpenCV](https://opencv.org/) and [MediaPipe Hands](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- Built with the help of generative AI tools, described in the project report

Author: Vincenzo Acquaviva, [4EISA] Image Processing, Lab 4
