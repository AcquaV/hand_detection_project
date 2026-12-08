# Finger Counter & Rock, Paper, Scissors

A Python **Computer Vision** application powered by **OpenCV** and **MediaPipe Hands** for real-time finger counting, custom gesture recognition, and an interactive **Rock, Paper, Scissors** mini-game against the computer.

---

## Key Features

* **Orientation-independent finger counting:** calculates raised fingers (`0–5`) by comparing 3D distances between hand landmarks, working reliably even when the hand is tilted or rotated.
* **Customizable gesture database (`gesture_db.json`):** recognizes 17 different gestures (finger combinations and special poses such as *OK*, *Pinch*, *Vulcan Salute*, *Thumbs Down*, and *Point Left/Right*) mapped to custom names and PNG icons.
* **Anti-flicker stabilization:** uses a sliding window over the last 5 frames (*majority voting*) to prevent jittery readings.
* **Rock, Paper, Scissors mini-game:** best-of-3 match against the PC featuring an animated countdown, real-time move detection, invalid-round handling, and a final score summary screen.
* **Adaptive HUD:** graphical overlay that scales dynamically based on the webcam frame resolution.

---

## Controls

| Key | Mode / Context | Action |
| :--- | :--- | :--- |
| **`S`** | Finger Counter HUD / Game Over | Starts a new 3-round *Rock, Paper, Scissors* match (or restarts after the final score screen) |
| **`ESC`** | Active Game | Aborts the current match and returns immediately to the Finger Counter HUD |
| **`Q`** | Any | Quits the application and releases the webcam |
| **`X` (Window button)** | Any | Closes the window and safely terminates the script |

---

## Supported Gestures

Finger combinations follow the order **`T, I, M, R, P`** (**T**humb, **I**ndex, **M**iddle, **R**ing, **P**inky), where `1` = extended and `0` = closed.

### Finger-Count & Pose Gestures

| Key (`T,I,M,R,P`) | Gesture Name | ID | How to Perform |
| :--- | :--- | :--- | :--- |
| `0,0,0,0,0` | Rock / Fist | `ROCK` | All five fingers closed into a fist *(valid RPS move)* |
| `1,1,1,1,1` | Paper / Open Hand | `PAPER` | All five fingers open and spread *(valid RPS move)* |
| `0,1,1,0,0` | Scissors / Victory | `SCISSORS` | Index and middle fingers extended *(valid RPS move; also works with relaxed thumb in-game)* |
| `0,1,0,0,0` | One / Index Finger Up | `ONE` | Only the index finger extended vertically |
| `0,1,1,1,0` | Three | `THREE` | Index, middle, and ring fingers extended |
| `0,1,1,1,1` | Four | `FOUR` | Index, middle, ring, and pinky fingers extended |
| `1,0,0,0,0` | Thumbs Up | `THUMBS_UP` | Only the thumb extended upward |
| `0,0,0,0,1` | Pinky Up | `PINKY` | Only the pinky finger extended |
| `1,0,0,0,1` | Shaka / Call Me | `SHAKA` | Thumb and pinky extended, middle three closed |
| `0,1,0,0,1` | Horns / Rock | `ROCK_ON` | Index and pinky extended, thumb and middle fingers closed |
| `1,1,0,0,1` | I Love You / Spider-Man | `SPIDERMAN` | Thumb, index, and pinky extended |

### Geometric / Directional Gestures

| DB Key | Gesture Name | ID | How to Perform |
| :--- | :--- | :--- | :--- |
| `THUMBS_DOWN` | Thumbs Down | `THUMBS_DOWN` | Only the thumb extended, pointing downward below the wrist |
| `POINT_RIGHT` | Point Right | `POINT_RIGHT` | Index finger extended horizontally to the right |
| `POINT_LEFT` | Point Left | `POINT_LEFT` | Index finger extended horizontally to the left |
| `OK` | OK Gesture | `OK` | Thumb and index fingertips touching in a circle, other three fingers up |
| `PINCH` | Pinch | `PINCH` | Thumb and index fingertips touching, other three fingers closed |
| `VULCAN` | Vulcan Salute | `VULCAN` | All five fingers extended with a wide V-gap between middle and ring fingers |

---

## Project Structure

```text
├── main.py              # Main script (hand tracking, HUD, and game logic)
├── gesture_db.json      # Gesture definitions and icon file paths
└── assets/              # Transparent PNG icons for each gesture
    ├── sasso.png
    ├── carta.png
    ├── forbice.png
    └── ...