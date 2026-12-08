import ast
import json
import math
import os
import random
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

# ---------------------------------------------------------------- settings
CONTRAST, BRIGHTNESS, SATURATION = 1.08, 8, 1.15
UNSHARP_AMOUNT, UNSHARP_SIGMA = 1.35, 1.5
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
DETECTION_CONFIDENCE, TRACKING_CONFIDENCE = 0.7, 0.6
HISTORY = 5  # frames used to smooth fingers and gesture

JSON_PATH = Path(os.environ.get("GESTURE_DB_PATH", Path(__file__).resolve().parent / "gesture_db.json"))

# Colors (BGR)
ACCENT, WIN = (190, 220, 30), (55, 220, 160)
WHITE, MUTED = (245, 246, 242), (175, 185, 184)
PANEL, GRAY, OFF = (25, 30, 34), (38, 42, 43), (78, 82, 82)
FONT = cv2.FONT_HERSHEY_DUPLEX

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands


# ---------------------------------------------------------------- gesture database
def parse_key(key):
    if isinstance(key, str):
        s = key.strip()
        if len(s) == 5 and set(s) <= {"0", "1"}:
            return tuple(map(int, s))
        parts = [p.strip() for p in s.split(",")]
        if len(parts) == 5 and all(p in ("0", "1") for p in parts):
            return tuple(map(int, parts))
        if s.startswith(("(", "[")):
            key = ast.literal_eval(s)
    return tuple(key) if isinstance(key, (list, tuple)) else key


def to_bgra(img):
    # Normalize loaded images to BGRA. Keep black pixels in opaque images visible.
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 2:  # grayscale + alpha
        gray, alpha = img[:, :, 0], img[:, :, 1]
        img = np.dstack((gray, gray, gray, alpha))
    if img.shape[2] == 3:
        img = np.dstack((img, np.full(img.shape[:2], 255, dtype=np.uint8)))
    elif img.shape[2] != 4:
        return None
    return img


def load_gestures_db(path):
    path = Path(path).expanduser().resolve()
    items = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(items, dict):
        items = (items.get("gestures") or items.get("items")
                 or [{"key": k, **v} for k, v in items.items()])
    db = {}
    for item in items:
        img = item.get("image_path") or item.get("image")
        image = None
        if isinstance(img, str) and img.strip():
            image_path = Path(img).expanduser()
            candidates = ([image_path] if image_path.is_absolute() else
                          [path.parent / image_path, Path(__file__).resolve().parent / image_path,
                           Path.cwd() / image_path])
            checked = set()
            for candidate in candidates:
                candidate = candidate.resolve()
                if candidate in checked:
                    continue
                checked.add(candidate)
                loaded = cv2.imread(str(candidate), cv2.IMREAD_UNCHANGED)
                if loaded is not None:
                    image = to_bgra(loaded)
                    break
            if image is None:
                print(f"[WARN] Immagine non trovata per '{item['id']}': {img}")
        db[parse_key(item["key"])] = {"id": item["id"], "name": item["name"], "image": image}
    return db


# drawing helpers points on hand
def text(image, s, x, y, size, color=WHITE, t=1, align="l"):
    # align: l = left, c = centered on x, m = centered on x and y.
    (w, h), _ = cv2.getTextSize(s, FONT, size, t)
    x, y = (x - w // 2 if align in "cm" else x), (y + h // 2 if align == "m" else y)
    cv2.putText(image, s, (x, y), FONT, size, color, t, cv2.LINE_AA)


def panel(image, x, y, w, h, color=PANEL, alpha=0.88, accent=None):
    # Translucent rounded panel, drawn only on its own area (clipped to the frame).
    H, W = image.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = image[y0:y1, x0:x1]
    over, (rw, rh) = roi.copy(), (x1 - x0 - 1, y1 - y0 - 1)
    r = min(12, rw // 2, rh // 2)
    cv2.rectangle(over, (r, 0), (rw - r, rh), color, -1)
    cv2.rectangle(over, (0, r), (rw, rh - r), color, -1)
    for cx, cy in ((r, r), (rw - r, r), (r, rh - r), (rw - r, rh - r)):
        cv2.circle(over, (cx, cy), r, color, -1, cv2.LINE_AA)
    cv2.addWeighted(over, alpha, roi, 1 - alpha, 0, roi)
    if accent is not None:
        cv2.circle(image, (x0 + min(h // 4, 14), (y0 + y1) // 2), min(4, max(2, h // 9)),
                   accent, -1, cv2.LINE_AA)


_ICONS = {}


def get_icon(gesture, size):
    # Gesture icon resized to fit size x size (cached, so it is resized only once).
    if not gesture or gesture["image"] is None:
        return None
    key = (gesture["id"], size)
    if key not in _ICONS:
        img = gesture["image"]
        f = size / max(img.shape[:2])
        _ICONS[key] = cv2.resize(img, (max(1, round(img.shape[1] * f)),
                                       max(1, round(img.shape[0] * f))),
                                 interpolation=cv2.INTER_AREA)
    return _ICONS[key]


def overlay_rgba(image, icon, x, y):
    # Alpha-blend a BGRA icon onto the frame, clipping at the edges.
    h, w = icon.shape[:2]
    H, W = image.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    icon = icon[y0 - y:y1 - y, x0 - x:x1 - x]
    a = icon[:, :, 3:].astype(np.float32) / 255.0
    roi = image[y0:y1, x0:x1]
    roi[:] = (a * icon[:, :, :3] + (1 - a) * roi).astype(np.uint8)


def scaler(image, w_ref, h_ref, low):
    H, W = image.shape[:2]
    k = max(low, min(W / w_ref, H / h_ref))
    return k, lambda v: max(1, int(v * k))


# ---------------------------------------------------------------- finger HUD
def draw_finger_hud(image, fingers, gesture=None, hand=None):
    H, W = image.shape[:2]
    k, s = scaler(image, 416, 312, 0.65)
    m = s(14)

    # Header and shortcuts
    panel(image, m, s(9), s(126), s(25), PANEL, 0.82, ACCENT)
    text(image, "FINGER COUNTER", m + s(20), s(26), 0.34 * k)
    cw = s(112)
    cx = max(m, W - m - cw)
    panel(image, cx, s(9), cw, s(25), PANEL, 0.82)
    text(image, "S  Play   Q  Quit", cx + s(9), s(26), 0.31 * k)

    # Raised-finger counter with one bar per finger
    x, y = m, s(43)
    panel(image, x, y, s(110), s(72), PANEL, 0.88)
    text(image, "FINGERS RAISED", x + s(10), y + s(15), 0.29 * k, MUTED)
    text(image, str(sum(fingers)), x + s(9), y + s(52), 1.18 * k, WHITE, s(2))
    text(image, "/5", x + s(35), y + s(51), 0.38 * k, MUTED)
    for i, (up, name) in enumerate(zip(fingers, "TIMRP")):
        bx = x + s(58) + i * s(10)
        cv2.rectangle(image, (bx, y + s(34)), (bx + s(7), y + s(64)),
                      ACCENT if up else OFF, -1, cv2.LINE_AA)
        text(image, name, bx, y + s(68), 0.19 * k, MUTED)

    # Recognized gesture card
    gw, gh = s(145), s(57)
    gx, gy = max(m, W - m - gw), s(43)
    panel(image, gx, gy, gw, gh, PANEL, 0.9)
    icon = get_icon(gesture, s(30))
    if icon is not None:
        overlay_rgba(image, icon, gx + s(12), gy + (gh - icon.shape[0]) // 2)
    text(image, "RECOGNIZED GESTURE", gx + s(51), gy + s(17), 0.22 * k, MUTED)
    label = gesture["name"] if gesture else "Waiting"
    while label and cv2.getTextSize(label, FONT, 0.40 * k, 1)[0][0] > gw - s(59):
        label = label[:-1]
    text(image, label, gx + s(51), gy + s(37), 0.40 * k)
    cv2.line(image, (gx + s(51), gy + s(47)), (gx + gw - s(10), gy + s(47)), WIN, s(2), cv2.LINE_AA)

    # Brackets around the detected hand
    if hand:
        pts = np.array([(p.x * W, p.y * H) for p in hand.landmark]).astype(int)
        l, t = np.maximum(pts.min(0) - s(9), (2, s(38)))
        r, b = np.minimum(pts.max(0) + s(9), (W - 3, H - s(39)))
        c = s(12)
        for px, py, dx, dy in ((l, t, 1, 1), (r, t, -1, 1), (l, b, 1, -1), (r, b, -1, -1)):
            cv2.line(image, (px, py), (px + dx * c, py), ACCENT, s(2), cv2.LINE_AA)
            cv2.line(image, (px, py), (px, py + dy * c), ACCENT, s(2), cv2.LINE_AA)
        by = max(s(38), t - s(17))
        panel(image, l, by, s(105), s(16), PANEL, 0.86, WIN)
        text(image, "Hand detected", l + s(10), by + s(11), 0.24 * k)

    # Bottom hint
    hint, size = "Press S to play Rock, Paper, Scissors", 0.34 * k
    hw = cv2.getTextSize(hint, FONT, size, 1)[0][0]
    hx = max(m, (W - hw - s(22)) // 2)
    panel(image, hx, H - s(37), min(W - hx - m, hw + s(22)), s(27), (20, 38, 45), 0.91, ACCENT)
    text(image, hint, hx + s(11), H - s(15), size)


# ---------------------------------------------------------------- Rock Paper Scissors
class RPSGame:
    MOVES = {
        (0, 0, 0, 0, 0): "Rock",
        (1, 1, 1, 1, 1): "Paper",
        (0, 1, 1, 0, 0): "Scissors",
        (1, 1, 1, 0, 0): "Scissors",  # pollice leggermente aperto nelle forbici
    }
    BEATS = {"Rock": "Scissors", "Paper": "Rock", "Scissors": "Paper"}
    MAX_INVALID_RETRIES = 2

    def __init__(self):
        self.phase, self.t = None, 0.0  # phase None = game not running
        self.score, self.round = [0, 0], 1
        self.player = self.computer = self.outcome = None
        self.invalid_streak = 0

    @property
    def active(self):
        return self.phase is not None

    def _go(self, phase):
        self.phase, self.t = phase, time.monotonic()

    def start(self):
        if self.phase in (None, "final"):  # S also restarts from the final screen
            self.score, self.round = [0, 0], 1
            self.invalid_streak = 0
            self._go("countdown")

    def stop(self):
        self.phase = None
        self.invalid_streak = 0

    def update(self, fingers):
        age = time.monotonic() - self.t
        if self.phase == "countdown" and age >= 3:
            self._play(fingers)
        elif self.phase == "result" and age >= 1.5:
            if self.outcome == "invalid":
                if self.invalid_streak >= self.MAX_INVALID_RETRIES:
                    if self.round > 1 or sum(self.score) > 0:
                        self._go("final")
                    else:
                        self.stop()
                else:
                    self._go("countdown")
            elif self.round == 3:
                self._go("final")
            else:
                self.round += 1
                self._go("countdown")
        elif self.phase == "final" and age >= 3:
            self.stop()

    def _play(self, fingers):
        self.player = self.MOVES.get(fingers)
        self.computer = random.choice(list(self.BEATS))
        if self.player is None:
            self.outcome = "invalid"
            self.invalid_streak += 1
        else:
            self.invalid_streak = 0
            if self.player == self.computer:
                self.outcome = "tie"
            elif self.BEATS[self.player] == self.computer:
                self.outcome = "win"
                self.score[0] += 1
            else:
                self.outcome = "lose"
                self.score[1] += 1
        self._go("result")


MOVE_KEYS = {
    "Rock": (0, 0, 0, 0, 0),
    "Paper": (1, 1, 1, 1, 1),
    "Scissors": (0, 1, 1, 0, 0),
}
RESULT_TEXT = {
    "win": "YOU WON THE ROUND!",
    "lose": "COMPUTER WON THE ROUND",
    "tie": "TIE!",
    "invalid": "SHOW ROCK, PAPER OR SCISSORS",
}


def draw_rps_game(image, game, db, fingers=None):
    _, W = image.shape[:2]
    k, s = scaler(image, 832, 468, 0.55)
    cv2.convertScaleAbs(image, image, 0.38, 10)  # dim the camera view

    title = {"countdown": "1 - COUNTDOWN", "result": "2 - ROUND RESULT", "final": "3 - GAME OVER"}
    panel(image, s(18), s(15), s(190), s(30), (20, 45, 50), 0.95, ACCENT)
    text(image, title[game.phase], s(34), s(35), 0.38 * k)

    sx = (W - s(184)) // 2  # score bar
    panel(image, sx, s(54), s(184), s(48), GRAY, 0.93)
    for value, dx in ((game.score[0], 47), (game.score[1], 108)):
        text(image, str(value), sx + s(dx), s(89), 0.72 * k)
    text(image, "YOU", sx + s(20), s(73), 0.25 * k, MUTED)
    text(image, "-", sx + s(88), s(83), 0.42 * k, MUTED)
    text(image, "PC", sx + s(147), s(73), 0.25 * k, MUTED)

    rx, ry = W - s(150), s(19)  # round dots
    panel(image, rx, ry, s(132), s(25), GRAY, 0.85)
    text(image, "ROUND", rx + s(10), ry + s(17), 0.22 * k, MUTED)
    for i in range(3):
        cv2.circle(image, (rx + s(80 + i * 16), ry + s(12)), s(4),
                   ACCENT if i < game.round else OFF, -1, cv2.LINE_AA)

    if game.phase == "countdown":
        draw_countdown(image, game, k, s, fingers)
    elif game.phase == "result":
        draw_result(image, game, db, k, s)
    else:
        draw_final(image, game, k, s)


def draw_countdown(image, game, k, s, fingers=None):
    H, W = image.shape[:2]
    left = max(0.0, 3 - (time.monotonic() - game.t))
    c, r = (W // 2, int(H * 0.56)), s(52)
    cv2.circle(image, c, r, (40, 48, 51), s(7), cv2.LINE_AA)
    cv2.ellipse(image, c, (r, r), -90, 0, int(120 * left), ACCENT, s(7), cv2.LINE_AA)
    text(image, str(min(3, int(left) + 1)), c[0], c[1], 1.65 * k, WHITE, s(2), "m")

    detected = RPSGame.MOVES.get(fingers)
    msg = f"DETECTED: {detected.upper()}" if detected else "SHOW YOUR HAND (ESC TO EXIT)"
    bw = min(W - s(36), max(s(230), cv2.getTextSize(msg, FONT, 0.30 * k, 1)[0][0] + s(32)))
    panel(image, (W - bw) // 2, c[1] + r + s(12), bw, s(27), (24, 29, 34), 0.88, WIN if detected else None)
    text(image, msg, W // 2, c[1] + r + s(30), 0.30 * k, WIN if detected else WHITE, align="c")


def draw_result(image, game, db, k, s):
    H, W = image.shape[:2]
    cw, ch, gap = s(150), s(112), s(22)
    left, top = (W - (2 * cw + gap)) // 2, int(H * 0.31)
    winner = {"win": 0, "lose": 1}.get(game.outcome)
    for i, (owner, move) in enumerate((("YOU", game.player), ("COMPUTER", game.computer))):
        x, won = left + i * (cw + gap), i == winner
        panel(image, x, top, cw, ch, (25, 55, 48) if won else GRAY, 0.95, WIN if won else None)
        text(image, owner, x + s(12), top + s(20), 0.24 * k, MUTED)
        icon, c = get_icon(db.get(MOVE_KEYS.get(move)), s(62)), (x + cw // 2, top + s(58))
        if icon is not None:
            overlay_rgba(image, icon, c[0] - icon.shape[1] // 2, c[1] - icon.shape[0] // 2)
        else:
            text(image, "?", c[0], c[1], 1.2 * k, MUTED, s(2), "m")
        text(image, (move or "NONE").upper(), x + s(10), top + ch - s(12), 0.31 * k)

    bw = min(W - s(32), s(300))
    panel(image, (W - bw) // 2, top + ch + s(12), bw, s(35),
          (25, 105, 78) if game.outcome == "win" else (35, 44, 46), 0.96,
          WIN if game.outcome == "win" else None)
    text(image, RESULT_TEXT[game.outcome], W // 2, top + ch + s(35), 0.36 * k, align="c")
    text(image, f"SCORE  {game.score[0]} - {game.score[1]}", W // 2, top + ch + s(68),
         0.30 * k, MUTED, align="c")


def draw_final(image, game, k, s):
    H, W = image.shape[:2]
    you, pc = game.score
    title = "YOU WON THE GAME!" if you > pc else "THE COMPUTER WON" if you < pc else "THE GAME IS A TIE"
    cw = min(W - s(40), s(350))
    x, y = (W - cw) // 2, int(H * 0.31)
    panel(image, x, y, cw, s(142), (40, 43, 42), 0.96, ACCENT)
    text(image, title, W // 2, y + s(42), 0.45 * k, align="c")
    text(image, f"{you} - {pc}", W // 2, y + s(91), 1.15 * k, ACCENT, s(2), "c")
    text(image, "YOU", W // 2 - s(70), y + s(117), 0.23 * k, MUTED, align="c")
    text(image, "COMPUTER", W // 2 + s(70), y + s(117), 0.23 * k, MUTED, align="c")
    hint = "Press S to play again"
    hw = cv2.getTextSize(hint, FONT, 0.29 * k, 1)[0][0] + s(40)
    panel(image, (W - hw) // 2, y + s(158), hw, s(28), (24, 45, 50), 0.92, ACCENT)
    text(image, hint, W // 2, y + s(177), 0.29 * k, align="c")


# ---------------------------------------------------------------- recognition
def distance(a, b):
    return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))


def raise_fingers(hand, label=None):
    # (thumb, index, middle, ring, pinky) as 0/1. Fingers are 'up' when the tip is
    # farther from the wrist than the middle joint, so it works at any hand orientation.
    lm = hand.landmark
    thumb = lm[4].x < lm[3].x if label == "Right" else lm[4].x > lm[3].x
    return (int(thumb), *(int(distance(lm[0], lm[t]) > distance(lm[0], lm[t - 2]))
                          for t in (8, 12, 16, 20)))


def recognize_gesture(f, lm, db):
    palm = max(distance(lm[0], lm[9]), 1e-6)
    special = None
    if distance(lm[4], lm[8]) / palm < 0.25 and f[2:] in ((1, 1, 1), (0, 0, 0)):
        special = "OK" if f[2] else "PINCH"
    elif f in ((1, 1, 0, 0, 0), (0, 1, 0, 0, 0)) and \
            abs(lm[8].x - lm[5].x) > abs(lm[8].y - lm[5].y):
        special = "POINT_RIGHT" if lm[8].x > lm[5].x else "POINT_LEFT"
    elif f == (1, 0, 0, 0, 0) and lm[4].y > lm[0].y:
        special = "THUMBS_DOWN"
    elif f == (1, 1, 1, 1, 1) and distance(lm[12], lm[16]) > 1.8 * distance(lm[8], lm[12]):
        special = "VULCAN"
    return db.get(special) or db.get(f)


def enhance_image(frame):
    img = cv2.convertScaleAbs(frame, alpha=CONTRAST, beta=BRIGHTNESS)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = CLAHE.apply(lab[:, :, 0])
    hsv = cv2.cvtColor(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = cv2.convertScaleAbs(hsv[:, :, 1], alpha=SATURATION)
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    blurred = cv2.GaussianBlur(img, (0, 0), UNSHARP_SIGMA)
    return cv2.addWeighted(img, UNSHARP_AMOUNT, blurred, 1 - UNSHARP_AMOUNT, 0)


def vote(history):
    # Most frequent value among the last frames (smooths out flicker).
    return Counter(history).most_common(1)[0][0] if history else None



def main():
    db = load_gestures_db(JSON_PATH)
    by_id = {g["id"]: g for g in db.values()}
    game = RPSGame()
    finger_hist, gesture_hist = deque(maxlen=HISTORY), deque(maxlen=HISTORY)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    with mp_hands.Hands(max_num_hands=1, model_complexity=0,
                        min_detection_confidence=DETECTION_CONFIDENCE,
                        min_tracking_confidence=TRACKING_CONFIDENCE) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            image = cv2.flip(enhance_image(frame), 1)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)

            hand = (results.multi_hand_landmarks or [None])[0]
            fingers = gesture = None
            if hand:
                label = results.multi_handedness[0].classification[0].label
                fingers = raise_fingers(hand, label)
                gesture = recognize_gesture(fingers, hand.landmark, db)
                mp_drawing.draw_landmarks(image, hand, mp_hands.HAND_CONNECTIONS)
            finger_hist.append(fingers)
            gesture_hist.append(gesture and gesture["id"])
            fingers, gesture = vote(finger_hist), by_id.get(vote(gesture_hist))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("s"), ord("S")):
                game.start()
            elif key == 27 and game.active:  # ESC per uscire dal gioco
                game.stop()
            game.update(fingers)

            if game.active:
                draw_rps_game(image, game, db, fingers)
            else:
                draw_finger_hud(image, fingers or (0,) * 5, gesture, hand)
            cv2.imshow("Finger Counter", image)

            if key in (ord("q"), ord("Q")):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()