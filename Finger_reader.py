import cv2
import json
import os
from pathlib import Path
import mediapipe as mp
import numpy as np
import random
import time

# Image enhancement parameters
CONTRAST = 1.08
BRIGHTNESS = 8
SATURATION = 1.15
UNSHARP_AMOUNT = 1.35
UNSHARP_THRESHOLD = -0.35
UNSHARP_SIGMA = 1.5
CLAHE_CLIP_LIMIT = 2.0
CLAHE_GRID_SIZE = (8, 8)

#detection parameters
DETECTION_CONFIDENCE = 0.7
TRACKING_CONFIDENCE = 0.6

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

BASE_DIR = Path(__file__).resolve().parent
json_path = Path(
    os.environ.get("GESTURE_DB_PATH", BASE_DIR / "gesture_db.json")
).expanduser()

def load_gestures_db(json_path):
    db_file = Path(json_path).expanduser().resolve()
    if not db_file.is_file():
        raise FileNotFoundError(f"Gesture database not found: {db_file}")

    with db_file.open("r", encoding="utf-8") as f:
        items = json.load(f)

    # Accept a plain list, a list wrapped in an object, or a mapping of
    # gesture keys to records.
    if isinstance(items, dict):
        if "gestures" in items:
            items = items["gestures"]
        elif "items" in items:
            items = items["items"]
        else:
            items = [
                {"key": key, **record}
                for key, record in items.items()
                if isinstance(record, dict)
            ]
    if not isinstance(items, list):
        raise ValueError(
            f"Gesture database must contain a list of records: {db_file}"
        )

    db = {}
    for index, item in enumerate(items):
        if not isinstance(item, dict) or not all(
            field in item for field in ("key", "id", "name")
        ):
            raise ValueError(
                f"Invalid gesture record at index {index} in {db_file}; "
                "expected key, id, and name"
            )

        raw_key = item["key"]
        # Support both JSON arrays and arrays stored as JSON strings.
        if isinstance(raw_key, str) and raw_key.startswith("["):
            try:
                raw_key = json.loads(raw_key)
            except json.JSONDecodeError:
                pass
        key = tuple(raw_key) if isinstance(raw_key, list) else raw_key
        if not isinstance(key, (tuple, str, int, float)):
            raise ValueError(f"Invalid gesture key at index {index} in {db_file}")

        img_path = item.get("image_path")
        image = None
        if img_path:
            image_file = Path(img_path).expanduser()
            if not image_file.is_absolute():
                image_file = db_file.parent / image_file
            if image_file.is_file():
                image = cv2.imread(str(image_file), cv2.IMREAD_UNCHANGED)

        db[key] = {
            "id": item["id"],
            "name": item["name"],
            "image": image,
        }

    return db

def draw_text(image, text, position, font_scale=1.0, color=(255, 255, 255),
              thickness=2, outline=8):
    """Draw readable text with a dark outline and subtle shadow."""
    x, y = position
    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(image, text, (x + 2, y + 3), font, font_scale,
                (20, 20, 20), thickness + outline, cv2.LINE_AA)
    cv2.putText(image, text, position, font, font_scale,
                (20, 20, 20), thickness + 3, cv2.LINE_AA)
    cv2.putText(image, text, position, font, font_scale,
                color, thickness, cv2.LINE_AA)

def draw_centered_text(image, text, y, font_scale=1.0,
                       color=(255, 255, 255), accent=False):
    """Draw centered text, optionally inside a translucent panel."""
    font = cv2.FONT_HERSHEY_DUPLEX
    text_width = cv2.getTextSize(text, font, font_scale, 2)[0][0]
    x = (image.shape[1] - text_width) // 2
    if accent:
        draw_text_panel(image, text, (x, y), font_scale, color,
                        padding=(18, 12), accent=(0, 200, 255))
    else:
        draw_text(image, text, (x, y), font_scale, color, 2, 7)

def draw_text_panel(image, text, position, font_scale=1.0,
                    color=(255, 255, 255), padding=(16, 10), accent=(0, 200, 255)):
    """Draw text inside a translucent rounded panel."""
    font = cv2.FONT_HERSHEY_DUPLEX
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, 2
    )
    x, y = position
    pad_x, pad_y = padding
    left = x - pad_x
    top = y - text_height - pad_y
    right = x + text_width + pad_x
    bottom = y + baseline + pad_y

    overlay = image.copy()
    cv2.rectangle(overlay, (left, top), (right, bottom), (18, 18, 18), -1)
    cv2.rectangle(overlay, (left, top), (left + 5, bottom), accent, -1)
    cv2.addWeighted(overlay, 0.82, image, 0.18, 0, image)
    draw_text(image, text, position, font_scale, color, 2, 5)

def distance(point_a, point_b):
    #retunr distance between 2 hand point
    return float(np.linalg.norm(
        np.array([point_a.x, point_a.y, point_a.z]) - np.array([point_b.x, point_b.y, point_b.z])
    ))

def draw_gesture_image(image, gesture):
    """Overlay the recognized gesture image in the top-right corner."""
    if not gesture or gesture.get("image") is None:
        return image

    gesture_image = gesture["image"]
    if gesture_image.ndim == 2:
        gesture_image = cv2.cvtColor(gesture_image, cv2.COLOR_GRAY2BGR)
    elif gesture_image.ndim == 3 and gesture_image.shape[2] == 1:
        gesture_image = cv2.cvtColor(gesture_image, cv2.COLOR_GRAY2BGR)
    elif gesture_image.ndim != 3 or gesture_image.shape[2] not in (3, 4):
        return image

    height, width = image.shape[:2]
    max_width = max(1, width // 5)
    max_height = max(1, height // 4)
    scale = min(max_width / gesture_image.shape[1], max_height / gesture_image.shape[0])
    gesture_image = cv2.resize(
        gesture_image,
        (max(1, int(gesture_image.shape[1] * scale)),
         max(1, int(gesture_image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )

    gh, gw = gesture_image.shape[:2]
    x = max(0, width - gw - 20)
    y = 20
    if y + gh > height:
        y = max(0, height - gh)

    if gesture_image.shape[2] == 4:
        alpha = gesture_image[:, :, 3].astype("float32") / 255.0
        rgb = gesture_image[:, :, :3]
        target = image[y:y + gh, x:x + gw]
        for channel in range(3):
            target[:, :, channel] = (
                alpha * rgb[:, :, channel] + (1.0 - alpha) * target[:, :, channel]
            ).astype(image.dtype)
    else:
        image[y:y + gh, x:x + gw] = gesture_image

    return image

def recognize_gesture(fingers_up, landmarks, gestures_db):
    #normalize distances 
    palm_size = max(distance(landmarks[0], landmarks[9]), 1e-6)

    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    index_mcp = landmarks[5]
    middle_tip = landmarks[12]
    ring_tip = landmarks[16]
    wrist = landmarks[0]


    # 1. OK e PINCH (punta pollice vicina a punta indice)
    thumb_index_dist = distance(thumb_tip, index_tip) / palm_size
    if thumb_index_dist < 0.25:
        if fingers_up[2:] == [1, 1, 1]:
            gesture = gestures_db.get("OK")
            if gesture is not None:
                return gesture
        elif fingers_up[2:] == [0, 0, 0]:
            gesture = gestures_db.get("PINCH")
            if gesture is not None:
                return gesture

    # 2. PUNTAMENTO ORIZZONTALE (Destra / Sinistra)
    if fingers_up in ([1, 1, 0, 0, 0], [0, 1, 0, 0, 0]):
        dx = index_tip.x - index_mcp.x
        dy = index_tip.y - index_mcp.y
        if abs(dx) > abs(dy):
            gesture = gestures_db.get("POINT_RIGHT" if dx > 0 else "POINT_LEFT")
            if gesture is not None:
                return gesture

    # 3. POLLICE IN GIÙ (pollice esteso ma punta più in basso del polso)
    if fingers_up == [1, 0, 0, 0, 0] and thumb_tip.y > wrist.y:
        gesture = gestures_db.get("THUMBS_DOWN")
        if gesture is not None:
            return gesture

    # 4. SALUTO VULCANIANO (tutte su, ma medio e anulare ben separati)
    if fingers_up == [1, 1, 1, 1, 1]:
        gap_index_middle = distance(index_tip, middle_tip) / palm_size
        gap_middle_ring = distance(middle_tip, ring_tip) / palm_size
        if gap_middle_ring > gap_index_middle * 1.8:
            gesture = gestures_db.get("VULCAN")
            if gesture is not None:
                return gesture

    return gestures_db.get(tuple(fingers_up))

def enhance_image(frame):

    enhanced = cv2.convertScaleAbs(frame, alpha=CONTRAST, beta=BRIGHTNESS)

    
    lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT,
        tileGridSize=CLAHE_GRID_SIZE,
    )

    l_channel = clahe.apply(l_channel)
    enhanced = cv2.cvtColor(
        cv2.merge((l_channel, a_channel, b_channel)),
        cv2.COLOR_LAB2BGR,
    )

    # Adjust saturation
    hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV).astype("float32")
    hsv[:, :, 1] = hsv[:, :, 1] * SATURATION
    hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
    enhanced = cv2.cvtColor(hsv.astype("uint8"), cv2.COLOR_HSV2BGR)

    # Unsharp masking
    blurred = cv2.GaussianBlur(enhanced, (0, 0), UNSHARP_SIGMA)
    enhanced = cv2.addWeighted(
        enhanced,
        UNSHARP_AMOUNT,
        blurred,
        UNSHARP_THRESHOLD,
        0,
    )

    return enhanced

def raise_fingers(hand_landmarks, hand_label=None):
    # Keep the state order consistent with GESTURES_DB: thumb, index,
    # middle, ring, pinky.
    finger_states = [
        False,
        hand_landmarks.landmark[8].y < hand_landmarks.landmark[6].y,
        hand_landmarks.landmark[12].y < hand_landmarks.landmark[10].y,
        hand_landmarks.landmark[16].y < hand_landmarks.landmark[14].y,
        hand_landmarks.landmark[20].y < hand_landmarks.landmark[18].y,
    ]

    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    if hand_label == "Right":
        thumb_raised = thumb_tip.x < thumb_ip.x
    else:
        thumb_raised = thumb_tip.x > thumb_ip.x

    finger_states[0] = thumb_raised
    return [int(state) for state in finger_states]

def rock_paper_scissors(finger_states, image, start=False):
    choices = ("Rock", "Paper", "Scissors")
    gesture_map = {
        (0, 0, 0, 0, 0): "Rock",
        (1, 1, 1, 1, 1): "Paper",
        (0, 1, 1, 0, 0): "Scissors",
    }
    if not hasattr(rock_paper_scissors, "game"):
        rock_paper_scissors.game = {"active": False}

    game = rock_paper_scissors.game
    now = time.monotonic()
    if start and not game["active"]:
        game.update({
            "active": True,
            "round": 1,
            "player_score": 0,
            "computer_score": 0,
            "phase": "countdown",
            "round_started": now,
        })

    if not game["active"]:
        return

    height = image.shape[0]

    def draw_centered(text, y, font_scale, accent=False):
        draw_centered_text(image, text, y, font_scale,
                           (255, 255, 255), accent)

    center_y = height // 2
    draw_centered("Rock Paper Scissors", center_y - 70, 1.0, accent=True)

    if game["phase"] == "countdown":
        elapsed = now - game["round_started"]
        if elapsed < 3:
            countdown = 3 - int(elapsed)
            draw_centered(f"Round {game['round']}/3 - {countdown}", center_y, 0.8)
        else:
            player_choice = gesture_map.get(tuple(finger_states))
            computer_choice = random.choice(choices)
            if player_choice is None:
                result = "Show rock, paper, or scissors"
            elif player_choice == computer_choice:
                result = "Tie!"
            elif (player_choice, computer_choice) in (("Rock", "Scissors"),("Paper", "Rock"),("Scissors", "Paper")):
                result = "You win this round!"
                game["player_score"] += 1
            else:
                result = "Computer wins this round!"
                game["computer_score"] += 1
            game.update({
                "phase": "result",
                "player_choice": player_choice or "No valid gesture",
                "computer_choice": computer_choice,
                "round_result": result,
                "result_time": now,
            })

    if game["phase"] == "result":
        draw_centered(f"You: {game['player_choice']}  Computer: {game['computer_choice']}",
                      center_y - 20, 0.65)
        draw_centered(game["round_result"], center_y + 20, 0.7)
        draw_centered(f"Score {game['player_score']} - {game['computer_score']}",
                      center_y + 60, 0.7)
        if now - game["result_time"] >= 1.5:
            if game["round"] == 3:
                if game["player_score"] > game["computer_score"]:
                    winner = "You win the game!"
                elif game["player_score"] < game["computer_score"]:
                    winner = "Computer wins the game!"
                else:
                    winner = "The game is a tie!"
                game.update({"phase": "final", "winner": winner, "final_time": now})
            else:
                game.update({
                    "round": game["round"] + 1,
                    "phase": "countdown",
                    "round_started": now,
                })

    if game["phase"] == "final":
        draw_centered(game["winner"], center_y + 10, 0.9)
        if now - game["final_time"] >= 3:
            game["active"] = False

def main():
    cap = cv2.VideoCapture(0)
    GESTURES_DB = load_gestures_db(json_path)

    with mp_hands.Hands(min_detection_confidence=DETECTION_CONFIDENCE, min_tracking_confidence=TRACKING_CONFIDENCE) as hands:
        while True:
            # Read frame from camera
            ret, frame = cap.read()
            if not ret:
                break

            # Enhance the frame before using it for hand detection.
            enhanced_frame = enhance_image(frame)
            image = cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2RGB)
            image = cv2.flip(image, 1)

            results = hands.process(image)
            finger_states = [0, 0, 0, 0, 0]
            gesture = None
            if results.multi_hand_landmarks:
                hand_label = None
                if results.multi_handedness:
                    hand_label = results.multi_handedness[0].classification[0].label
                hand_landmarks = results.multi_hand_landmarks[0]
                finger_states = raise_fingers(
                    hand_landmarks, hand_label
                )
                gesture = recognize_gesture(
                    finger_states, hand_landmarks.landmark, GESTURES_DB
                )

            # Draw landmarks on image
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        image, hand_landmarks, mp_hands.HAND_CONNECTIONS)     
            
        
            key = cv2.waitKey(1) & 0xFF
            game_was_active = getattr(rock_paper_scissors, "game", {}).get("active", False)
            if key == ord('s'):
                rock_paper_scissors(finger_states, image, start=True)
            elif game_was_active:
                rock_paper_scissors(finger_states, image)

            if not game_was_active and key != ord('s'):
                draw_text_panel(
                    image,
                    f"Dita: {sum(finger_states)}",
                    (62, 62),
                    0.85,
                    (255, 255, 255),
                    padding=(14, 8),
                    accent=(0, 200, 255),
                )
                if gesture:
                    draw_text_panel(
                        image,
                        gesture["name"],
                        (62, 112),
                        0.72,
                        (255, 255, 255),
                        padding=(14, 8),
                        accent=(80, 220, 120),
                    )
                    draw_gesture_image(image, gesture)

            cv2.imshow('Finger Counter', image)

            if key == ord('q'):
                break


    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()