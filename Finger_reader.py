import cv2
import mediapipe as mp
import numpy as np

# Image enhancement parameters
CONTRAST = 1.25
BRIGHTNESS = 0.25
SATURATION = 1.10
UNSHARP_AMOUNT = 1.25
UNSHARP_THRESHOLD = -0.5
UNSHARP_SIGMA = 1.5
CLAHE_CLIP_LIMIT = 1.5
CLAHE_GRID_SIZE = (8, 8)

#detection parameters
DETECTION_CONFIDENCE = 0.7
TRACKING_CONFIDENCE = 0.6

GESTURES_DB = {
    # --- Gesture statiche pure (chiave = tupla (Pollice, Indice, Medio, Anulare, Mignolo)) ---
    (0, 0, 0, 0, 0): {
        "id": "ROCK",
        "name": "Sasso / Pugno",
        "image": cv2.imread("assets/sasso.png", cv2.IMREAD_UNCHANGED),
    },
    (1, 1, 1, 1, 1): {
        "id": "PAPER",
        "name": "Carta / Mano Aperta",
        "image": cv2.imread("assets/carta.png", cv2.IMREAD_UNCHANGED),
    },
    (0, 1, 1, 0, 0): {
        "id": "SCISSORS",
        "name": "Forbice / Vittoria",
        "image": cv2.imread("assets/forbice.png", cv2.IMREAD_UNCHANGED),
    },
    (0, 1, 0, 0, 0): {
        "id": "ONE",
        "name": "Uno / Indice Su",
        "image": cv2.imread("assets/uno.png", cv2.IMREAD_UNCHANGED),
    },
    (0, 1, 1, 1, 0): {
        "id": "THREE",
        "name": "Tre",
        "image": cv2.imread("assets/tre.png", cv2.IMREAD_UNCHANGED),
    },
    (0, 1, 1, 1, 1): {
        "id": "FOUR",
        "name": "Quattro",
        "image": cv2.imread("assets/quattro.png", cv2.IMREAD_UNCHANGED),
    },
    (1, 0, 0, 0, 0): {
        "id": "THUMBS_UP",
        "name": "Pollice in Su",
        "image": cv2.imread("assets/pollice_su.png", cv2.IMREAD_UNCHANGED),
    },
    (0, 0, 0, 0, 1): {
        "id": "PINKY",
        "name": "Mignolo Su",
        "image": cv2.imread("assets/mignolo.png", cv2.IMREAD_UNCHANGED),
    },
    (1, 0, 0, 0, 1): {
        "id": "SHAKA",
        "name": "Shaka / Chiama",
        "image": cv2.imread("assets/shaka.png", cv2.IMREAD_UNCHANGED),
    },
    (0, 1, 0, 0, 1): {
        "id": "ROCK_ON",
        "name": "Corna / Rock",
        "image": cv2.imread("assets/rock.png", cv2.IMREAD_UNCHANGED),
    },
    (1, 1, 0, 0, 1): {
        "id": "SPIDERMAN",
        "name": "Ti Voglio Bene / Spider-Man",
        "image": cv2.imread("assets/spiderman.png", cv2.IMREAD_UNCHANGED),
    },

    # --- Gesture geometriche / speciali (chiave = stringa identificativa) ---
    "THUMBS_DOWN": {
        "id": "THUMBS_DOWN",
        "name": "Pollice in Giu",
        "image": cv2.imread("assets/pollice_giu.png", cv2.IMREAD_UNCHANGED),
    },
    "POINT_RIGHT": {
        "id": "POINT_RIGHT",
        "name": "Puntamento Destra",
        "image": cv2.imread("assets/punta_destra.png", cv2.IMREAD_UNCHANGED),
    },
    "POINT_LEFT": {
        "id": "POINT_LEFT",
        "name": "Puntamento Sinistra",
        "image": cv2.imread("assets/punta_sinistra.png", cv2.IMREAD_UNCHANGED),
    },
    "OK": {
        "id": "OK",
        "name": "Gesto OK",
        "image": cv2.imread("assets/ok.png", cv2.IMREAD_UNCHANGED),
    },
    "PINCH": {
        "id": "PINCH",
        "name": "Pizzico / Pinch",
        "image": cv2.imread("assets/pinch.png", cv2.IMREAD_UNCHANGED),
    },
    "VULCAN": {
        "id": "VULCAN",
        "name": "Saluto Vulcaniano",
        "image": cv2.imread("assets/vulcaniano.png", cv2.IMREAD_UNCHANGED),
    },
}

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

def distance(point_a, point_b):
    """Return the 3D distance between two MediaPipe landmarks."""
    return float(np.linalg.norm(
        np.array([point_a.x, point_a.y, point_a.z])
        - np.array([point_b.x, point_b.y, point_b.z])
    ))

def draw_gesture_image(image, gesture):
    """Overlay the recognized gesture image in the top-right corner."""
    if not gesture or gesture.get("image") is None:
        return image

    gesture_image = gesture["image"]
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
    x = width - gw - 20
    y = 20

    if gesture_image.shape[2] == 4:
        alpha = gesture_image[:, :, 3].astype("float32") / 255.0
        rgb = gesture_image[:, :, :3]
        for channel in range(3):
            image[y:y + gh, x:x + gw, channel] = (
                alpha * rgb[:, :, channel]
                + (1.0 - alpha) * image[y:y + gh, x:x + gw, channel]
            )
    else:
        image[y:y + gh, x:x + gw] = gesture_image

    return image

def recognize_gesture(fingers_up, landmarks):
    # Calcola scala di riferimento (lunghezza del palmo: polso 0 -> base medio 9)
    # Serve a rendere le distanze indipendenti dalla lontananza dalla webcam
    palm_size = distance(landmarks[0], landmarks[9])
    if palm_size == 0:
        palm_size = 1e-6

    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    index_mcp = landmarks[5]
    middle_tip = landmarks[12]
    ring_tip = landmarks[16]
    wrist = landmarks[0]

    # --- A. Controlli Geometrici Prioritari ---

    # 1. OK e PINCH (punta pollice vicina a punta indice)
    thumb_index_dist = distance(thumb_tip, index_tip) / palm_size
    if thumb_index_dist < 0.25:
        if fingers_up[2:] == [1, 1, 1]:
            return GESTURES_DB.get("OK")
        elif fingers_up[2:] == [0, 0, 0]:
            return GESTURES_DB.get("PINCH")

    # 2. PUNTAMENTO ORIZZONTALE (Destra / Sinistra)
    if fingers_up in ([1, 1, 0, 0, 0], [0, 1, 0, 0, 0]):
        dx = index_tip.x - index_mcp.x
        dy = index_tip.y - index_mcp.y
        if abs(dx) > abs(dy):
            return GESTURES_DB.get("POINT_RIGHT" if dx > 0 else "POINT_LEFT")

    # 3. POLLICE IN GIÙ (pollice esteso ma punta più in basso del polso)
    if fingers_up == [1, 0, 0, 0, 0] and thumb_tip.y > wrist.y:
        return GESTURES_DB.get("THUMBS_DOWN")

    # 4. SALUTO VULCANIANO (tutte su, ma medio e anulare ben separati)
    if fingers_up == [1, 1, 1, 1, 1]:
        gap_index_middle = distance(index_tip, middle_tip) / palm_size
        gap_middle_ring = distance(middle_tip, ring_tip) / palm_size
        if gap_middle_ring > gap_index_middle * 1.8:
            return GESTURES_DB.get("VULCAN")

    # --- B. Controllo Statico Diretto nel Dizionario ---
    return GESTURES_DB.get(tuple(fingers_up))

def enhance_image(frame):

    enhanced = cv2.convertScaleAbs(frame, alpha=CONTRAST, beta=BRIGHTNESS)

    # Improve local contrast with CLAHE on the luminance channel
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

    # Unsharp masking for cleaner edges and landmarks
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


def main():
    cap = cv2.VideoCapture(0)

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
                    finger_states, hand_landmarks.landmark
                )

            # Draw landmarks on image
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        image, hand_landmarks, mp_hands.HAND_CONNECTIONS)     
            
        
            cv2.putText(
                image, f"Fingers: {sum(finger_states)}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
            )
            if gesture:
                cv2.putText(
                    image, gesture["name"], (50, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
                )

            cv2.imshow('Finger Counter', image)

            # Check for 'q' key to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break


    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()