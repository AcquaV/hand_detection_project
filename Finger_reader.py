import cv2
import mediapipe as mp
import numpy as np

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands


# Image enhancement parameters
CONTRAST = 1.15
BRIGHTNESS = 0
SATURATION = 1.10
UNSHARP_AMOUNT = 1.5
UNSHARP_THRESHOLD = -0.5
UNSHARP_SIGMA = 2.0
CLAHE_CLIP_LIMIT = 2.0
CLAHE_GRID_SIZE = (8, 8)

#detection parameters
DETECTION_CONFIDENCE = 0.7
TRACKING_CONFIDENCE = 0.6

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
    # For the four fingers, the tip must be above the PIP joint.
    finger_states = [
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

    finger_states.append(thumb_raised)
    return finger_states.count(True)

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
        finger_count = 0
        if results.multi_hand_landmarks:
            hand_label = None
            if results.multi_handedness:
                hand_label = results.multi_handedness[0].classification[0].label
            finger_count = raise_fingers(
                results.multi_hand_landmarks[0], hand_label
            )

        # Draw landmarks on image
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    image, hand_landmarks, mp_hands.HAND_CONNECTIONS)     
        
    
        cv2.putText(image, str(finger_count), (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow('Finger Counter', image)

        # Check for 'q' key to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


cap.release()
cv2.destroyAllWindows()