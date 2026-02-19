import cv2
import numpy as np
import mediapipe as mp
from detection import EmergencyDetector

VIDEO_PATH = "2.mp4"

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("❌ Could not open video")
    exit()

print("✅ Video opened successfully")

prev_gray = None
fire_counter = 0
CONFIRM_THRESHOLD = 3

# ===============================
# Pose Setup
# ===============================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=0,
    smooth_landmarks=True
)

mp_draw = mp.solutions.drawing_utils
detector = EmergencyDetector()

fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0:
    fps = 30
delay = int(1000 / fps)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    frame_area = frame.shape[0] * frame.shape[1]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ====================================================
    # 🔥 FIRE COLOR FILTER (ORANGE/YELLOW ONLY)
    # ====================================================
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Exclude pure red crane beams
    lower_fire = np.array([10, 150, 180])
    upper_fire = np.array([35, 255, 255])

    fire_mask = cv2.inRange(hsv, lower_fire, upper_fire)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_CLOSE, kernel)

    # ====================================================
    # 🔥 MOTION INSIDE FIRE REGION
    # ====================================================
    motion_score = 0

    if prev_gray is not None:
        frame_diff = cv2.absdiff(prev_gray, gray)
        _, motion_mask = cv2.threshold(frame_diff, 20, 255, cv2.THRESH_BINARY)

        motion_in_fire = cv2.bitwise_and(motion_mask, fire_mask)
        motion_score = cv2.countNonZero(motion_in_fire)

    prev_gray = gray.copy()

    # ====================================================
    # 🔥 AREA CHECK + BRIGHTNESS VALIDATION
    # ====================================================
    contours, _ = cv2.findContours(
        fire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    fire_detected = False
    x_min, y_min, x_max, y_max = 0, 0, 0, 0

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area < frame_area * 0.005:
            continue

        x, y, w, h = cv2.boundingRect(cnt)

        roi = frame[y:y+h, x:x+w]
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(roi_gray)

        # Brightness check removes painted red objects
        if mean_brightness < 170:
            continue

        # Motion requirement
        if motion_score > 200:
            fire_detected = True
            x_min, y_min = x, y
            x_max, y_max = x + w, y + h
            break

    # ====================================================
    # 🔥 TEMPORAL CONFIRMATION
    # ====================================================
    if fire_detected:
        fire_counter += 1
    else:
        fire_counter = max(0, fire_counter - 1)

    if fire_counter >= CONFIRM_THRESHOLD:
        cv2.rectangle(frame, (x_min, y_min),
                      (x_max, y_max), (0, 0, 255), 3)

        cv2.putText(frame, "🔥 FIRE CONFIRMED",
                    (20, 440),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3)

    # ====================================================
    # 👤 COLLAPSE DETECTION
    # ====================================================
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if results.pose_landmarks:
        mp_draw.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

        landmarks = [[lm.x, lm.y]
                     for lm in results.pose_landmarks.landmark]

        event, angle, velocity = detector.process(landmarks)

        if event:
            cv2.putText(frame, event,
                        (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        3)

    cv2.imshow("Industrial Fire Detection - Corrected", frame)

    if cv2.waitKey(delay) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
