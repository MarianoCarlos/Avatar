import cv2
import mediapipe as mp
import numpy as np
import time

# ------------------------
# 1. Setup MediaPipe Holistic
# ------------------------
mp_holistic = mp.solutions.holistic

# ------------------------
# 2. Define connections with colors (legs removed)
# ------------------------
pose_connections = {
    "left_arm": [(11, 13), (13, 15)],
    "right_arm": [(12, 14), (14, 16)],
    "torso": [(11, 12), (11, 23), (12, 24), (23, 24)]
}

pose_colors = {
    "left_arm": (0, 0, 255),     # Red
    "right_arm": (255, 0, 0),    # Blue
    "torso": (0, 0, 0)           # Black
}

# Hand parts (by connections)
hand_parts = {
    "palm": [(0,1),(0,5),(0,9),(0,13),(0,17)],
    "thumb": [(1,2),(2,3),(3,4)],
    "index": [(5,6),(6,7),(7,8)],
    "middle": [(9,10),(10,11),(11,12)],
    "ring": [(13,14),(14,15),(15,16)],
    "pinky": [(17,18),(18,19),(19,20)]
}

hand_colors = {
    "palm": (0,0,0),         # Black
    "thumb": (0,165,255),    # Orange
    "index": (0,0,255),      # Red
    "middle": (0,255,0),     # Green
    "ring": (255,0,255),     # Purple
    "pinky": (255,0,0)       # Blue
}

# ------------------------
# 3. Helpers
# ------------------------
prev_pose = None
prev_hands = {"left": None, "right": None}

def smooth_points(curr, prev, alpha=0.6):
    if prev is None:
        return curr
    return alpha * curr + (1 - alpha) * prev

# ------------------------
# 4. Capture webcam
# ------------------------
cap = cv2.VideoCapture(0)

prev_time = time.time()
fps = 0

with mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as holistic:
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = holistic.process(frame_rgb)

        canvas = np.ones((h, w, 3), dtype=np.uint8) * 255

        # --- Pose (without legs) ---
        if result.pose_landmarks:
            pts = np.array([[lm.x * w, lm.y * h, lm.z] for lm in result.pose_landmarks.landmark])
            pts[:, :2] = smooth_points(pts[:, :2], prev_pose, alpha=0.5) if prev_pose is not None else pts[:, :2]
            prev_pose = pts[:, :2].copy()

            # Draw arms and torso
            for part, connections in pose_connections.items():
                color = pose_colors[part]
                for start, end in connections:
                    cv2.line(canvas,
                             (int(pts[start,0]), int(pts[start,1])),
                             (int(pts[end,0]), int(pts[end,1])),
                             color, 4, cv2.LINE_AA)

            # Head circle
            nose = pts[0]
            cv2.circle(canvas, (int(nose[0]), int(nose[1]-35)), 25, (0, 0, 0), -1, cv2.LINE_AA)

        # --- Hands (color-coded by parts) ---
        for label, landmarks in [("left", result.left_hand_landmarks), ("right", result.right_hand_landmarks)]:
            if landmarks:
                pts = np.array([[lm.x*w, lm.y*h] for lm in landmarks.landmark])
                pts = smooth_points(pts, prev_hands[label], alpha=0.7) if prev_hands[label] is not None else pts
                prev_hands[label] = pts.copy()

                # Draw each finger + palm with its own color
                for part, connections in hand_parts.items():
                    color = hand_colors[part]
                    for start, end in connections:
                        cv2.line(canvas,
                                 tuple(np.int32(pts[start])),
                                 tuple(np.int32(pts[end])),
                                 color, 3, cv2.LINE_AA)

                # Draw all joints in their part's color
                for part, connections in hand_parts.items():
                    color = hand_colors[part]
                    for idx in set(sum(connections, ())):  # flatten and unique
                        cv2.circle(canvas, tuple(np.int32(pts[idx])), 4, color, -1, cv2.LINE_AA)

        # FPS counter
        curr_time = time.time()
        fps = 0.9 * fps + 0.1 * (1 / (curr_time - prev_time))
        prev_time = curr_time
        cv2.putText(canvas, f"FPS: {int(fps)}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2, cv2.LINE_AA)

        cv2.imshow("Color-Coded Avatar Skeleton", canvas)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
