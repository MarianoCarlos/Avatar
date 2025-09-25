import cv2
import numpy as np
import os

# Pose connections (arms, torso, legs)
pose_connections = [
    (11, 13), (13, 15),   # left arm
    (12, 14), (14, 16),   # right arm
    (11, 12), (11, 23), (12, 24), (23, 24),  # torso
    (23, 25), (25, 27), (27, 29), (29, 31),  # left leg
    (24, 26), (26, 28), (28, 30), (30, 32)   # right leg
]

# Hand connections (21 points each)
hand_connections = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20)
]

def draw_landmarks(canvas, pose, left, right):
    h, w, _ = canvas.shape

    # --- Draw pose ---
    if pose is not None and pose.shape[0] == 33*3:
        pts = pose.reshape(-1, 3)
        pts = pts[:, :2] * [w, h]  # scale to image size
        for start, end in pose_connections:
            cv2.line(canvas,
                     (int(pts[start,0]), int(pts[start,1])),
                     (int(pts[end,0]), int(pts[end,1])),
                     (0, 0, 0), 2, cv2.LINE_AA)
        # Head (circle at nose)
        nose = pts[0]
        cv2.circle(canvas, (int(nose[0]), int(nose[1]-20)), 15, (0, 0, 0), 2)

    # --- Draw hands ---
    for hand, color in [(left, (0,200,0)), (right, (200,0,0))]:
        if hand is not None and hand.shape[0] == 21*3:
            pts = hand.reshape(-1, 3)
            pts = pts[:, :2] * [w, h]
            for start, end in hand_connections:
                cv2.line(canvas,
                         (int(pts[start,0]), int(pts[start,1])),
                         (int(pts[end,0]), int(pts[end,1])),
                         color, 2, cv2.LINE_AA)

def playback_npy(file_path, fps=20):
    data = np.load(file_path)
    print(f"▶ Playing {file_path}, frames: {len(data)}")

    for frame in data:
        canvas = np.ones((480, 640, 3), dtype=np.uint8) * 255

        # Split into pose + hands
        pose = frame[:33*3]
        left = frame[33*3:33*3+21*3]
        right = frame[33*3+21*3:]

        draw_landmarks(canvas, pose, left, right)

        cv2.imshow("Skeleton Playback", canvas)
        if cv2.waitKey(int(1000/fps)) & 0xFF == 27:  # ESC to exit
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    folder = "dataset_landmarks"
    files = [f for f in os.listdir(folder) if f.endswith(".npy")]

    # Make a dictionary { "hello": "Hello.npy", ... }
    available = {os.path.splitext(f)[0].lower(): f for f in files}
    print("Available signs:", list(available.keys()))

    while True:
        word = input("\nType a word (or 'exit'): ").strip().lower()
        if word == "exit":
            break

        if word in available:
            file_path = os.path.join(folder, available[word])
            playback_npy(file_path)
        else:
            print(f"❌ No data for '{word}'. Available: {list(available.keys())}")
