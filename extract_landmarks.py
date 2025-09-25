import cv2
import mediapipe as mp
import numpy as np
import os

mp_holistic = mp.solutions.holistic
holistic = mp_holistic.Holistic(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

def extract_landmarks_from_video(video_path, save_path):
    cap = cv2.VideoCapture(video_path)
    landmarks_seq = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(frame_rgb)

        # Pose
        if results.pose_landmarks:
            pose = np.array([[lm.x, lm.y, lm.z] for lm in results.pose_landmarks.landmark]).flatten()
        else:
            pose = np.zeros(33*3)

        # Left hand
        if results.left_hand_landmarks:
            left = np.array([[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark]).flatten()
        else:
            left = np.zeros(21*3)

        # Right hand
        if results.right_hand_landmarks:
            right = np.array([[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark]).flatten()
        else:
            right = np.zeros(21*3)

        frame_landmarks = np.concatenate([pose, left, right])
        landmarks_seq.append(frame_landmarks)

    cap.release()
    landmarks_seq = np.array(landmarks_seq)

    np.save(save_path, landmarks_seq)
    print(f"✅ Saved {save_path} with {len(landmarks_seq)} frames")

def process_dataset(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    for file in os.listdir(input_folder):
        if file.endswith((".mp4", ".avi", ".mov")):
            video_path = os.path.join(input_folder, file)
            save_path = os.path.join(output_folder, os.path.splitext(file)[0] + ".npy")
            extract_landmarks_from_video(video_path, save_path)

if __name__ == "__main__":
    process_dataset("dataset_raw", "dataset_landmarks")
    holistic.close()
