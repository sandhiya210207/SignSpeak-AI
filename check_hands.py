import os
import cv2
import mediapipe as mp

folder = "dataset/W"
mp_hands = mp.solutions.hands

with mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.2
) as hands:

    files = sorted(os.listdir(folder))

    for filename in files[:20]:
        path = os.path.join(folder, filename)
        image = cv2.imread(path)

        if image is None:
            continue

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        count = len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0

        print(filename, ":", count, "hands detected")