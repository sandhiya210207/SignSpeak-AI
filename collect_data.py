import os
import cv2
import csv
import mediapipe as mp

DATASET_PATH = "dataset"
OUTPUT_PATH = "model/hand_landmarks_sorted.csv"

ONE_HAND_LETTERS = {"C", "L", "O", "U", "V"}

mp_hands = mp.solutions.hands

os.makedirs("model", exist_ok=True)

total_saved = 0

with open(OUTPUT_PATH, "w", newline="") as file:
    writer = csv.writer(file)

    headers = [f"f{i}" for i in range(126)] + ["label"]
    writer.writerow(headers)

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.2
    ) as hands:

        for letter in sorted(os.listdir(DATASET_PATH)):
            folder = os.path.join(DATASET_PATH, letter)

            if not os.path.isdir(folder):
                continue

            if len(letter) != 1 or not letter.isalpha():
                continue

            required = 1 if letter in ONE_HAND_LETTERS else 2
            saved = 0

            for filename in os.listdir(folder):
                if not filename.lower().endswith(
                    (".jpg", ".jpeg", ".png")
                ):
                    continue

                image = cv2.imread(os.path.join(folder, filename))

                if image is None:
                    continue

                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)

                if not results.multi_hand_landmarks:
                    continue

                detected = len(results.multi_hand_landmarks)

                if detected != required:
                    continue

                hand_data = []

                # Sort hands by wrist x-coordinate
                sorted_hands = sorted(
                    results.multi_hand_landmarks,
                    key=lambda hand: hand.landmark[0].x
                )

                for hand in sorted_hands:
                    for point in hand.landmark:
                        hand_data.extend([point.x, point.y, point.z])

                while len(hand_data) < 126:
                    hand_data.extend([0.0, 0.0, 0.0])

                writer.writerow(hand_data + [letter])
                saved += 1
                total_saved += 1

            print(letter, ":", saved, "valid images")

print("\nCollection completed!")
print("Total valid images:", total_saved)
print("Saved to:", OUTPUT_PATH)