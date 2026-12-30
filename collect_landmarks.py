

import cv2
import mediapipe as mp
import csv
import os

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)

cap = cv2.VideoCapture(0)

os.makedirs("landmark_data", exist_ok=True)

with open("landmark_data/signs.csv", "a", newline="") as file:
    writer = csv.writer(file)

    print("1 = A | 2 = B | 3 = C | Q = Quit")

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        label = ""

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]

            mp.solutions.drawing_utils.draw_landmarks(
                frame, hand, mp_hands.HAND_CONNECTIONS
            )

            points = []

            for lm in hand.landmark:
                points.extend([lm.x, lm.y, lm.z])

            cv2.putText(
                frame, "Press 1:A 2:B 3:C",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

            cv2.imshow("Collect Landmarks", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("1"):
                label = "A"
            elif key == ord("2"):
                label = "B"
            elif key == ord("3"):
                label = "C"
            elif key == ord("q"):
                break

            if label:
                writer.writerow(points + [label])
                print("Saved:", label)

        else:
            cv2.imshow("Collect Landmarks", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

cap.release()
hands.close()
cv2.destroyAllWindows()
