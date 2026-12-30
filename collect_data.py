
import cv2
import os

labels = ["A", "B", "C"]

for label in labels:
    os.makedirs("dataset/" + label, exist_ok=True)

cap = cv2.VideoCapture(0)

count = 0
label = "A"

while True:
    ret, frame = cap.read()

    if not ret:
        break

    cv2.putText(frame, "Gesture: " + label,
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    cv2.putText(frame, "Press 1=A  2=B  3=C",
                (30, 100), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 0), 2)

    cv2.putText(frame, "SPACE=Save  Q=Quit",
                (30, 150), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 255), 2)

    cv2.imshow("Dataset Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('1'):
        label = "A"

    elif key == ord('2'):
        label = "B"

    elif key == ord('3'):
        label = "C"

    elif key == ord(' '):
        count += 1

        path = f"dataset/{label}/{label}_{count}.jpg"

        cv2.imwrite(path, frame)

        print("Image Saved:", path)

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
