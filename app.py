import os
from flask import Flask, request, jsonify, render_template
import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn

app = Flask(__name__)

# AI Model Architecture
class SignLanguageModel(nn.Module):

    def __init__(self, num_classes):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(63, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# Load trained model
checkpoint = torch.load(
    "sign_model.pth",
    map_location="cpu",
    weights_only=False
)

labels = checkpoint["labels"]

model = SignLanguageModel(
    checkpoint["num_classes"]
)

model.load_state_dict(checkpoint["model_state"])
model.eval()

# MediaPipe setup
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({"error": "Image missing"}), 400

    file = request.files["image"]

    image_bytes = np.frombuffer(
        file.read(), np.uint8
    )

    frame = cv2.imdecode(
        image_bytes, cv2.IMREAD_COLOR
    )

    if frame is None:
        return jsonify({"error": "Invalid image"}), 400

    rgb = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    result = hands.process(rgb)

    if not result.multi_hand_landmarks:
        return jsonify({"prediction": "No hand detected"})

    hand = result.multi_hand_landmarks[0]

    points = []

    for lm in hand.landmark:
        points.extend([lm.x, lm.y, lm.z])

    input_data = torch.tensor(
        [points], dtype=torch.float32
    )

    with torch.no_grad():
        output = model(input_data)
        predicted_index = output.argmax(dim=1).item()

    predicted_sign = labels[predicted_index]

    return jsonify({
        "prediction": predicted_sign
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
    
