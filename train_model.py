import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 1. Load dataset
X = []
y = []

with open("landmark_data/signs.csv", "r") as file:
    reader = csv.reader(file)

    for row in reader:
        if len(row) != 64:
            continue

        X.append([float(value) for value in row[:63]])
        y.append(row[63])

# 2. Convert labels
labels = sorted(set(y))
label_map = {label: i for i, label in enumerate(labels)}

y = [label_map[label] for label in y]

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)

print("Dataset samples:", len(X))
print("Labels:", labels)

if len(X) < 30 or len(labels) < 2:
    raise ValueError("Collect more samples for each sign!")

# 3. Split training and testing data
indices = np.random.permutation(len(X))

split = int(len(X) * 0.8)

train_idx = indices[:split]
test_idx = indices[split:]

X_train = torch.tensor(X[train_idx])
y_train = torch.tensor(y[train_idx])

X_test = torch.tensor(X[test_idx])
y_test = torch.tensor(y[test_idx])

# 4. Create Neural Network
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

model = SignLanguageModel(len(labels))

# 5. Training setup
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

dataset = TensorDataset(X_train, y_train)

loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=True
)

# 6. Train the model
for epoch in range(100):

    model.train()

    for inputs, targets in loader:

        outputs = model(inputs)

        loss = criterion(outputs, targets)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1}/100 | "
            f"Loss: {loss.item():.4f}"
        )

# 7. Test the model
model.eval()

with torch.no_grad():

    predictions = model(X_test).argmax(dim=1)

    accuracy = (
        (predictions == y_test).float().mean().item()
    ) * 100

print(f"Test Accuracy: {accuracy:.2f}%")

# 8. Save the trained model
torch.save(
    {
        "model_state": model.state_dict(),
        "labels": labels,
        "input_size": 63,
        "num_classes": len(labels)
    },
    "sign_model.pth"
)

print("AI Model Training Completed!")
print("Model saved as sign_model.pth")
