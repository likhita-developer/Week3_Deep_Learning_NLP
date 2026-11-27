import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from torch.utils.data import Dataset, DataLoader

# Reproducibility
np.random.seed(42)
torch.manual_seed(42)

print("========== LOADING BREAST CANCER DATASET ==========")

data = load_breast_cancer()
X = data.data
y = data.target

print("Dataset shape:", X.shape)
print("Number of features:", X.shape[1])

# Train, validation and test split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# Scale features: fit only on training data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)


# Custom Dataset
class CsvDataset(Dataset):

    def __init__(self, features, labels):
        self.features = torch.tensor(
            features, dtype=torch.float32
        )
        self.labels = torch.tensor(
            labels, dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]


train_dataset = CsvDataset(X_train, y_train)
val_dataset = CsvDataset(X_val, y_val)
test_dataset = CsvDataset(X_test, y_test)

train_loader = DataLoader(
    train_dataset, batch_size=32, shuffle=True
)

val_loader = DataLoader(
    val_dataset, batch_size=32, shuffle=False
)

test_loader = DataLoader(
    test_dataset, batch_size=32, shuffle=False
)

print("\n========== DATALOADERS ==========")
print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Testing samples:", len(test_dataset))


# MLP Neural Network
class MLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(30, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.network(x)


model = MLP()

params = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("\n========== MODEL ==========")
print(model)
print("Params:", params)


# Training setup
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

epochs = 40
patience = 7

best_val_accuracy = 0
best_epoch = 0
epochs_without_improvement = 0

training_losses = []


# Training loop with early stopping
print("\n========== TRAINING MODEL ==========")

for epoch in range(epochs):

    model.train()
    running_loss = 0.0

    for features, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(features)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * len(labels)

    epoch_loss = running_loss / len(train_dataset)
    training_losses.append(epoch_loss)

    # Validation
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():

        for features, labels in val_loader:

            outputs = model(features)
            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    val_accuracy = correct / total

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Loss: {epoch_loss:.4f} "
        f"Validation Accuracy: {val_accuracy:.4f}"
    )

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_epoch = epoch + 1

        best_state = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }

        epochs_without_improvement = 0

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= patience:
        print("Early stopping triggered!")
        break


# Load best model
model.load_state_dict(best_state)
model.eval()

print("\n========== BEST MODEL ==========")
print("Best validation accuracy:", round(best_val_accuracy, 4))
print("Best epoch:", best_epoch)


# Test accuracy
def evaluate_model(model, loader):

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():

        for features, labels in loader:

            outputs = model(features)
            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total


original_accuracy = evaluate_model(model, test_loader)

torch.save(model.state_dict(), "best_model.pth")

print("\n========== SAVED MODEL ==========")
print("Model saved as best_model.pth")
print("Original model accuracy:", round(original_accuracy, 4))


# Load into a NEW model
new_model = MLP()

new_model.load_state_dict(
    torch.load(
        "best_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

new_model.eval()

reloaded_accuracy = evaluate_model(new_model, test_loader)

print("\n========== RELOADED MODEL ==========")
print("Reloaded model accuracy:", round(reloaded_accuracy, 4))
print(
    "Accuracy identical:",
    np.isclose(original_accuracy, reloaded_accuracy)
)


# Logistic Regression comparison
print("\n========== LOGISTIC REGRESSION ==========")

logistic_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_test)

logistic_accuracy = accuracy_score(
    y_test, logistic_predictions
)

print("Logistic Regression accuracy:", round(logistic_accuracy, 4))


# Plot training loss
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(training_losses) + 1), training_losses)
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("PyTorch MLP Training Loss")
plt.grid(True)
plt.savefig("task2_training_loss.png")
plt.close()

print("\nTraining loss graph saved successfully!")

print("\nTASK 2 COMPLETED SUCCESSFULLY!")