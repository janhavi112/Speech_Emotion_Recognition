import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from utils.audio_features import extract_features

# EmotionDataset class with emotion mapping
class EmotionDataset(Dataset):
    def __init__(self, data_dir):
        self.files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".wav")]
        self.labels = [self.get_label(f) for f in self.files]

    def get_label(self, filename):
        emotion_map = {
            "NEU": 0,  # Neutral
            "HAP": 1,  # Happy
            "SAD": 2,  # Sad
            "ANG": 3,  # Angry
            "FEA": 4,  # Fear
            "DIS": 5,  # Disgust
        }
        emotion_code = filename.split('_')[2]
        return emotion_map.get(emotion_code, -1)  # -1 for unknown labels

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        features = extract_features(self.files[idx])
        if features is None:
             # Skip this sample by returning a dummy tensor and label - or raise an error
            return torch.zeros(40), -1
        return torch.tensor(features, dtype=torch.float32), self.labels[idx]

# EmotionModel class using CNN + LSTM
class EmotionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(40, 128)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(128, 64, batch_first=True)
        self.fc2 = nn.Linear(64, 6)  # 6 emotions

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = x.unsqueeze(1)  # Add sequence dimension
        _, (hn, _) = self.lstm(x)
        out = self.fc2(hn.squeeze(0))
        return out

# Training function
def train():
    dataset = EmotionDataset("data/CREMA-D")
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    model = EmotionModel()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0091)

    for epoch in range(15):
        for features, labels in dataloader:
            outputs = model(features)
            loss = criterion(outputs, torch.tensor(labels))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}, Loss: {loss.item()}")

    torch.save(model.state_dict(), "models/emotion_model.pth")

# Main block to execute training
if __name__ == "__main__":
    train()