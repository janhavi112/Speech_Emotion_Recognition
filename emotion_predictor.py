import torch
from train_model import EmotionModel
from utils.audio_features import extract_features

# Load the trained model
model = EmotionModel()
model.load_state_dict(torch.load("models/emotion_model.pth"))
model.eval()

# Path to your test audio file
#test_file = "test_audio/test.wav"

test_file = "test_audio/1001_IEO_DIS_HI.wav"

# Extract features and predict
features = extract_features(test_file)
if features is not None:
    with torch.no_grad():
        output = model(torch.tensor(features, dtype=torch.float32))
        predicted = torch.argmax(output).item()

    emotion_map = {
        0: "Neutral", 1: "Happy", 2: "Sad",
        3: "Angry", 4: "Fear", 5: "Disgust"
    }
    print(f"Predicted Emotion: {emotion_map.get(predicted, 'Unknown')}")
else:
    print("Failed to extract features from the audio file.")