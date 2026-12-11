
import torch
from models.fnn_model import FNNIntentClassifier

# Load the saved model and preprocessing objects
CHECKPOINT_PATH = "models/fnn_checkpoint_improved.pt"

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=torch.device("cpu"),
    weights_only=False
)

vectorizer = checkpoint["vectorizer"]
encoder = checkpoint["encoder"]
input_size = checkpoint["input_size"]

# Recreate the FNN model
model = FNNIntentClassifier(
    input_size=input_size,
    hidden_size=64,
    num_classes=len(encoder.classes_)
)

model.load_state_dict(checkpoint["model_state"])
model.eval()


def predict_intent(text):
    # Convert input text into TF-IDF features
    features = vectorizer.transform([text]).toarray()

    # Convert features into a PyTorch tensor
    features = torch.tensor(features, dtype=torch.float32)

    # Predict intent
    with torch.no_grad():
        outputs = model(features)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_class = torch.max(
            probabilities, dim=1
        )

    intent = encoder.inverse_transform(
        [predicted_class.item()]
    )[0]

    return {
        "intent": intent,
        "confidence": confidence.item() * 100
    }
