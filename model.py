import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image

CLASS_NAMES = [
    "Healthy",
    "Coccidiosis",
    "Newcastle disease",
    "Marek's disease",
    "Infectious bronchitis",
    "Avian influenza",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PoultryDiseaseCNN(nn.Module):
    def __init__(self, num_classes=len(CLASS_NAMES)):
        super(PoultryDiseaseCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 28 * 28, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def load_model(weight_path="model.pth"):
    model = PoultryDiseaseCNN().to(DEVICE)
    try:
        model.load_state_dict(torch.load(weight_path, map_location=DEVICE))
        model.eval()
    except FileNotFoundError:
        print(f"Warning: model file '{weight_path}' not found. Using untrained model.")
        model.eval()
    return model


def predict_image(model, image: Image.Image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
        index = int(probabilities.argmax())
        return CLASS_NAMES[index], float(probabilities[index])
