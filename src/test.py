import torch
from torchvision.models import mobilenet_v3_small
from torch.quantization import get_default_qconfig, prepare, convert

from models.kan_model import KANImageClassifier

def load_quantized_model(path):

    # 1. Ricrea la struttura
    # Create model with the same architecture
    model = KANImageClassifier(
        input_channels=3,
        img_size=224,
        num_classes=2,
        feature_dim=64,
        kan_hidden_dims=[32, 24, 16],
        kan_grid=5,
        kan_degree=3,
    )

    model.eval()

    # 2. Fonde i layer della MobileNet
    model.preprocessor.quantize_mobilenet(load_only=True)

    # 4. Carica lo state_dict
    state_dict = torch.load("C:\\Users\\Daniele\\Documents\\vscode\\cnn-kan-image\\experiment_data\\kan_64_32-24-16_grid5_deg3_img224_bs64_lr0.002_wd1e-05_do0.05\\models\\kan_person_detector_quantized.pt", map_location="cpu")
    #print(state_dict.keys())
    model.load_state_dict(state_dict)

    return model

model = load_quantized_model("quantized_model.pth")
model.eval()

x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    y = model(x)
print("✅ Output shape:", y.shape)
