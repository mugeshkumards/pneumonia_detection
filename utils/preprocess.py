# utils/preprocess.py
import torchvision.transforms as T
from PIL import Image

# For inference (single image)
def preprocess_pil(image: Image.Image):
    # X-rays are grayscale; we normalize to match ResNet expectations later
    transform = T.Compose([
        T.Resize((224, 224)),
        T.Grayscale(num_output_channels=1),
        T.ToTensor(),
        T.Normalize(mean=[0.5], std=[0.5]),
    ])
    return transform(image).unsqueeze(0)  # [1,1,224,224]
