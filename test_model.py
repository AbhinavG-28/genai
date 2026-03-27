import torch
import cv2
import scipy.io
import matplotlib.pyplot as plt
from torchvision import transforms
from src.model import get_model

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load class names
meta = scipy.io.loadmat("data/car_devkit/devkit/cars_meta.mat")
class_names = [c[0] for c in meta['class_names'][0]]

# Load model
num_classes = len(class_names)
model = get_model(num_classes)
model.load_state_dict(torch.load("outputs/best.pth", weights_only=True))
model.to(device)
model.eval()

# Transform
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Load image (change path)
img_path = "test.jpg"
image = cv2.imread(img_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

input_tensor = transform(image).unsqueeze(0).to(device)

# Predict
with torch.no_grad():
    output = model(input_tensor)
    pred = output.argmax(1).item()

# Show result
print("Predicted:", class_names[pred])

plt.imshow(image)
plt.title(class_names[pred])
plt.axis("off")
plt.show()