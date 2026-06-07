# predict.py
import torch
from torchvision import transforms
from PIL import Image
from model import EnhancedCNN  # Import your model class (make sure it's in the same directory)

# Define the same transform as in training
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load the trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EnhancedCNN().to(device)
model.load_state_dict(torch.load("enhanced_deepfake_cnn.pth"))
model.eval()

# Prediction function
def predict_image_class(img_path):
    img = Image.open(img_path).convert("RGB")  # Ensure image is in RGB mode
    img_tensor = transform(img).unsqueeze(0).to(device)  # Add batch dimension and move to device
    
    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs, 1)  # Get the predicted class
        confidence = torch.nn.functional.softmax(outputs, dim=1)[0][predicted].item()  # Get the confidence of prediction
        
    label = "Fake" if predicted == 0 else "Real"
    return label, confidence




