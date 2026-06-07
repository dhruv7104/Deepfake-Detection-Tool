import torch
from torchvision import transforms
from PIL import Image
import streamlit as st
from model import EnhancedCNN  # Import the trained model class

# Set up device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = EnhancedCNN().to(device)
model.load_state_dict(torch.load("enhanced_deepfake_cnn.pth", map_location=device))
model.eval()

# Define transform (same as training)
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Prediction function
def predict_image_class(img):
    img = img.convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs, 1)
        confidence = torch.nn.functional.softmax(outputs, dim=1)[0][predicted].item()

    label = "Fake" if predicted == 0 else "Real"
    return label, confidence

# Streamlit UI
st.title("🧠 Deepfake Image Detector")
st.write("Upload an image and click **Detect** to check if it's Real or Fake.")

uploaded_file = st.file_uploader("📤 Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(uploaded_file, use_container_width=True)


    if st.button("🔍 Detect"):
        label, confidence = predict_image_class(image)
        st.success(f"**Prediction: {label}** (Confidence: {confidence * 100:.2f}%)")
