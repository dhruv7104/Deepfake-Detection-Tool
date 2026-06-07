import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# 1. Data Preparation

# Data Transformation
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(), 
    transforms.RandomRotation(10),      
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


train_dir = "dataset/train"
test_dir = "dataset/test"

# Load datasets
train_dataset = ImageFolder(root=train_dir, transform=transform)
test_dataset = ImageFolder(root=test_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


# 2. Define CNN Model 

class EnhancedCNN(nn.Module):
    def __init__(self):
        super(EnhancedCNN, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), #store imp featuers and remove unnecessary features 
            nn.BatchNorm2d(32),  # Batch Normalization
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.BatchNorm2d(64),  # Batch Normalization
            nn.Flatten(),
            nn.Linear(64 * 32 * 32, 128), nn.ReLU(),
            nn.Dropout(0.5),  # Dropout
            nn.Linear(128, 2)  # 2 classes: Real, Fake
        )

    def forward(self, x):
        return self.net(x)

# Instantiate model
model = EnhancedCNN().to(device)

# 3. Train Model

# Loss and optimizer
criterion = nn.CrossEntropyLoss() 
optimizer = optim.Adam(model.parameters(), lr=0.001) 

print("\nStarting training...")
num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0 #store total loss 
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad() # reset gradient
        loss.backward() #calculate loss from gradient
        optimizer.step() #updates weights

        running_loss += loss.item() #Add total loss

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss:.4f}")


# 4. Evaluate Model

model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
print(f"\nTest Accuracy: {accuracy:.2f}%")


# 5. Save the Model

torch.save(model.state_dict(), "enhanced_deepfake_cnn.pth")
print("Model saved as enhanced_deepfake_cnn.pth")
