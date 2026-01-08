#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CNN for MNIST-like dataset stored in folders
Author: anil
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image
import matplotlib.pyplot as plt


# ---------------- CNN Model ---------------- #
class CNN_MNIST(nn.Module):
    def __init__(self, num_classes=10):
        super(CNN_MNIST, self).__init__()
        # Conv block 1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)   # 28x28 → 28x28
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)  # 28x28 → 28x28
        self.pool1 = nn.MaxPool2d(2, 2)                           # 28x28 → 14x14
        self.drop1 = nn.Dropout(0.25)

        # Conv block 2
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  # 14x14 → 14x14
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)  # 14x14 → 14x14
        self.pool2 = nn.MaxPool2d(2, 2)                           # 14x14 → 7x7
        self.drop2 = nn.Dropout(0.25)

        # Fully connected
        self.fc1 = nn.Linear(64 * 7 * 7, 128)   # flatten
        self.drop3 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool1(x)
        x = self.drop1(x)

        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = self.pool2(x)
        x = self.drop2(x)

        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.drop3(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


# ---------------- Dataset & Dataloaders ---------------- #
def get_dataloaders(data_dir, batch_size=64):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),  # ensure 1 channel
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))    # MNIST mean/std
    ])

    train_data = datasets.ImageFolder(root=f"{data_dir}/train", transform=transform)
    test_data = datasets.ImageFolder(root=f"{data_dir}/test", transform=transform)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader


# ---------------- Training Function ---------------- #
def train_model(model, device, train_loader, optimizer, epochs=5):
    model.train()
    for epoch in range(1, epochs+1):
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = F.nll_loss(output, target)
            loss.backward()
            optimizer.step()

            if batch_idx % 100 == 0:
                print(f"Epoch {epoch} [{batch_idx*len(data)}/{len(train_loader.dataset)}] Loss: {loss.item():.6f}")


# ---------------- Evaluation Function ---------------- #
def test_model(model, device, test_loader):
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    print(f"Test Accuracy: {100. * correct / len(test_loader.dataset):.2f}%")


# ---------------- Custom Image Prediction ---------------- #
def test_custom_image(model, device, image_path):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    img = Image.open(image_path)
    img_tensor = transform(img).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        output = model(img_tensor)
        pred = output.argmax(dim=1, keepdim=True).item()

    plt.imshow(img.convert("L"), cmap="gray")
    plt.title(f"Predicted Label: {pred}")
    plt.axis("off")
    plt.show()

    return pred


# ---------------- Main ---------------- #
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN_MNIST(num_classes=10).to(device)

    # Load data from folder
    train_loader, test_loader = get_dataloaders("mnist_images", batch_size=64)

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Train & test
    train_model(model, device, train_loader, optimizer, epochs=50)
    test_model(model, device, test_loader)

    # Save model
    torch.save(model.state_dict(), "mnist_cnn.pth")

    # Predict a single custom image
    image_path = "/home/anil/Documents/Python_Code/Hackthon/mnist_images/test/0/611.png"
    pred = test_custom_image(model, device, image_path)
    print("Predicted:", pred)
