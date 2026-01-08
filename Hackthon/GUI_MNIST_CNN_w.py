#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 16 13:06:35 2025

@author: anil
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Digit Drawing GUI for MNIST Model Prediction
@author: anil
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageOps
import tkinter as tk
from tkinter import Button, Label

# ------------------- CNN Model -------------------
class CNN_MNIST(nn.Module):
    def __init__(self, num_classes=10):
        super(CNN_MNIST, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.drop1 = nn.Dropout(0.25)

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.drop2 = nn.Dropout(0.25)

        self.fc1 = nn.Linear(64 * 7 * 7, 128)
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

# ------------------- Load Model -------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN_MNIST(num_classes=10).to(device)
model.load_state_dict(torch.load("mnist_cnn.pth", map_location=device))
model.eval()

# Preprocessing for MNIST
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# ------------------- GUI -------------------
class DrawDigitApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Draw a Digit (0-9)")

        self.canvas = tk.Canvas(root, width=200, height=200, bg="white", cursor="cross")
        self.canvas.pack(pady=10)

        self.label = Label(root, text="Draw a digit and click Predict", font=("Arial", 14))
        self.label.pack(pady=10)

        self.btn_predict = Button(root, text="Predict", command=self.predict_digit, font=("Arial", 12))
        self.btn_predict.pack(side="left", padx=20)

        self.btn_clear = Button(root, text="Clear", command=self.clear_canvas, font=("Arial", 12))
        self.btn_clear.pack(side="right", padx=20)

        # Drawing setup
        self.canvas.bind("<B1-Motion>", self.draw)

    def draw(self, event):
        x, y = event.x, event.y
        r = 8  # thickness
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="black", outline="black")

    def clear_canvas(self):
        self.canvas.delete("all")
        self.label.config(text="Draw a digit and click Predict")

    def predict_digit(self):
        # Save canvas as image
        self.canvas.update()
        self.canvas.postscript(file="digit.ps", colormode="color")

        # Convert PS → PIL image
        img = Image.open("digit.ps").convert("L")
        img = ImageOps.invert(img)  # make background black, digit white
        img = img.crop(img.getbbox())  # crop to content

        # Preprocess
        img_tensor = transform(img).unsqueeze(0).to(device)

        # Predict
        with torch.no_grad():
            output = model(img_tensor)
            pred = output.argmax(dim=1, keepdim=True).item()

        self.label.config(text=f"Predicted Digit: {pred}", fg="blue")

# ------------------- Run -------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = DrawDigitApp(root)
    root.mainloop()
