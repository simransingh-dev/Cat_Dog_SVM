import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

data = []
labels = []

path = "dataset"

for image in os.listdir(path):
    img_path = os.path.join(path, image)

    img = cv2.imread(img_path)

    if img is None:
        continue

    img = cv2.resize(img, (64, 64))
    img = img.flatten()

    data.append(img)

    if image.startswith("cat"):
        labels.append(0)
    elif image.startswith("dog"):
        labels.append(1)

data = np.array(data)
labels = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    random_state=42
)

model = SVC()

print("Training model...")
model.fit(X_train, y_train)

prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("Accuracy:", accuracy)