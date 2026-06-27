print("Program started")

import cv2
import os
import numpy as np

cat_path = "training_set/cats"
dog_path = "dogs"
print("Loading cats...")

X = []
y = []

# Load cat images
for img_name in os.listdir(cat_path)[:600]:
    img_path = os.path.join(cat_path, img_name)

    img = cv2.imread(img_path)

    if img is not None:
        img = cv2.resize(img, (64, 64))
        X.append(img.flatten())
        y.append(0)  # Cat

print("Loading dogs...")

# Load dog images
for img_name in os.listdir(dog_path)[:600]:
    img_path = os.path.join(dog_path, img_name)

    img = cv2.imread(img_path)

    if img is not None:
        img = cv2.resize(img, (64, 64))
        X.append(img.flatten())
        y.append(1)  # Dog

X = np.array(X)
y = np.array(y)

print("Images loaded:", len(X))
print("Labels loaded:", len(y))

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training images:", len(X_train))
print("Testing images:", len(X_test))

from sklearn.svm import SVC

model = SVC(kernel="linear")

model.fit(X_train, y_train)

print("Model trained successfully!")
predictions = model.predict(X_test)

print(predictions[:10])

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)