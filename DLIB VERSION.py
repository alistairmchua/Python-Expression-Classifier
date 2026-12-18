#using dataset: https://www.kaggle.com/datasets/msambare/fer2013 to train model
#using python 3.11.9

import os
import cv2
import dlib
import pickle
import numpy as np
import pandas as pd
from scipy.spatial import procrustes
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier 
from sklearn.model_selection import train_test_split
print("start...")

#defining the paths
predictor_path = r"shape_predictor_68_face_landmarks.dat"  # dlib landmark predictor
dataset_path = r"expressions"                               # folder with the expression training sets
print("paths loaded...")

# loading both models so they are ready to use
predictor = dlib.shape_predictor(predictor_path)   # finds the 68 landmark points on the face
detector = dlib.get_frontal_face_detector()        # dlib's own face detector, more accurate than haar cascade
print("models loaded...")

# the 4 expressions we are training on, index = class label
# happy = 0, sad = 1, surprised = 2, disgusted = 3
expression_folders = ["happy", "sad", "surprised", "disgusted"]
label_mapping = {exp: idx for idx, exp in enumerate(expression_folders)}
print("labels mapped...")

def extract_landmarks(img, rect):
    # dlib only works on grayscale, so convert if a colour image is given
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img  # already grayscale, nothing to do

    shape = predictor(gray, rect)

    # grab each of the 68 landmarks and store them in an array
    coords = np.zeros((68, 2))
    for i in range(68):
        coords[i] = (shape.part(i).x, shape.part(i).y)
    return coords

print("landmarks extracted...")

# empty lists to collect landmarks and their corresponding expression labels
landmarks_all = []
y_all = []

for exp in expression_folders:
    folder_path = os.path.join(dataset_path, exp)
    for file_name in os.listdir(folder_path):
        if not file_name.lower().endswith((".jpg", ".png", ".jpeg")):
            continue  # skip anything that isn't an image

        img_path = os.path.join(folder_path, file_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Cannot read image: {img_path}")
            continue  # skip unreadable files

        # not all dataset images are the same size — upscale small ones
        # so the detector has a better chance of finding a face
        height, width = img.shape[:2]
        if max(height, width) < 200:
            scale = 2
            img = cv2.resize(img, (0, 0), fx=scale, fy=scale)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # upsample once (the 1) to catch smaller faces in the image
        faces = detector(gray, 1)

        # rect comes back as a dlib rectangle directly, no conversion needed
        for rect in faces:
            landmarks = extract_landmarks(img, rect)  # get the 68 landmark points
            landmarks_all.append(landmarks)
            y_all.append(label_mapping[exp])  # store the matching label

landmarks_all = np.array(landmarks_all)
y_all = np.array(y_all)


# Generalised Procrustes Analysis
def procrustes_align(shapes):
    mean_shape = shapes[0].copy()  # start with the first shape as the initial reference
    aligned = []
    for _ in range(10):  # repeat 10 times so the mean shape stabilises
        aligned = []
        for s in shapes:
            _, mtx2, _ = procrustes(mean_shape, s)  # align this face to the current mean
            aligned.append(mtx2)
        mean_shape = np.mean(aligned, axis=0)  # recalculate mean from all aligned faces
    return np.array(aligned), mean_shape

if len(landmarks_all) == 0:
    raise ValueError("No landmarks detected! Check images or detection settings.")

aligned, mean_shape = procrustes_align(landmarks_all)
print("procrustes done...")

# scaling
# MLP is sensitive to feature scale so we normalise to mean=0, std=1
print("scaling...")
scaler = StandardScaler()
X = aligned.reshape(len(aligned), 68*2)  # flatten each face to a single row of 136 values
X = scaler.fit_transform(X)
pickle.dump(scaler, open("scaler.pkl", "wb"))

# PCA
# compress the 136 features down to only the important ones
# keeping enough to explain 95% of the variance
X = aligned.reshape(len(aligned), 68*2)
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X)
print(f"PCA kept {X_pca.shape[1]} components")
print("classification started...")

# MLP classifier
print("MLP Classifying...")
# 70/30 train test split
X_train, X_test, y_train, y_test = train_test_split(X_pca, y_all, test_size=0.3, random_state=42)

# 3 hidden layers getting progressively smaller (512 → 256 → 128)
# relu stops negative values passing through, adam handles learning rates automatically
# early stopping halts training if validation loss stops improving
clf = MLPClassifier(
    hidden_layer_sizes=(512, 256, 128),
    activation='relu',
    solver='adam',
    max_iter=1000,               # max epochs before giving up
    random_state=42,             # keeps results reproducible
    early_stopping=True,         # stops if validation loss plateaus
    validation_fraction=0.3,     # portion of training data held back for validation
    n_iter_no_change=20,         # epochs to wait before actually stopping
    verbose=True                 # prints loss at each epoch
)

clf.fit(X_train, y_train)
print(f"Test accuracy: {clf.score(X_test, y_test):.2f}")

# save all models so they can be reloaded for predictions later
# they all need to match what was used during training
pickle.dump(clf, open("mlp_classifier.pkl", "wb"))
pickle.dump(pca, open("pca_model.pkl", "wb"))
np.save("mean_shape.npy", mean_shape)


# draws a wireframe over the face by connecting adjacent landmark points
# grouped by facial region so lines stay within each feature
# similar approach to what was used in R
def draw_face_mesh(img, landmarks):
    groups = [
        range(0,17),      # jaw
        range(17,22),     # right brow
        range(22,27),     # left brow
        range(27,31),     # nose bridge
        range(31,36),     # nose bottom
        range(36,42),     # right eye
        range(42,48),     # left eye
        range(48,60),     # outer lip
        range(60,68)      # inner lip
    ]

    for group in groups:
        for i in range(len(group)-1):
            x1, y1 = landmarks[group[i]]
            x2, y2 = landmarks[group[i+1]]
            cv2.line(img, (int(x1),int(y1)), (int(x2),int(y2)), (255,255,255), 2)

    # connect the last point back to the first for eyes and mouth
    # so they form closed shapes rather than open curves
    loops = [range(36,42), range(42,48), range(48,60), range(60,68)]
    for loop in loops:
        x1, y1 = landmarks[loop[-1]]
        x2, y2 = landmarks[loop[0]]
        cv2.line(img, (int(x1),int(y1)), (int(x2),int(y2)), (255,255,255), 2)


def classifier(image_path, output_path):
    # load the saved models — must match the pipeline used during training
    clf = pickle.load(open("mlp_classifier.pkl", "rb"))
    pca = pickle.load(open("pca_model.pkl", "rb"))
    mean_shape = np.load("mean_shape.npy")

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    annotated_img = img.copy()  # keep a clean copy to draw on later
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # detect the face using dlib — upsample once to catch smaller faces
    faces = detector(gray, 1)
    if len(faces) == 0:
        raise ValueError("Cannot detect a face in the test image.")

    # take the first detected face
    # extract x, y, w, h from the dlib rect so we can still draw the bounding box
    rect = faces[0]
    x, y, w, h = rect.left(), rect.top(), rect.width(), rect.height()

    landmarks = extract_landmarks(img, rect)  # get the 68 landmark points

    # align to the training mean shape so coordinates are in the same space
    # the model was trained on — skipping this would give wrong predictions
    _, aligned_lmk, _ = procrustes(mean_shape, landmarks)

    # flatten and apply PCA, same as during training
    X_vec = aligned_lmk.reshape(1, 68*2)
    X_pca_vec = pca.transform(X_vec)

    # predict and convert the numeric class back to a readable label
    pred_class = clf.predict(X_pca_vec)[0]
    pred_label = expression_folders[pred_class]
    print(f"Predicted expression: {pred_label}")

    # draw the face mesh and bounding box on the colour image
    draw_face_mesh(annotated_img, landmarks)
    cv2.rectangle(annotated_img, (x, y), (x + w, y + h), (255, 0, 0), 10)  # blue box

    # place the predicted label just above the bounding box
    # clamped to at least y=0 so it doesn't go off the top of the image
    text_position = (x, max(y - 10, 0))
    cv2.putText(annotated_img, f"Prediction: {pred_label}", text_position,
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imwrite(output_path, annotated_img)
    print(f"saved as: {output_path}")


# point these at whatever image you want to test
test_image_path = r"images\test_images\sunoo.jpg"
output_annotated_path = r"images\landmarks\sunooTEST_landmarks.jpg"

classifier(test_image_path, output_annotated_path)
