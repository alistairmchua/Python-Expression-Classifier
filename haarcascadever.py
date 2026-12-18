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
predictor_path = r"shape_predictor_68_face_landmarks.dat" #dlib landmark predictor
haar_cascade_path = r"haarcascade_frontalface_default.xml" # opencv face detection
dataset_path = r"expressions" # folder with the expressions training sets
print("paths loaded...")

#loading both of the models so they are ready to be used
predictor = dlib.shape_predictor(predictor_path) #finds the 68 landmark points on the face
haar_cascade = cv2.CascadeClassifier(haar_cascade_path) #detects the face bounding boxes
print("models loaded...")

#the 4 expressions we are training on, index = class label
#happy = 0, sad = 1, surprised = 2, disgusted = 3, 
expression_folders = ["happy", "sad", "surprised", "disgusted"]
label_mapping = {exp: idx for idx, exp in enumerate(expression_folders)}
print("labels mapped...")

#extracting landmarks
def extract_landmarks(img, rect):
   #dlib only works on grayscale, so need to convert if colour image is given
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) #converts to grayscale
    else:
        gray = img #if grayscale already, dont do anything
    shape = predictor(gray, rect)

    #grab each of the 68 landmarks and store in an array
    coords = np.zeros((68, 2))
    for i in range(68):
        coords[i] = (shape.part(i).x, shape.part(i).y)
    return coords

print("landmarks extracted...")

##empty lists to collect landmarks and their corresponding expression labels
landmarks_all = []
y_all = []

for exp in expression_folders:
    folder_path = os.path.join(dataset_path, exp)
    for file_name in os.listdir(folder_path):
        if not file_name.lower().endswith((".jpg", ".png", ".jpeg")):
            continue #if not an image, skip

        img_path = os.path.join(folder_path, file_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Cannot read image: {img_path}")
            continue #skip if an unreadable file 

        #not all images in the dataset the same size, need to scale 
        #allowing the face detector to have a better chance of finding something
        height, width = img.shape[:2]
        if max(height, width) < 200:
            scale = 2
            img = cv2.resize(img, (0, 0), fx=scale, fy=scale)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        #scan the images for faces
        #minSize ignores anything too small to be a face
        faces = haar_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=5, minSize=(50, 50))

        for (x, y, w, h) in faces:
            rect = dlib.rectangle(int(x), int(y), int(x + w), int(y + h)) #convert to a dlib format
            landmarks = extract_landmarks(img, rect)  # get the 68 landmark points for the face
            landmarks_all.append(landmarks)
            y_all.append(label_mapping[exp]) # stores the matching labels so we know what expression this is for

landmarks_all = np.array(landmarks_all)
y_all = np.array(y_all)


##Generalised Procrustes Analysis 
def procrustes_align(shapes):
    mean_shape = shapes[0].copy() #start with the first shape as an initial
    aligned = []
    for _ in range(10): #repeat 10 times so the mean shape stabilises
        aligned = []
        for s in shapes:
            _, mtx2, _ = procrustes(mean_shape, s) #align face to the current mean
            aligned.append(mtx2)
        mean_shape = np.mean(aligned, axis=0) # recalculate the mean from all aligned faces
    return np.array(aligned), mean_shape

if len(landmarks_all) == 0:
    raise ValueError("No landmarks detected! Check images or detection settings.")

aligned, mean_shape = procrustes_align(landmarks_all)

print("procrustes done...")

##scaling
print("scaling...")
scaler = StandardScaler()
X = aligned.reshape(len(aligned), 68*2) #flatten each face to a single row
X = scaler.fit_transform(X)
pickle.dump(scaler, open("scaler.pkl", "wb"))

##PCA##
#compressing the 136 features down to only the important ones
X = aligned.reshape(len(aligned), 68*2)  # 68 landmarks × 2 coords = 136
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X)
print("classfication of test image started...")

##MLP classifier
print("MLP Classifying...")
#splitting the data before training, 70 train/30 test split
X_train, X_test, y_train, y_test = train_test_split(X_pca, y_all, test_size=0.3, random_state=42)

#3 hidden layers 
#relu stops negative values passing through, adam handles the learning rates automatically
clf = MLPClassifier(
    hidden_layer_sizes=(512, 256, 128),
    activation='relu',
    solver='adam',
    max_iter=1000, #max epochs
    random_state=42, #keeps results reproducible
    early_stopping=True, #stops early if validation loss doesnt improve
    validation_fraction=0.3, #fraction of training data held back for validation
    n_iter_no_change=20, # how many epochs to wait before actually stopping
    verbose=True # prints loss at each epoch so we can see progress
)

clf.fit(X_train, y_train)

#saving the models so we can use them again later for predicitons
#they all need to match what was used during training
pickle.dump(clf, open("mlp_classifier.pkl", "wb"))   # new filename
pickle.dump(pca, open("pca_model.pkl", "wb"))
np.save("mean_shape.npy", mean_shape)

#classifcation on a test image with visuals to showcase landmarks prediction
#using MLP classifier

#function to draw lines on face using the landmarks
#similar approach to what was used in R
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

            x1,y1 = landmarks[group[i]]
            x2,y2 = landmarks[group[i+1]]

            cv2.line(img,(int(x1),int(y1)),(int(x2),int(y2)),(255,255,255),2)

    #ensures eyes and mouth have their last point connect back to their first
    #this allows closed shapes
    loops = [range(36,42),range(42,48),range(48,60),range(60,68)]

    for loop in loops:

        x1,y1 = landmarks[loop[-1]]
        x2,y2 = landmarks[loop[0]]

        cv2.line(img,(int(x1),int(y1)),(int(x2),int(y2)),(255,255,255),2)
    
def classifier(image_path, output_path):
    #loading previously saved models
    clf = pickle.load(open("mlp_classifier.pkl", "rb")) 
    pca = pickle.load(open("pca_model.pkl", "rb"))
    mean_shape = np.load("mean_shape.npy")

    #reading image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")#display error if the image doesnt exist
    
    annotated_img = img.copy() #copying a clean copy to draw landmark lines on later
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    #using haar cascade face detection
    faces = haar_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=5, minSize=(50,50))
    if len(faces) == 0:
        raise ValueError("cannot detect a face in the test image.")

    x, y, w, h = faces[0]
    rect = dlib.rectangle(int(x), int(y), int(x + w), int(y + h))

    #extracting landmarks
    landmarks = extract_landmarks(img, rect)

    _, aligned_lmk, _ = procrustes(mean_shape, landmarks)

    X_vec = aligned_lmk.reshape(1, 68*2)
    X_pca_vec = pca.transform(X_vec)

    #predicting expression
    pred_class = clf.predict(X_pca_vec)[0]
    pred_label = expression_folders[pred_class]
    print(f"Predicted expression: {pred_label}")

    #drawing the landmarks onto the face
    for (x_lmk, y_lmk) in landmarks:
        draw_face_mesh(annotated_img, landmarks)  #landmarks on face

    cv2.rectangle(annotated_img, (x, y), (x + w, y + h), (255, 0, 0), 10)  # blue rectangle

    text_position = (x, max(y - 10, 0))  # ensures text is above face
    cv2.putText(annotated_img, f"Prediction: {pred_label}", text_position,
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    #saving image
    cv2.imwrite(output_path, annotated_img)
    print(f"saved as: {output_path}") #will print and show what it will be named as

#paths to images that want to be tested on
#need to specify specifc path for it to work
test_image_path = r"images\test_images\mehappy.jpg"
output_annotated_path = r"images\landmarks\mehappyMLP_landmarks.jpg" #name and location of the output after annotation

classifier(test_image_path, output_annotated_path)