import os
import cv2
import numpy as np
import face_recognition
import pickle

# Path to the folder containing images.
# You can organize Images/ with files like "Alice1.jpg", "Bob_1.png", or subfolders per person.
path = 'Images'
images = []
names = []
encodeListKnown = []
encodeNames = []

# Walk the Images directory.
# Supports either flat files or subfolders:
# - If Images contains files, each filename (without ext) is taken as name.
# - If Images contains folders, folder name is used and all images inside are treated as that person's images.
if not os.path.exists(path):
    raise FileNotFoundError(f"Images directory not found: {path}")

# Helper to load all image file paths for a given folder
def list_image_files(folder):
    valid_ext = ('.jpg', '.jpeg', '.png', '.bmp')
    return [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(valid_ext)]

# Detect if subfolders exist
entries = [e for e in os.listdir(path)]
has_subfolders = any(os.path.isdir(os.path.join(path, e)) for e in entries)

if has_subfolders:
    # Each subfolder is a person's images
    for person_folder in entries:
        folder_path = os.path.join(path, person_folder)
        if not os.path.isdir(folder_path):
            continue
        image_files = list_image_files(folder_path)
        for img_path in image_files:
            img = cv2.imread(img_path)
            if img is None:
                print(f"Warning: could not read image {img_path}, skipping.")
                continue
            images.append(img)
            names.append(person_folder)
else:
    # Flat folder where filename (without ext) is the person's label
    image_files = list_image_files(path)
    for img_path in image_files:
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: could not read image {img_path}, skipping.")
            continue
        images.append(img)
        # Name from filename without extension
        base = os.path.splitext(os.path.basename(img_path))[0]
        names.append(base)

def findEncodings(images, names, model='small'):
    """
    Returns two parallel lists:
      - encodeList (list of 128-d numpy arrays)
      - encodeNames (list of names, same length as encodeList)
    model: 'small' (faster) or 'large' (more accurate but slower)
    """
    encodeList = []
    encodeNames = []
    for img, name in zip(images, names):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Optionally: detect face locations first for more robust encoding of large images
        face_locations = face_recognition.face_locations(rgb, model='hog')
        encodings = face_recognition.face_encodings(rgb, known_face_locations=face_locations, model=model)
        if not encodings:
            print(f"Warning: no faces found in image for '{name}'. Skip this image.")
            continue
        # There may be multiple faces in one image; we'll take each encoding and map to the same name
        for enc in encodings:
            encodeList.append(enc)
            encodeNames.append(name)
    return encodeList, encodeNames

print("Encoding faces (this may take a few seconds)...")
encodeListKnown, encodeNames = findEncodings(images, names, model='small')
print(f"Encoding complete. Total encodings: {len(encodeListKnown)}")

# Save encodings and names to a file (tuple: (encodings_list, names_list))
with open('encodings.pkl', 'wb') as f:
    pickle.dump((encodeListKnown, encodeNames), f)

print("Encodings saved to encodings.pkl")
