# Adds a known person to the doorbell
# Usage: python3 enroll.py kumail
import os
import sys
import time
import cv2
import numpy as np
from common import load_models, Camera, find_face, get_embedding, FACES_DIR

NUM_PHOTOS = 10

if len(sys.argv) < 2:
    print("Usage: python3 enroll.py <name>")
    sys.exit()

name = sys.argv[1].lower()
if name == "stranger":
    print("Pick a different name, 'stranger' is used by the program")
    sys.exit()

detector, recognizer = load_models()
cam = Camera()

print("Look at the camera and move your head a little (left, right, up, down)")
print("Press q to cancel")

embeddings = []
last_time = 0

while len(embeddings) < NUM_PHOTOS:
    frame = cam.read()
    if frame is None:
        continue
    display = frame.copy()

    face = find_face(detector, frame)
    if face is not None:
        x, y, w, h = face[:4].astype(int)
        cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
        # take one photo every 0.7 seconds so they are a bit different
        if time.time() - last_time > 0.7:
            embeddings.append(get_embedding(recognizer, frame, face))
            last_time = time.time()
            print("Got photo", len(embeddings), "/", NUM_PHOTOS)

    text = name + ": " + str(len(embeddings)) + "/" + str(NUM_PHOTOS)
    cv2.putText(display, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Enroll", display)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.close()
cv2.destroyAllWindows()

if len(embeddings) == 0:
    print("No photos taken, nothing saved")
    sys.exit()

# average all photos into one embedding for this person
avg = np.mean(embeddings, axis=0)
avg = avg / np.linalg.norm(avg)

os.makedirs(FACES_DIR, exist_ok=True)
np.save(os.path.join(FACES_DIR, name + ".npy"), avg)
print("Saved", name, "using", len(embeddings), "photos")
