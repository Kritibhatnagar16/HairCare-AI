import glob
import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("model.h5", compile=False)

for folder in ["bald", "notbald"]:
    paths = glob.glob(f"static/images/samples/{folder}/*")
    # Same preprocessing as your training notebook
    x = np.array([cv2.resize(cv2.imread(p), (224, 224)) for p in paths]) / 255.0
    scores = model.predict(x, verbose=0)[:, 0]
    print(folder, "| images:", len(paths), "| app would say bald:", int((scores >= 0.5).sum()))