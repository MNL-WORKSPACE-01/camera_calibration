import cv2
import json
import numpy as np

CALIB_JSON = "camera_calibration_output/camera_intrinsics.json"

with open(CALIB_JSON, "r", encoding="utf-8") as f:
    calib = json.load(f)

K = np.array(calib["camera_matrix"], dtype=np.float64)
dist = np.array(calib["dist_coeffs"], dtype=np.float64).reshape(-1, 1)

cap = cv2.VideoCapture(1)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 15)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    undistorted = cv2.undistort(frame, K, dist)

    cv2.imshow("raw", frame)
    cv2.imshow("undistorted", undistorted)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()