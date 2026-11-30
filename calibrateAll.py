import cv2
import numpy as np
import glob
# import yaml

import ruamel.yaml

def format2yaml(data):
    return np.asarray(data).squeeze().tolist()


# Checkboard dimensions
CHECKERBOARD = (10, 7)
subpix_criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    100,
    1e-6,
)

objp = np.zeros(
    (CHECKERBOARD[0] * CHECKERBOARD[1], 3),
    dtype=np.float32,
)
objp[:, :2] = np.mgrid[
    0:CHECKERBOARD[0], 0:CHECKERBOARD[1]
].T.reshape(-1, 2)

# Arrays to store object points and image points from all the images.
objpoints = [] # 3d point in real world space
imgpoints = [] # 2d points in image plane.

i_count = 0 
images = sorted(glob.glob('./images/*.png'))
image_size = None
for fname in images:
    print(fname)

    img = cv2.imread(fname)
    if img is None:
        print(f"Skipping unreadable image: {fname}")
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    current_size = gray.shape[::-1]

    if image_size is None:
        image_size = current_size
    elif current_size != image_size:
        raise ValueError(f"Image dimensions differ: {fname}")

    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)
    if ret == True:
        objpoints.append(objp)
        
        corners2 = cv2.cornerSubPix(gray,corners,(3,3),(-1,-1),subpix_criteria)
        imgpoints.append(corners2)
        i_count += 1
        
        # Draw and display the corners
        cv2.drawChessboardCorners(img, CHECKERBOARD, corners2, ret)
        cv2.imshow('img', img)
        cv2.waitKey(1)
    
    # if i_count > 40:
    #     break
 
cv2.destroyAllWindows()


if len(objpoints) < 10:
    raise RuntimeError(
        f"Only {len(objpoints)} valid checkerboard images found. "
        "Collect at least 10 varied views."
    )

retval, K, D, rvecs, tvecs = cv2.calibrateCamera(
    objpoints,
    imgpoints,
    image_size,
    None,
    None,
    flags=0,
    criteria=subpix_criteria,
)

print("Camera matrix:\n", K)
print("Distortion coefficients:\n", D)
print(f"RMS reprojection error: {retval:.4f} pixels")

j_dict = {
    "camera_name": "macbook_builtin",
    "image_width": image_size[0],
    "image_height": image_size[1],
    "distortion_model": "plumb_bob",

    "camera_matrix": {
        "rows": K.shape[0],
        "cols": K.shape[1],
        "data": format2yaml(K),
    },

    "distortion_coefficients": {
        "rows": D.shape[0],
        "cols": D.shape[1],
        "data": format2yaml(D),
    },

    "rectification_matrix": {
        "rows": 3,
        "cols": 3,
        "data": format2yaml(np.eye(3)),
    },

    "projection_matrix": {
        "rows": 3,
        "cols": 4,
        "data": format2yaml(
            np.hstack((K, np.zeros((3, 1))))
        ),
    },

    "reprojectionError": float(retval),
    "images_used": len(objpoints),
}

yaml = ruamel.yaml.YAML()
yaml.indent(mapping=4, sequence=6, offset=3)
yaml.default_flow_style = None

with open("macbook_calibration.yaml", "w") as outfile:
    yaml.dump(j_dict, outfile)

print("Saved calibration to macbook_calibration.yaml")
