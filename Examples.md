# Devkit Parsing and Loading Functionality
Using the MILUV devkit, retrieving sensor data by timestamp from experiment ``3a`` can be implemented as:
```py
from miluv.data import DataLoader
import numpy as np

mv_3a = DataLoader(
        "3a",
        cir=False,
        barometer=False,
        height=False,
    )

timestamps = np.arange(0, 10, 1)  # Time in sec

data_at_timestamps = mv_3a.data_from_timestamps(timestamps)
```

This example can be made elaborate by selecting specific robots and sensors to fetch from at the given timestamps.
```py
from miluv.data import DataLoader
import numpy as np

mv_3a = DataLoader(
        "3a",
        cir=False,
        barometer=False,
        height=False,
    )

timestamps = np.arange(0, 10, 1)  # Time in sec

robots = ["ifo001", "ifo002"]  # We are leaving out ifo003
sensors = ["imu_px4", "imu_cam"]  # Fetching just the imu data

data_at_timestamps = mv_3a.data_from_timestamps(
    timestamps,
    robots,
    sensors,
    )
```

<!---
# Extended Kalman Filter Benchmarking

To run the extended Kalman filter benchmarking task, run
```
@ shabbir Fill this out please
```

# VIO Benchmarking

To run the VIO benchmarking task, run
```
@ shabbir Fill this out please
```
-->

# AprilTag Detection
## Overview
The MILUV devkit provides an example of AprilTag detection for users to run and modify. To run this example, run
```
$ python examples/ex_detect_apriltags.py
```
in the repository's root directory.

Note that users can safely ignore the following: "warning: count < 8 :(". Once the first image appears on-screen, the user may press any key other than 'escape' to advance the processed image stream forward in time or press 'escape' to end the image stream. A sample image from this example is show below.
![](https://github.com/ndahdah/miluv_wiki/blob/main/doc/_static/apriltag_det.png)

## More details
This example demonstrates how to load images from the MILUV dataset, as shown below,
```py
from miluv.data import DataLoader
import os
import cv2
import apriltag

mv = DataLoader(
    "1c",
    cir=False,
    barometer=False,
)

data = mv.data

img_path = os.path.join(
    mv.exp_dir,
    mv.exp_name,
    "ifo002",
    "color",
)

imgs = [
        cv2.imread(os.path.join(img_path, img)) for img in os.listdir(img_path)
]
# Continued below...
```

We provide an example of AprilTag detection, originally published by Dr. Adrian Rosebrock at https://pyimagesearch.com/2020/11/02/apriltag-with-python/ and modified by Nicholas Dahdah. This code can easily modified to substitute what is below for another detection algorithm.
```py
# ...Continued from above

# YOUR APRILTAG DETECTION CODE BELOW
gray_imgs = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in imgs]
options = apriltag.DetectorOptions(families="tag36h11")
detector = apriltag.Detector(options)
results = [detector.detect(gray) for gray in gray_imgs]

# THIS IS WHERE YOU WOULD PROCESS THE APRILTAG DETECTION RESULTS
for image, result in zip(imgs, results):
    for r in result:
        # extract the bounding box (x, y)-coordinates for the AprilTag
        # and convert each of the (x, y)-coordinate pairs to integers
        (ptA, ptB, ptC, ptD) = r.corners
        ptB = (int(ptB[0]), int(ptB[1]))
        ptC = (int(ptC[0]), int(ptC[1]))
        ptD = (int(ptD[0]), int(ptD[1]))
        ptA = (int(ptA[0]), int(ptA[1]))
        # draw the bounding box of the AprilTag detection
        cv2.line(image, ptA, ptB, (0, 255, 0), 2)
        cv2.line(image, ptB, ptC, (0, 255, 0), 2)
        cv2.line(image, ptC, ptD, (0, 255, 0), 2)
        cv2.line(image, ptD, ptA, (0, 255, 0), 2)
        # draw the center (x, y)-coordinates of the AprilTag
        (cX, cY) = (int(r.center[0]), int(r.center[1]))
        cv2.circle(image, (cX, cY), 5, (0, 0, 255), -1)
        # draw the tag family on the image
        tagFamily = r.tag_family.decode("utf-8")
        cv2.putText(image, tagFamily, (ptA[0], ptA[1] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    # show the output image after AprilTag detection
    cv2.imshow("Image", image)
    key = cv2.waitKey(0)
    # press the escape key to break from the loop
    if key == 27:
        break

cv2.destroyAllWindows()

```

# LOS/NLOS Classification
## Overview
The MILUV devkit provides an example of LOS/NLOS for users to run and modify. To run this example, run
```
$ python examples/ex_los_nlos_classification.py
```
in the repository's root directory.

The output from this example is show below.
![](https://github.com/ndahdah/miluv_wiki/blob/main/doc/_static/lazy_classifier_results.png)

## More details
This example demonstrates how to use CIR data and how to set up MILUV data for machine learning purposes as shown below,
```py
import numpy as np
from sklearn.model_selection import train_test_split
from lazypredict.Supervised import LazyClassifier

from miluv.data import DataLoader

# List of anchor IDs that are NLOS
tag_ids_nlos = [
    1,  # styrofoam
    3,  # plastic
    4,  # wood
]

mv = DataLoader(
    "12c",
    barometer=False,
)

data = mv.data
X = []
y = []

for robot_id in data.keys():
    for anchor_id, cir_data in zip(
            data[robot_id]["uwb_cir"]["to_id"],
            data[robot_id]["uwb_cir"]["cir"],
    ):
        cir_data = cir_data.replace("[", "").replace("]", "").split(", ")
        cir_data = [int(x) for x in cir_data]
         X.append(cir_data)
        if anchor_id in tag_ids_nlos:
            y.append(1)
        else:
            y.append(0)
X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=0,
)
# Continued below...
```

As an example, we use the `lazypredict` library to run a suite of classification techniques for the LOS/NLOS task. This code can easily modified to substitute what is below for another classification algorithm.
```py
#... Continued from above

# YOUR ML CLASSIFIER GOES HERE
clf = LazyClassifier(verbose=0, ignore_warnings=True, custom_metric=None)
models, predictions = clf.fit(X_train, X_test, y_train, y_test)
print(models)
```