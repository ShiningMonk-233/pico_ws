#!/usr/bin/env python3

import cv2
import numpy as np
import argparse


# ============================================================
# Utility: Order points as TL, TR, BR, BL
# ============================================================
def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # Top-left
    rect[2] = pts[np.argmax(s)]   # Bottom-right

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # Top-right
    rect[3] = pts[np.argmax(diff)]  # Bottom-left

    return rect


# ============================================================
# Detect Most Infected Plant in a Block
# ============================================================
def detect_infected(block, prefix):

    hsv = cv2.cvtColor(block, cv2.COLOR_BGR2HSV)

    # Yellow range
    lower_y = np.array([15, 100, 100])
    upper_y = np.array([35, 255, 255])

    # Brown range
    lower_b = np.array([5, 50, 50])
    upper_b = np.array([20, 200, 200])

    mask_y = cv2.inRange(hsv, lower_y, upper_y)
    mask_b = cv2.inRange(hsv, lower_b, upper_b)

    mask = cv2.bitwise_or(mask_y, mask_b)

    h, w = mask.shape
    segment_width = w // 6

    max_infection = 0
    infected_plant = "None"
    threshold = 500  # Tune if needed

    for i in range(6):
        segment = mask[:, i * segment_width:(i + 1) * segment_width]
        infection_score = cv2.countNonZero(segment)

        if infection_score > max_infection and infection_score > threshold:
            max_infection = infection_score
            infected_plant = chr(ord('A') + i)

    if infected_plant == "None":
        return f"{prefix}-Healthy"

    return f"{prefix}{infected_plant}"


# ============================================================
# Main Processing Function
# ============================================================
def process_image(image_path):

    image = cv2.imread(image_path)
    if image is None:
        raise Exception("Image not found")

    # ArUco Detection (New OpenCV API)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

    corners, ids, _ = detector.detectMarkers(image)

    if ids is None or len(ids.flatten()) < 4:
        raise Exception("Four markers not detected")

    detected_ids = ids.flatten().tolist()

    # Compute Homography
    src_points = []

    for corner in corners:
        pts = corner[0]
        center = np.mean(pts, axis=0)
        src_points.append(center)

    src_points = np.array(src_points, dtype="float32")
    src_points = order_points(src_points)

    dst_points = np.array([
        [0, 0],
        [600, 0],
        [600, 600],
        [0, 600]
    ], dtype="float32")

    H = cv2.getPerspectiveTransform(src_points, dst_points)
    warped = cv2.warpPerspective(image, H, (600, 600))

    # Crop Plant Blocks (adjust if needed)
    block1 = warped[100:300, 50:250]
    block2 = warped[100:300, 350:550]

    infected_block1 = detect_infected(block1, "P1")
    infected_block2 = detect_infected(block2, "P2")

    return detected_ids, infected_block1, infected_block2


# ============================================================
# Entry Point with Argument Parser
# ============================================================
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Plant Infection Detection using ArUco and HSV"
    )
    parser.add_argument(
        "--image",
        required=True,
        help="Path to input image"
    )

    args = parser.parse_args()

    detected_ids, infected_block1, infected_block2 = process_image(args.image)

    with open("output.txt", "w") as f:
        f.write(f"Detected marker IDs: {detected_ids}\n\n")
        f.write(f"Infected plant in Block 1: {infected_block1}\n")
        f.write(f"Infected plant in Block 2: {infected_block2}\n")

    print("Processing complete. Results saved to output.txt")