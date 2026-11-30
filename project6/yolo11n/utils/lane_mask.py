"""Bright lane-tape segmentation adapted from Project 4 preprocessing.py."""
import cv2
import numpy as np


DEFAULT_PARAMS = {"delta": 70, "th_top": 35, "delta_top": 40, "tophat": 21,
                  "thick": 31, "min_area": 40}


# Elliptical structuring element for OpenCV morphology
def _ellipse(k):
    # Round to an odd size of at least 3
    k = max(3, int(round(k)) | 1)
    # k x k ellipse
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


# Detect lane tape pixels in a frame
def lane_mask(bgr, delta=70, th_top=35, delta_top=40, tophat=21, thick=31, min_area=40):
    """uint8 mask (255 = lane tape) of a BGR uint8 image."""
    # Frame height and width
    h, w = bgr.shape[:2]
    # Scale factor for kernel sizes relative to the 224-px tuning size
    s = w / 224.0
    # LAB lightness channel (brightness independent of colour cast)
    L = cv2.cvtColor(np.ascontiguousarray(bgr), cv2.COLOR_BGR2LAB)[..., 0]
    # Floor brightness: 40th percentile of the lower middle of the image
    floor = float(np.percentile(L[h // 2:, w // 4:3 * w // 4], 40))

    # Pixels much brighter than the floor: tape of any width
    bright = (L > floor + delta).astype(np.uint8)
    # Remove single-pixel noise from the bright mask
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, _ellipse(3))
    # White top-hat: how much brighter a pixel is than its neighbourhood
    stripe = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, _ellipse(tophat * s))
    # Thin bright stripes that are also clearly brighter than the floor (far, thin tape)
    thin = ((stripe > th_top) & (L > floor + delta_top)).astype(np.uint8)
    # Candidate tape pixels
    m = bright | thin

    # thick bright areas high up = walls / floor outside the track
    thick_m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _ellipse(thick * s))
    # Separate the thick areas into connected blobs
    n, lab, st, _ = cv2.connectedComponentsWithStats(thick_m, connectivity=8)
    # Check every thick blob (label 0 is the background)
    for k in range(1, n):
        # Top row and height of the blob
        y, hh = st[k, cv2.CC_STAT_TOP], st[k, cv2.CC_STAT_HEIGHT]
        # Keep it as "to remove" only if it is high up or touches the top edge
        if not (y + hh < 0.55 * h or y == 0):
            # Thick but low: wide tape near the camera, so do not remove it
            thick_m[lab == k] = 0
    # Remove the walls / background (slightly grown) from the candidates
    m[cv2.dilate(thick_m, _ellipse(5)) > 0] = 0

    # Connected blobs of the remaining candidates
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    # Pixel count of every blob
    area = st[:, cv2.CC_STAT_AREA]
    # Bottom row of every blob
    bottom = st[:, cv2.CC_STAT_TOP] + st[:, cv2.CC_STAT_HEIGHT]
    # Keep blobs that are big enough and not small blobs in the top quarter
    keep = (area >= min_area * s * s) & ~((bottom < 0.25 * h) & (area < 150 * s * s))
    # Never keep the background label
    keep[0] = False
    # Look up every pixel's blob and turn the result into a 0 / 255 mask
    return keep[lab].astype(np.uint8) * 255
