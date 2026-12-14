"""Canonical object IDs for Final YOLO training and vehicle inference."""

SIGNS = ("stop", "pedestrian", "rail", "blocked")
OBJECTS = tuple("real_" + sign for sign in SIGNS) + ("decoy_sign", "cone", "vehicle", "unknown_sign")
