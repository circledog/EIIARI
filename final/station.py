"""Resolve station photos or camera frames without operating the vehicle."""
from pathlib import Path


def marker_id(image, min_fraction=0):
    """Return a visible machine-readable identifier, or None."""
    import cv2
    if image is None:
        raise ValueError("無法讀取站點圖")
    qr, corners, _ = cv2.QRCodeDetector().detectAndDecode(image)
    if qr:
        return qr if marker_large_enough(corners, image, min_fraction) else None
    if hasattr(cv2, "aruco") and hasattr(cv2.aruco, "DICT_APRILTAG_36h11"):
        api = cv2.aruco
        dictionary = api.getPredefinedDictionary(api.DICT_APRILTAG_36h11)
        detect = api.ArucoDetector(dictionary).detectMarkers if hasattr(api, "ArucoDetector") else (
            lambda frame: api.detectMarkers(frame, dictionary))
        corners, ids, _ = detect(image)
        if ids is not None:
            if len(ids) != 1:
                raise ValueError("畫面有多個 AprilTag，請確認站點")
            if marker_large_enough(corners[0], image, min_fraction):
                return "apriltag:" + str(int(ids[0][0]))
    return None


def marker_large_enough(corners, image, min_fraction):
    if not min_fraction:
        return True
    if corners is None:
        return False
    import cv2
    _, _, width, height = cv2.boundingRect(corners.reshape(-1, 2))
    return min(width, height) >= min_fraction * min(image.shape[:2])


def identify(roads, image, photo_root):
    import cv2
    marker = marker_id(image)
    if marker:
        return roads.marker_station(marker)

    orb = cv2.ORB_create(nfeatures=1000)
    _, query = orb.detectAndCompute(image, None)
    if query is None:
        raise ValueError("照片缺少可辨識特徵")
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    results = []
    root = Path(photo_root).resolve()
    for id, node in roads.nodes.items():
        if not node["photo"]:
            continue
        path = (root / node["photo"]).resolve()
        if root not in path.parents or not path.is_file():
            continue
        reference = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if reference is None:
            continue
        _, features = orb.detectAndCompute(reference, None)
        if features is not None and len(features) >= 2:
            matches = matcher.knnMatch(query, features, k=2)
            results.append((sum(1 for pair in matches if len(pair) == 2 and
                                pair[0].distance < .72 * pair[1].distance), id))
    results.sort(reverse=True)
    if not results or results[0][0] < 18 or (len(results) > 1 and results[0][0] < 1.5 * results[1][0]):
        raise ValueError("圖片比對證據不足，請手動選站")
    return results[0][1]
