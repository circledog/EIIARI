"""Resolve station photos or camera frames without operating the vehicle."""
from pathlib import Path


def identify(roads, image, photo_root):
    import cv2

    if image is None:
        raise ValueError("無法讀取站點圖")
    qr, _, _ = cv2.QRCodeDetector().detectAndDecode(image)
    if qr:
        return roads.marker_station(qr)
    if hasattr(cv2, "aruco") and hasattr(cv2.aruco, "DICT_APRILTAG_36h11"):
        api = cv2.aruco
        dictionary = api.getPredefinedDictionary(api.DICT_APRILTAG_36h11)
        detect = api.ArucoDetector(dictionary).detectMarkers if hasattr(api, "ArucoDetector") else (
            lambda frame: api.detectMarkers(frame, dictionary))
        _, ids, _ = detect(image)
        if ids is not None:
            if len(ids) != 1:
                raise ValueError("畫面有多個 AprilTag，請確認站點")
            return roads.marker_station("apriltag:" + str(int(ids[0][0])))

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
