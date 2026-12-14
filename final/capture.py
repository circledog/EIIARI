"""Save Final photos, optional targets and scenario metadata as one dataset."""
import json
from pathlib import Path
import uuid
import zipfile

from project6 import photo_storage

LABELS = ("free", "physical", "unknown")
SIGN_AUTHENTICITY = ("unknown", "real", "fake")
CONE_PLACEMENT = ("unknown", "fixed", "dynamic")
SIGNS = ("none", "stop", "pedestrian", "rail", "blocked", "decoy")


def save(root, shape, jpeg, point, label, sign, session, station, authenticity="unknown", cone="unknown", zone=""):
    if label not in LABELS or sign not in SIGNS or not session.strip():
        raise ValueError("請選擇路況、路牌並填寫採集場次")
    if authenticity not in SIGN_AUTHENTICITY or cone not in CONE_PLACEMENT:
        raise ValueError("路牌真偽或角錐資料無效")
    if (sign == "none" and authenticity != "unknown") or (label != "physical" and cone != "unknown"):
        raise ValueError("真偽須搭配路牌，角錐位置須搭配實體路障")
    if sign == "decoy" and authenticity != "fake":
        raise ValueError("干擾圖卡請標為假路牌")
    token = uuid.uuid4().hex
    root = Path(root)
    relative = photo_storage.save(root / label, token, shape, jpeg, point)
    image = root / label / relative
    sidecar = image.with_suffix(".json")
    temporary = sidecar.with_suffix(".part")
    try:
        meta = {"image": image.relative_to(root).as_posix(), "label": label, "sign": sign,
                "sign_authenticity": authenticity, "cone_placement": cone, "zone": zone.strip() or None,
                "session": session.strip(), "station": station.strip() or None, "target": point}
        temporary.write_text(json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(sidecar)
    except BaseException:
        image.unlink()
        raise
    finally:
        if temporary.exists():
            temporary.unlink()
    return image.relative_to(root).as_posix()


def samples(root):
    root = Path(root)
    for label in LABELS + ("decoy",):
        for _, _, source in photo_storage.samples(root / label):
            image = Path(source)
            metadata = image.with_suffix(".json")
            if metadata.is_file() and not metadata.is_symlink():
                yield label, image, metadata


def pack(root, destination):
    root = Path(root)
    destination = Path(destination)
    rows = list(samples(root))
    if not rows:
        raise ValueError("請先採集照片")
    destination.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with zipfile.ZipFile(str(destination), "x", zipfile.ZIP_DEFLATED) as archive:
            created = True
            for _, image, meta in rows:
                for path in (image, meta):
                    archive.write(str(path), path.relative_to(root).as_posix())
    except BaseException:
        if created:
            destination.unlink()
        raise
    return destination
