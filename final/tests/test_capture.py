import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from final import capture


class CaptureTest(unittest.TestCase):
    def test_pack_includes_metadata_and_optional_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marked = capture.save(root, (100, 100, 3), b"jpeg", (.5, .25),
                                  "physical", "rail", "run-1", "A", "fake", "dynamic", "green")
            plain = capture.save(root, (100, 100, 3), b"jpeg", None,
                                 "unknown", "none", "run-1", "")
            with zipfile.ZipFile(str(capture.pack(root, root / "dataset.zip"))) as archive:
                self.assertIn(marked, archive.namelist())
                self.assertIn(plain, archive.namelist())
                data = json.loads(archive.read(str(Path(marked).with_suffix(".json"))))
                self.assertEqual((data["target"], data["station"], data["sign"]), ([.5, .25], "A", "rail"))
                self.assertEqual((data["sign_authenticity"], data["cone_placement"], data["zone"]),
                                 ("fake", "dynamic", "green"))
