import unittest
from unittest.mock import patch

from project7.team_drive import TeamDrive


class TeamDriveTest(unittest.TestCase):
    def test_cone_steers_and_turn_timeout_latches(self):
        cone = {"class_id": 4, "confidence": .95, "box": [.35, .3, .55, .7]}
        with patch("project7.team_drive.Detector"):
            drive = TeamDrive(".", "objects")
        wheels, status, failed = drive.command(([cone], None, 1.), 1., .15, .5, .12)
        self.assertIn(status, ("avoid_left", "avoid_right"))
        self.assertEqual(sorted(wheels), [0., .12])
        self.assertFalse(failed)
        self.assertEqual(drive.turn_deadline, 3.)
        self.assertEqual(drive.command(([cone], None, 3.), 3., .15, .5, .12),
                         ((0., 0.), "turn_timeout", True))

    def test_rail_mapping_and_road_closure_override(self):
        rail = {"class_id": 2, "confidence": .95, "box": [.1, .3, .2, .75]}
        closed = {"class_id": 3, "confidence": .95, "box": [.2, .4, .35, .7]}
        with patch("project7.team_drive.Detector"):
            drive = TeamDrive(".", "objects")
        self.assertEqual(drive.command(([rail], None, 1.), 1., .15, .5, .12),
                         ((0., 0.), "rail", False))
        self.assertEqual(drive.command(([rail, closed], None, 2.), 2., .15, .5, .12),
                         ((0., 0.), "道路封閉", True))
