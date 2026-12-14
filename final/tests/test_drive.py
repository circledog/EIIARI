import unittest
from unittest.mock import patch

from final.classes import OBJECTS
from final.drive import DeliveryDrive
from final.mission import RoadMap


class DriveTest(unittest.TestCase):
    def setUp(self):
        roads = RoadMap()
        for i, station in enumerate("ABCD"):
            roads.add_node(station, i, i, marker=station)
        roads.add_edge("A", "B", zone="green")
        roads.add_edge("A", "C", turn="left", cost=2)
        roads.add_edge("C", "B")
        roads.add_edge("B", "D")
        with patch("final.drive.TrtYOLO11"):
            self.driver = DeliveryDrive("unused.engine", roads, "A", "B", "D")

    def tick(self, now, marker=None, name=None, lane=320):
        boxes = [[130, 70, 190, 170]] if name else []
        scores = [.95] if name else []
        ids = [OBJECTS.index(name)] if name else []
        return self.driver.command((now, (240, 320), marker, lane, boxes, scores, ids),
                                   now, .12, .5, .15)

    def test_decoy_ignored_real_closure_is_latched(self):
        self.tick(1., "A")
        self.assertGreater(self.tick(1.1, "A", "decoy_sign")[0][0], 0)
        self.assertEqual(self.tick(1.2, "A", "unknown_sign")[0], (0., 0.))
        self.assertTrue(self.tick(1.3, "A", "real_blocked")[2])
        self.assertTrue(self.tick(1.4)[2])

    def test_next_marker_cannot_skip_start_localization(self):
        self.tick(1., "B")
        self.assertEqual(self.tick(1.1, "B")[0], (0., 0.))
        self.assertEqual(self.driver.mission.position, "A")
        self.tick(1.2, "A")
        self.assertGreater(self.tick(1.3, "A")[0][0], 0)
        self.tick(1.4, "D")
        self.assertTrue(self.tick(1.5, "D")[2])
        self.assertEqual(self.driver.mission.position, "A")

    def test_cone_forces_left_and_manual_pickup(self):
        self.tick(1., "A")
        wheels, status, fault = self.tick(1.1, "A", "cone")
        self.assertEqual(status, "left")
        self.assertLess(wheels[0], 0)
        self.assertFalse(fault)
        self.assertEqual(self.driver.mission.route, ["A", "C", "B"])
        self.tick(2., "C")
        self.tick(2.1, "C")
        self.tick(3., "B")
        self.assertEqual(self.tick(3.1, "B")[0], (0., 0.))
        self.assertEqual(self.driver.mission.phase, "await_pickup")
        self.driver.confirm(True)
        self.assertGreater(self.tick(3.2, "B")[0][0], 0)
