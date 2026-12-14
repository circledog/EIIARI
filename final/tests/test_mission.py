import tempfile
import unittest
from pathlib import Path

from final.mission import Delivery, RoadMap, obstacle_action, sign_action


class MissionTest(unittest.TestCase):
    def setUp(self):
        self.map = RoadMap()
        for index, name in enumerate("ABCD"):
            self.map.add_node(name, index, 0, marker="tag-" + name)
        for source, target in ("AB", "AC", "CB", "BD"):
            self.map.add_edge(source, target)

    def test_delivery_with_manual_confirmation_and_reroute(self):
        mission = Delivery(self.map, "A", "B", "D")
        with self.assertRaises(ValueError):
            mission.confirm_pickup()
        mission.block_next()
        self.assertEqual(mission.route, ["A", "C", "B"])
        for station in "CB":
            mission.arrive(station)
        self.assertEqual(mission.phase, "await_pickup")
        mission.confirm_pickup()
        mission.arrive("D")
        self.assertEqual(mission.phase, "await_dropoff")
        mission.confirm_dropoff()
        self.assertEqual(mission.phase, "complete")

    def test_map_roundtrip_and_no_reverse(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "map.json"
            self.map.save(path)
            loaded = RoadMap.load(path)
        self.assertEqual(loaded.marker_station("tag-A"), "A")
        with self.assertRaises(ValueError):
            loaded.route("D", "A")

    def test_unknown_and_unverified_decoy_hold(self):
        self.assertEqual(obstacle_action("decoy", None, True), "hold")
        self.assertEqual(obstacle_action("decoy", False, True), "proceed")
        self.assertEqual(obstacle_action("road_closed", False, True), "reroute")

    def test_green_zone_requires_left_before_cone(self):
        self.map.add_edge("A", "B", zone="green")
        self.map.add_edge("A", "C", turn="left")
        mission = Delivery(self.map, "A", "B", "D")
        self.assertIn("左轉", mission.encounter("cone"))
        self.assertEqual(mission.route, ["A", "C", "B"])
        self.map.add_edge("A", "C", turn="right")
        mission = Delivery(self.map, "A", "B", "D")
        mission.encounter("cone")
        self.assertTrue(mission.halted)

    def test_red_zone_closure_latches_stop_even_with_alternate_route(self):
        self.map.add_edge("A", "B", zone="red")
        mission = Delivery(self.map, "A", "B", "D")
        mission.encounter("closure")
        self.assertTrue(mission.halted)
        with self.assertRaises(ValueError):
            mission.arrive("B")

    def test_sign_actions_require_verified_authenticity(self):
        self.assertEqual(sign_action("rail", "fake"), "ignore")
        self.assertEqual(sign_action("stop", "unknown"), "review")
        self.assertEqual(sign_action("blocked", "real"), "road_closed")
