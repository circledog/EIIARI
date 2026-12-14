import tempfile
import unittest
from pathlib import Path

from final.mission import Delivery, RoadMap, obstacle_action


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
