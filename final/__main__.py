"""Run a delivery simulation from a directed map and a JSON order."""
import argparse
import json
from pathlib import Path

from .mission import Delivery, RoadMap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map")
    parser.add_argument("order", help="JSON containing start, pickup and dropoff station IDs")
    args = parser.parse_args()
    roads = RoadMap.load(args.map)
    order = json.loads(Path(args.order).read_text(encoding="utf-8"))
    mission = Delivery(roads, **order)
    while mission.phase != "complete":
        print(mission.phase, " → ".join(mission.route))
        action = input("輸入下一站 ID、角錐 cone、封路 closure、已取貨 pickup、已卸貨 dropoff 或離開 quit > ").strip()
        if action == "quit":
            return
        try:
            if action == "pickup":
                mission.confirm_pickup()
            elif action == "dropoff":
                mission.confirm_dropoff()
            elif action in ("cone", "closure"):
                print(mission.encounter(action))
            else:
                mission.arrive(action)
        except ValueError as error:
            print(error)
    print("交付完成")


if __name__ == "__main__":
    main()
