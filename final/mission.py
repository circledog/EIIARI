"""Directed maps and operator-confirmed delivery missions."""
import heapq
import json
import math
from pathlib import Path


class RoadMap:
    def __init__(self, nodes=None, edges=None):
        self.nodes = {}
        self.edges = {}
        for node in nodes or ():
            self.add_node(**node)
        for edge in edges or ():
            self.add_edge(**edge)

    def add_node(self, id, x, y, marker=None, photo=None):
        if not isinstance(id, str) or not id.strip() or id in self.nodes:
            raise ValueError("站點 ID 空白或重複")
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("站點座標須為有限數值")
        if marker is not None and any(n["marker"] == marker for n in self.nodes.values()):
            raise ValueError("重複的站點標記")
        self.nodes[id] = dict(id=id, x=x, y=y, marker=marker, photo=photo)

    def add_edge(self, source, target, cost=1, turn="straight"):
        if source == target or source not in self.nodes or target not in self.nodes:
            raise ValueError("路段必須連接兩個已登錄的不同站點")
        if not math.isfinite(cost) or cost <= 0 or turn not in ("left", "right", "straight"):
            raise ValueError("路段成本或轉向無效")
        self.edges[source, target] = dict(source=source, target=target, cost=cost, turn=turn)

    def route(self, source, target, closed=()):
        if source not in self.nodes or target not in self.nodes:
            raise ValueError("未知站點")
        closed = set(closed)
        queue = [(0, source, [source])]
        visited = set()
        while queue:
            cost, node, path = heapq.heappop(queue)
            if node == target:
                return path
            if node in visited:
                continue
            visited.add(node)
            for (start, end), edge in self.edges.items():
                if start == node and end not in visited and (start, end) not in closed:
                    heapq.heappush(queue, (cost + edge["cost"], end, path + [end]))
        raise ValueError("沒有可通行路線")

    def to_dict(self):
        return {"nodes": list(self.nodes.values()), "edges": list(self.edges.values())}

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")

    def marker_station(self, marker):
        if not marker:
            raise ValueError("缺少站點標記")
        for id, node in self.nodes.items():
            if node["marker"] == marker:
                return id
        raise ValueError("標記尚未登錄")


def obstacle_action(kind, occupies_lane, confirmed=False):
    """Classification policy remains configurable until the competition spec arrives."""
    if kind == "road_closed":
        return "reroute" if confirmed else "hold"
    if occupies_lane is False:
        return "proceed"
    if kind == "physical":
        return "reroute" if confirmed else "hold"
    return "hold"


class Delivery:
    def __init__(self, roads, start, pickup, dropoff):
        self.roads = roads
        self.position, self.pickup, self.dropoff = start, pickup, dropoff
        roads.route(pickup, dropoff)
        self.closed = set()
        self.phase = "to_pickup"
        self.route = roads.route(start, pickup)
        self._check_arrival()

    def _check_arrival(self):
        if self.phase == "to_pickup" and self.position == self.pickup:
            self.phase = "await_pickup"
        elif self.phase == "to_dropoff" and self.position == self.dropoff:
            self.phase = "await_dropoff"

    def arrive(self, station):
        if self.phase not in ("to_pickup", "to_dropoff") or self.route[1:2] != [station]:
            raise ValueError("站點與目前路線不符，需停車確認")
        self.position, self.route = station, self.route[1:]
        self._check_arrival()

    def confirm_pickup(self):
        if self.phase != "await_pickup":
            raise ValueError("必須先到取貨點")
        self.route = self.roads.route(self.position, self.dropoff, self.closed)
        self.phase = "to_dropoff"
        self._check_arrival()

    def confirm_dropoff(self):
        if self.phase != "await_dropoff":
            raise ValueError("必須先到送貨點")
        self.phase = "complete"

    def block_next(self):
        if self.phase not in ("to_pickup", "to_dropoff") or len(self.route) < 2:
            raise ValueError("目前沒有可封閉的下一路段")
        self.closed.add(tuple(self.route[:2]))
        target = self.pickup if self.phase == "to_pickup" else self.dropoff
        self.route = [self.position]
        self.route = self.roads.route(self.position, target, self.closed)
