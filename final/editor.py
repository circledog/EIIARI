"""Desktop map editor and delivery simulator. Run with python -m final.editor."""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog

from .mission import Delivery, RoadMap
from .station import identify


class Editor:
    def __init__(self, window):
        self.window = window
        self.roads = RoadMap()
        self.mission = None
        self.root = Path.cwd()
        self.selected = None
        self.order = []
        self.status = tk.StringVar(value="點空白處建立站點，點兩個站點可新增單向路段。")
        toolbar = tk.Frame(window)
        toolbar.pack(fill="x")
        for label, action in (
            ("開啟地圖", self.load), ("儲存地圖", self.save),
            ("辨識站點照片", self.photo), ("設定取送貨", self.plan),
            ("已取貨", lambda: self.update_mission("confirm_pickup")),
            ("已卸貨", lambda: self.update_mission("confirm_dropoff")),
            ("發現角錐", lambda: self.update_mission("encounter", "cone")),
            ("道路封閉", lambda: self.update_mission("encounter", "closure")),
        ):
            tk.Button(toolbar, text=label, command=action).pack(side="left")
        self.canvas = tk.Canvas(window, width=840, height=500, bg="#f8fafc")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self.click)
        tk.Label(window, textvariable=self.status, anchor="w").pack(fill="x")

    def draw(self):
        self.canvas.delete("all")
        route = list(zip(self.mission.route, self.mission.route[1:])) if self.mission else []
        for a, b in self.roads.edges:
            first, second = self.roads.nodes[a], self.roads.nodes[b]
            self.canvas.create_line(first["x"], first["y"], second["x"], second["y"],
                                    arrow="last", width=3 if (a, b) in route else 1,
                                    fill="#167552" if (a, b) in route else "#6b7280")
        for name, node in self.roads.nodes.items():
            x, y = node["x"], node["y"]
            current = self.mission and self.mission.position == name
            color = "#167552" if current else "#934520" if name == self.selected else "#195888"
            self.canvas.create_oval(x-6, y-6, x+6, y+6, fill=color, outline="white")
            self.canvas.create_text(x, y-16, text=name)

    def click(self, event):
        station = next((name for name, node in self.roads.nodes.items()
                        if (event.x-node["x"])**2 + (event.y-node["y"])**2 <= 144), None)
        if self.mission:
            if station:
                self.update_mission("arrive", station)
            return
        if self.order:
            if station:
                self.choose_order(station)
            return
        if station:
            self.select_edge(station)
        else:
            name = simpledialog.askstring("新增站點", "站點 ID")
            if not name:
                return
            marker = simpledialog.askstring("站點標記", "QR 文字或 apriltag:ID（可留空）")
            photo = simpledialog.askstring("參考照片", "相對於地圖資料夾的照片路徑（可留空）")
            try:
                self.roads.add_node(name, event.x, event.y, marker or None, photo or None)
            except ValueError as error:
                messagebox.showerror("站點", str(error))
        self.draw()

    def select_edge(self, station):
        if self.selected is None or self.selected == station:
            self.selected = station
            return
        turn = simpledialog.askstring("單向路段", "轉向（straight / left / right）", initialvalue="straight")
        if turn is not None:
            try:
                zone = simpledialog.askstring("賽道區", "blue / green / red（可留空）")
                self.roads.add_edge(self.selected, station, turn=turn, zone=zone or None)
            except ValueError as error:
                messagebox.showerror("路段", str(error))
        self.selected = None

    def choose_order(self, station):
        self.order.append(station)
        if len(self.order) == 2:
            self.status.set("請點取貨點")
        elif len(self.order) == 3:
            self.status.set("請點送貨點")
        else:
            try:
                self.mission = Delivery(self.roads, *self.order[1:])
                self.show_mission()
            except ValueError as error:
                self.status.set(str(error))
            self.order = []

    def plan(self):
        self.mission = self.selected = None
        self.order = [None]
        self.status.set("請點起點")
        self.draw()

    def update_mission(self, action, *args):
        if not self.mission:
            self.status.set("請先設定取送貨")
            return
        try:
            message = getattr(self.mission, action)(*args)
            self.show_mission()
            if message:
                self.status.set(message + "　" + self.status.get())
        except ValueError as error:
            self.status.set(str(error))
            self.draw()

    def show_mission(self):
        labels = {"to_pickup": "前往取貨", "await_pickup": "請按已取貨", "to_dropoff": "前往送貨",
                  "await_dropoff": "請按已卸貨", "complete": "交付完成"}
        self.status.set(labels[self.mission.phase] + "　" + " → ".join(self.mission.route))
        self.draw()

    def photo(self):
        path = filedialog.askopenfilename()
        if not path:
            return
        try:
            import cv2
            station = identify(self.roads, cv2.imread(path), self.root)
            if self.mission:
                self.update_mission("arrive", station)
            elif self.order:
                self.choose_order(station)
            else:
                self.selected = station
                self.status.set("已辨識站點 " + station)
                self.draw()
        except (ValueError, ImportError) as error:
            self.status.set(str(error))

    def load(self):
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            self.roads = RoadMap.load(path)
        except (ValueError, TypeError, OSError) as error:
            self.status.set(str(error))
            return
        self.root = Path(path).resolve().parent
        self.selected = self.mission = None
        self.order = []
        self.status.set("地圖已載入")
        self.draw()

    def save(self):
        path = filedialog.asksaveasfilename(defaultextension=".json")
        if path:
            try:
                self.roads.save(path)
                self.root = Path(path).resolve().parent
                self.status.set("地圖已儲存")
            except OSError as error:
                self.status.set(str(error))


if __name__ == "__main__":
    window = tk.Tk()
    window.title("Final 智慧貨車")
    Editor(window)
    window.mainloop()
