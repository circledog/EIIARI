"""Project 6 camera-only collection task."""

TASK = {
    "id": "p6_capture", "title": "Project 6 photo collection",
    "description": "Capture a photo and optionally mark a target point.",
    "status": "ready", "order": 15, "roles": ["car", "pc"], "devices": ["camera"],
    "params": [], "runtime": "studio.tasks.p6_capture.runtime:Runtime",
}
