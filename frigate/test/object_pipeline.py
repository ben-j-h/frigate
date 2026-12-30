"""Runs detections through the real tracked object and event processors.

Only the ZMQ sockets, the MQTT dispatcher and shared memory are replaced, so
tests can look at everything that would be published, stored or written.
"""

import json
import logging
import os
import queue
import shutil
import tempfile
import threading
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
from peewee_migrate import Router
from playhouse.shortcuts import model_to_dict
from playhouse.sqlite_ext import SqliteExtDatabase
from playhouse.sqliteq import SqliteQueueDatabase

from frigate.config import FrigateConfig
from frigate.events.maintainer import EventProcessor
from frigate.models import Event, Timeline
from frigate.track.object_processing import TrackedObjectProcessor

WIDTH = 320
HEIGHT = 240
START = 1700000000.0

LEFT_HALF = "0,0,0.5,0,0.5,1,0,1"
IN_ZONE = (20, 60, 60, 200)
IN_ZONE_2 = (90, 60, 130, 200)
OUTSIDE = (240, 60, 280, 200)


def make_config(cameras: dict[str, dict[str, Any]], **extra: Any) -> FrigateConfig:
    """Build a config from {camera: {zone: zone options}}."""
    return FrigateConfig(
        **{
            "mqtt": {"host": "mqtt"},
            "snapshots": {"enabled": True},
            "cameras": {
                name: {
                    "ffmpeg": {
                        "inputs": [
                            {"path": "rtsp://10.0.0.1:554/video", "roles": ["detect"]}
                        ]
                    },
                    "detect": {
                        "enabled": True,
                        "height": HEIGHT,
                        "width": WIDTH,
                        "fps": 5,
                    },
                    "zones": {
                        zone: {"coordinates": LEFT_HALF, "inertia": 1, **options}
                        for zone, options in zones.items()
                    },
                }
                for name, zones in cameras.items()
            },
            **extra,
        }
    )


def person(
    event_id: str,
    box: tuple[int, int, int, int],
    frame_time: float,
    start_time: float = START,
    label: str = "person",
    score: float = 0.9,
) -> dict[str, Any]:
    """A tracker result as the detection process sends it."""
    width, height = box[2] - box[0], box[3] - box[1]
    return {
        "id": event_id,
        "label": label,
        "score": score,
        "score_history": [score],
        "box": box,
        "area": width * height,
        "ratio": round(width / height, 2),
        "region": (0, 0, HEIGHT, HEIGHT),
        "centroid": (box[0] + width // 2, box[1] + height // 2),
        "frame_time": frame_time,
        "start_time": start_time,
        "motionless_count": 0,
        "position_changes": 1,
        "attributes": [],
        "estimate": box,
        "estimate_velocity": [[0, 0], [0, 0]],
    }


class SharedFrame:
    """One buffer reused for every frame of every camera, like shared memory."""

    def __init__(self) -> None:
        self.buffer = np.zeros((HEIGHT * 3 // 2, WIDTH), np.uint8)
        self.levels: dict[str, int] = {}

    def get(self, name: str, _: Any) -> np.ndarray | None:
        level = self.levels.get(name)

        if level is None:
            return None

        self.buffer[:] = 128
        self.buffer[:HEIGHT] = level
        return self.buffer

    def close(self, _: str) -> None:
        self.buffer[:] = 0


class PipelineTestCase(unittest.TestCase):
    """Gives each test its own database and media folder."""

    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.clips = os.path.join(self.root, "clips")
        os.makedirs(self.clips)

        db_path = os.path.join(self.root, "test.db")
        migrate_db = SqliteExtDatabase(db_path)
        del logging.getLogger("peewee_migrate").handlers[:]
        Router(migrate_db).run()
        migrate_db.close()
        self.db = SqliteQueueDatabase(db_path)
        self.db.bind([Event, Timeline])
        self.addCleanup(self.db.stop)

        for target, value in {
            "frigate.camera.state.CLIPS_DIR": self.clips,
            "frigate.camera.state.THUMB_DIR": os.path.join(self.clips, "thumbs"),
            "frigate.track.tracked_object.CLIPS_DIR": self.clips,
            "frigate.track.tracked_object.THUMB_DIR": os.path.join(
                self.clips, "thumbs"
            ),
            "frigate.util.file.CLIPS_DIR": self.clips,
            "frigate.util.file.THUMB_DIR": os.path.join(self.clips, "thumbs"),
        }.items():
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def files(self) -> list[str]:
        return sorted(
            os.path.relpath(os.path.join(folder, name), self.root)
            for folder, _, names in os.walk(self.clips)
            for name in names
        )

    def run_pipeline(
        self,
        config: FrigateConfig,
        frames: list[tuple[str, float, list[dict[str, Any]]]],
    ) -> dict[str, Any]:
        """Process (camera, frame time, objects) and return all that came out."""
        published: list[Any] = []
        events: list[Any] = []
        detections: list[Any] = []
        shared = SharedFrame()
        frame_queue: queue.Queue = queue.Queue()

        for i, (camera, frame_time, objects) in enumerate(frames):
            shared.levels[f"{camera}{i}"] = 40 + i
            frame_queue.put(
                (
                    camera,
                    f"{camera}{i}",
                    frame_time,
                    {obj["id"]: obj for obj in objects},
                    [],
                    [],
                )
            )

        stop_event = threading.Event()

        def next_frame(*_: Any) -> Any:
            if frame_queue.empty():
                stop_event.set()
                raise queue.Empty

            return frame_queue.get()

        dispatcher = MagicMock()
        dispatcher.publish.side_effect = lambda topic, payload, retain=False: (
            published.append((topic, payload, retain))
        )
        module = "frigate.track.object_processing"

        with (
            patch(f"{module}.CameraConfigUpdateSubscriber") as config_updates,
            patch(f"{module}.InterProcessRequestor"),
            patch(f"{module}.DetectionPublisher") as detection_publisher,
            patch(f"{module}.EventUpdatePublisher") as event_publisher,
            patch(f"{module}.EventEndSubscriber") as event_ends,
            patch(f"{module}.EventMetadataSubscriber") as metadata,
            patch(f"{module}.SharedMemoryFrameManager", return_value=shared),
        ):
            config_updates.return_value.check_for_updates.return_value = {}
            event_ends.return_value.check_for_update.return_value = None
            metadata.return_value.check_for_update.return_value = None
            # through json, as the sockets do
            detection_publisher.return_value.publish.side_effect = lambda data, _: (
                detections.append(json.loads(json.dumps(data)))
            )
            event_publisher.return_value.publish.side_effect = lambda data: (
                events.append(json.loads(json.dumps(data)))
            )
            processor = TrackedObjectProcessor(
                config, dispatcher, MagicMock(get=next_frame), MagicMock(), stop_event
            )
            self.processor = processor
            processor.run()

        self.store_events(config, events)
        return {
            "published": published,
            "events": events,
            "detections": detections,
            "rows": {
                row["id"]: row for row in (model_to_dict(e) for e in Event.select())
            },
            "files": self.files(),
        }

    def store_events(self, config: FrigateConfig, events: list[Any]) -> None:
        """Run the event processor on the messages of the object processor."""
        pending = list(events)
        stop_event = threading.Event()

        def next_event(timeout: float = 0) -> Any:
            if not pending:
                stop_event.set()
                return None

            return pending.pop(0)

        with (
            patch("frigate.events.maintainer.EventUpdateSubscriber") as subscriber,
            patch("frigate.events.maintainer.EventEndPublisher"),
        ):
            subscriber.return_value.check_for_update.side_effect = next_event
            self.event_processor = EventProcessor(config, MagicMock(), stop_event)
            self.event_processor.run()
