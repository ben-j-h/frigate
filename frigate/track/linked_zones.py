"""Linked zones: every angle of one spot, taken at the same moment.

A zone with `linked: true` is the same ground on every camera that has a linked
zone of that name. When a person enters it on one camera, the current frame of
all of those cameras is saved, and the events of the people standing in the zone
at that moment are linked to each other.

`LinkedZones` decides when to take a set of pictures. It runs on the tracked
object processor thread, the only thread that changes the camera states, so it
can read all of them without locks. `LinkedAngleWriter` encodes and writes the
pictures on its own thread, so the tracking loop never waits for either.
"""

import json
import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from frigate.camera.state import CameraState
from frigate.config import FrigateConfig
from frigate.const import BASE_DIR, REPLAY_CAMERA_PREFIX
from frigate.events.types import EventStateEnum, EventTypeEnum
from frigate.models import Event
from frigate.track.tracked_object import TrackedObject
from frigate.util.file import LINKED_ANGLES_DIR, delete_linked_angles

logger = logging.getLogger(__name__)

MQTT_TOPIC = "linked_angles"
LINKED_LABELS = {"person"}

# relative to the media dir, which is also the url below the Frigate address
IMAGE_PATH = os.path.relpath(LINKED_ANGLES_DIR, BASE_DIR)

# repeat while a person stays: every 2 s for the first 10 s, then every 10 s
FAST_INTERVAL = 2.0
FAST_PERIOD = 10.0
SLOW_INTERVAL = 10.0
MAX_SETS_PER_EVENT = 12

# someone who was not part of a zone's last set waits this long for their own,
# so cameras that trigger together share a set instead of each taking one
MIN_SET_GAP = 1.0

# frames further apart than this are not the same moment
MAX_FRAME_SKEW = 2.0

# a person missed by the detector for a few frames is still there, but the
# tracker keeps lost objects for much longer than that
MAX_BOX_AGE = 1.0

# frames arrive at detect fps, so allow for a little jitter in the schedule
DUE_TOLERANCE = 0.05

# keeps the data of an event that stays for hours in a busy zone bounded
MAX_LINKS_PER_EVENT = 50

MAX_QUEUED_SETS = 8
MAX_QUEUED_BYTES = 128 * 1024 * 1024

# by now the final event has been written if it is ever going to be
ORPHAN_CHECK_DELAY = 300.0
STOP_TIMEOUT = 5.0


@dataclass
class AngleImage:
    """One picture waiting to be written."""

    angle: dict[str, Any]
    frame: np.ndarray
    quality: int


@dataclass
class ZoneVisit:
    """One person's stay in one linked zone."""

    first: float
    last: float
    next_due: float


@dataclass
class EventAngles:
    """Everything known about one running event that was in a linked zone."""

    camera: str
    visits: dict[str, ZoneVisit] = field(default_factory=dict)
    sets: list[dict[str, Any]] = field(default_factory=list)
    links: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    has_files: bool = False

    def visit(self, zone: str, now: float) -> ZoneVisit:
        """Return the stay in a zone, starting a new one after an absence."""
        visit = self.visits.get(zone)

        if visit is None:
            visit = self.visits[zone] = ZoneVisit(now, now, now)
        elif now - visit.last > SLOW_INTERVAL:
            visit.first = now

        visit.last = max(visit.last, now)
        return visit


class LinkedAngleWriter(threading.Thread):
    """Encodes, writes and publishes the sets, dropping them when it is behind."""

    def __init__(self, publish: Callable[[str, str], None]) -> None:
        super().__init__(name="linked_angle_writer", daemon=True)
        self.publish = publish
        self.dropped = 0
        self._cond = threading.Condition()
        self._jobs: deque[tuple[dict[str, Any], list[AngleImage], int]] = deque()
        self._queued_bytes = 0
        self._orphan_checks: deque[tuple[float, str, str]] = deque()
        self._stopping = False

    def submit(self, angle_set: dict[str, Any], images: list[AngleImage]) -> bool:
        """Queue a set without blocking. Returns False if it was dropped."""
        size = sum(image.frame.nbytes for image in images)

        with self._cond:
            # a set larger than the byte limit is still accepted when idle
            if (
                self._stopping
                or len(self._jobs) >= MAX_QUEUED_SETS
                or (self._queued_bytes and self._queued_bytes + size > MAX_QUEUED_BYTES)
            ):
                self.dropped += 1
                dropped = self.dropped
            else:
                self._jobs.append((angle_set, images, size))
                self._queued_bytes += size
                self._cond.notify()
                return True

        if dropped == 1 or dropped % 50 == 0:
            logger.warning("Linked angle queue is full, %s sets dropped", dropped)

        return False

    def check_orphan(self, camera: str, event_id: str) -> None:
        """Remove the pictures of an ended event later on if it was never saved."""
        with self._cond:
            self._orphan_checks.append(
                (time.monotonic() + ORPHAN_CHECK_DELAY, camera, event_id)
            )
            self._cond.notify()

    def stop(self, timeout: float = STOP_TIMEOUT) -> None:
        """Write what is queued, for at most `timeout` seconds."""
        with self._cond:
            self._stopping = True
            self._cond.notify()

        if not self.is_alive():
            return

        self.join(timeout)

        if self.is_alive():
            with self._cond:
                discarded = len(self._jobs)
                self._jobs.clear()

            logger.warning("Discarded %s linked angle sets on shutdown", discarded)

    def run(self) -> None:
        # sets are only written by this thread, so everything found here is from
        # an earlier run
        self._remove_leftovers()

        while True:
            with self._cond:
                while not self._jobs and not self._stopping:
                    if not self._orphan_checks:
                        self._cond.wait()
                        continue

                    remaining = self._orphan_checks[0][0] - time.monotonic()

                    if remaining <= 0:
                        break

                    self._cond.wait(remaining)

                job = self._jobs.popleft() if self._jobs else None

                if job is None and self._stopping:
                    return

                orphan = (
                    self._orphan_checks.popleft()
                    if job is None and self._orphan_checks
                    else None
                )

            if job is not None:
                self._write(job[0], job[1])

                with self._cond:
                    self._queued_bytes -= job[2]

                # don't hold on to the frames while waiting for the next set
                job = None
            elif orphan is not None:
                self._remove_if_orphan(orphan[1], orphan[2])

    def _write(self, angle_set: dict[str, Any], images: list[AngleImage]) -> None:
        for image in images:
            try:
                self._write_image(image)
            except Exception:
                logger.exception("Unable to save %s", image.angle["image"])
                image.angle["image"] = None

        try:
            self.publish(MQTT_TOPIC, json.dumps(angle_set))
        except Exception:
            logger.exception("Unable to publish linked angles")

    def _write_image(self, image: AngleImage) -> None:
        path = os.path.join(BASE_DIR, image.angle["image"])
        bgr = cv2.cvtColor(image.frame, cv2.COLOR_YUV2BGR_I420)
        ret, webp = cv2.imencode(
            ".webp", bgr, [int(cv2.IMWRITE_WEBP_QUALITY), image.quality]
        )

        if not ret:
            raise ValueError("Unable to encode image")

        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = f"{path}.tmp"

        with open(tmp_path, "wb") as f:
            f.write(webp.tobytes())

        os.replace(tmp_path, path)

    def _remove_if_orphan(self, camera: str, event_id: str) -> None:
        try:
            if not Event.select(Event.id).where(Event.id == event_id).exists():
                delete_linked_angles(camera, event_id)
        except Exception:
            logger.exception("Unable to check linked angles of %s", event_id)

    def _remove_leftovers(self) -> None:
        """Remove pictures of events that were never saved due to a restart."""
        try:
            if not os.path.isdir(LINKED_ANGLES_DIR):
                return

            for camera in os.listdir(LINKED_ANGLES_DIR):
                camera_dir = os.path.join(LINKED_ANGLES_DIR, camera)

                if not os.path.isdir(camera_dir):
                    continue

                event_ids = os.listdir(camera_dir)

                for i in range(0, len(event_ids), 500):
                    chunk = event_ids[i : i + 500]
                    saved = {
                        event.id
                        for event in Event.select(Event.id).where(Event.id << chunk)
                    }

                    for event_id in chunk:
                        if event_id not in saved:
                            delete_linked_angles(camera, event_id)
        except Exception:
            logger.exception("Unable to clean up linked angles")


class LinkedZones:
    """Takes and links the angles of people in linked zones."""

    def __init__(
        self,
        config: FrigateConfig,
        camera_states: dict[str, CameraState],
        publish: Callable[[str, str], None],
        send_event: Callable[..., None],
    ) -> None:
        self.config = config
        self.camera_states = camera_states
        self.publish = publish
        self.send_event = send_event
        self.writer: LinkedAngleWriter | None = None
        self.events: dict[str, EventAngles] = {}
        self.last_sets: dict[str, float] = {}
        # linked zones that at least two cameras have
        self.zone_cameras: dict[str, list[str]] = {}
        # the only thing checked per frame when no zone is linked
        self.active = False
        self.refresh()

    def refresh(self) -> None:
        """Rebuild the linked zones after a config change. Never raises."""
        try:
            self._refresh()
        except Exception:
            logger.exception("Unable to update linked zones")

    def _refresh(self) -> None:
        zone_cameras: dict[str, list[str]] = {}

        for name, camera_config in list(self.config.cameras.items()):
            # a debug replay copies the zones of its source camera
            if name.startswith(REPLAY_CAMERA_PREFIX):
                continue

            for zone_name, zone in camera_config.zones.items():
                if zone.linked and zone.enabled:
                    zone_cameras.setdefault(zone_name, []).append(name)

        self.zone_cameras = {
            zone: cameras for zone, cameras in zone_cameras.items() if len(cameras) > 1
        }
        self.active = bool(self.zone_cameras or self.events)

        if self.zone_cameras and self.writer is None:
            self.writer = LinkedAngleWriter(self.publish)
            self.writer.start()

    def update(self, camera: str, frame_time: float) -> None:
        """Handle a processed frame. Never raises, tracking must go on."""
        try:
            self._forget_ended()
            self._process(camera, frame_time)
        except Exception:
            logger.exception("Unable to process linked zones for %s", camera)

    def stop(self) -> None:
        if self.writer is not None:
            self.writer.stop()

    def _forget_ended(self) -> None:
        for event_id, event in list(self.events.items()):
            state = self.camera_states.get(event.camera)
            obj = state.tracked_objects.get(event_id) if state else None

            if obj is None or obj.obj_data.get("end_time") is not None:
                del self.events[event_id]

                if event.has_files and self.writer is not None:
                    self.writer.check_orphan(event.camera, event_id)

        if not self.zone_cameras and not self.events:
            self.active = False

    def _process(self, camera: str, frame_time: float) -> None:
        state = self.camera_states[camera]

        # the frame was skipped or its buffer was gone
        if state.current_frame_time != frame_time:
            return

        for obj in state.tracked_objects.values():
            # only act on a person seen in this very frame
            if (
                not obj.current_zones
                or not self._is_person(obj)
                or obj.obj_data["frame_time"] != frame_time
            ):
                continue

            for zone in obj.current_zones:
                if camera not in self.zone_cameras.get(zone, ()):
                    continue

                event = self._event(obj, camera)
                visit = event.visit(zone, frame_time)

                if (
                    len(event.sets) < MAX_SETS_PER_EVENT
                    and frame_time >= visit.next_due - DUE_TOLERANCE
                    and abs(frame_time - self.last_sets.get(zone, 0)) >= MIN_SET_GAP
                ):
                    self._capture(zone, camera, obj, frame_time)

    @staticmethod
    def _is_person(obj: TrackedObject) -> bool:
        return (
            obj.obj_data["label"] in LINKED_LABELS
            and not obj.false_positive
            and obj.obj_data.get("end_time") is None
        )

    def _event(self, obj: TrackedObject, camera: str) -> EventAngles:
        return self.events.setdefault(obj.obj_data["id"], EventAngles(camera))

    def _capture(
        self, zone: str, camera: str, trigger: TrackedObject, now: float
    ) -> None:
        """Take the current frame of every camera that sees the zone."""
        trigger_id = trigger.obj_data["id"]
        trigger_event = self._event(trigger, camera)
        number = len(trigger_event.sets) + 1
        angles: list[dict[str, Any]] = []
        images: list[AngleImage] = []
        missing: list[str] = []
        people: dict[str, TrackedObject] = {}

        # the angle that triggered comes first
        for name in sorted(self.zone_cameras[zone], key=lambda name: name != camera):
            state = self.camera_states.get(name)
            camera_config = self.config.cameras.get(name)

            if (
                state is None
                or camera_config is None
                or not camera_config.enabled
                or abs(state.current_frame_time - now) > MAX_FRAME_SKEW
            ):
                missing.append(name)
                continue

            present = [
                obj
                for obj in state.tracked_objects.values()
                if self._is_person(obj)
                and state.current_frame_time - obj.obj_data["frame_time"] <= MAX_BOX_AGE
            ]
            in_zone = [obj for obj in present if zone in obj.current_zones]
            people.update({obj.obj_data["id"]: obj for obj in in_zone})
            angle = {
                "camera": name,
                "frame_time": state.current_frame_time,
                "image": f"{IMAGE_PATH}/{camera}/{trigger_id}/{number:02d}-{name}.webp",
                "event_ids": [obj.obj_data["id"] for obj in in_zone],
                "boxes": [
                    {
                        "event_id": obj.obj_data["id"],
                        "box": [int(v) for v in obj.obj_data["box"]],
                        "score": float(obj.obj_data["score"]),
                        "frame_time": obj.obj_data["frame_time"],
                        "in_zone": zone in obj.current_zones,
                    }
                    for obj in present
                ],
                # nobody seen means nothing when the camera is not looking
                "detect": camera_config.detect.enabled,
            }
            angles.append(angle)
            # The camera state copies every frame out of shared memory into a new
            # array and never writes to it again, so a reference is a safe copy
            images.append(
                AngleImage(angle, state._current_frame, camera_config.snapshots.quality)
            )

        if len(angles) < 2:
            # a single angle is just another snapshot, so try again later
            trigger_event.visit(zone, now).next_due = now + FAST_INTERVAL
            return

        links = self._find_links(angles)
        angle_set = {
            "zone": zone,
            "trigger_event": trigger_id,
            "camera": camera,
            "time": now,
            "set": number,
            "ambiguous": any(ambiguous for *_, ambiguous in links),
            "angles": angles,
            "missing": missing,
        }

        saved = self.writer is not None and self.writer.submit(angle_set, images)

        if saved:
            trigger_event.has_files = True

        self.last_sets[zone] = now

        # the links hold even if the pictures were dropped
        for camera_a, event_a, camera_b, event_b, ambiguous in links:
            self._add_link(people, zone, now, event_a, camera_b, event_b, ambiguous)
            self._add_link(people, zone, now, event_b, camera_a, event_a, ambiguous)

        # one set serves everybody who is in the zone, on every camera
        for event_id, obj in people.items():
            event = self._event(obj, str(obj.camera_config.name))
            visit = event.visit(zone, now)
            visit.next_due = now + (
                FAST_INTERVAL
                if now - visit.first < FAST_PERIOD - DUE_TOLERANCE
                else SLOW_INTERVAL
            )

            if saved and len(event.sets) < MAX_SETS_PER_EVENT:
                event.sets.append(angle_set)

            if saved or event.links:
                self._send(event_id, event)

    @staticmethod
    def _find_links(
        angles: list[dict[str, Any]],
    ) -> list[tuple[str, str, str, str, bool]]:
        """Pair everybody in the zone on one camera with those on the others."""
        links = []

        for i, angle_a in enumerate(angles):
            for angle_b in angles[i + 1 :]:
                ambiguous = (
                    len(angle_a["event_ids"]) > 1 or len(angle_b["event_ids"]) > 1
                )

                for event_a in angle_a["event_ids"]:
                    for event_b in angle_b["event_ids"]:
                        links.append(
                            (
                                angle_a["camera"],
                                event_a,
                                angle_b["camera"],
                                event_b,
                                ambiguous,
                            )
                        )

        return links

    def _add_link(
        self,
        people: dict[str, TrackedObject],
        zone: str,
        now: float,
        event_id: str,
        other_camera: str,
        other_id: str,
        ambiguous: bool,
    ) -> None:
        obj = people[event_id]
        links = self._event(obj, str(obj.camera_config.name)).links
        link = links.get((zone, other_id))

        if link is not None:
            link["last_time"] = now
            # never upgrade a doubtful link, a wrong one hides somebody
            link["ambiguous"] = link["ambiguous"] or ambiguous
        elif len(links) < MAX_LINKS_PER_EVENT:
            links[(zone, other_id)] = {
                "zone": zone,
                "camera": other_camera,
                "event_id": other_id,
                "first_time": now,
                "last_time": now,
                "ambiguous": ambiguous,
            }

    def _send(self, event_id: str, event: EventAngles) -> None:
        """Hand the linked angles to the event processor, which stores them."""
        self.send_event(
            (
                EventTypeEnum.linked_angles,
                EventStateEnum.update,
                event.camera,
                "",
                {
                    "id": event_id,
                    "linked_angles": {
                        "sets": event.sets,
                        "links": list(event.links.values()),
                    },
                },
            )
        )
