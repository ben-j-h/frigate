"""Tests for linked zones: capture schedule, links, storage and clean up."""

import json
import os
import tempfile
import threading
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

import cv2

from frigate.camera.state import CameraState
from frigate.config import FrigateConfig
from frigate.events.cleanup import EventCleanup
from frigate.models import Event, Timeline
from frigate.test.http_api.base_http_test import AuthTestClient, BaseTestHttp
from frigate.test.object_pipeline import (
    HEIGHT,
    IN_ZONE,
    IN_ZONE_2,
    OUTSIDE,
    START,
    WIDTH,
    PipelineTestCase,
    SharedFrame,
    make_config,
    person,
)
from frigate.track import linked_zones
from frigate.track.linked_zones import LinkedAngleWriter, LinkedZones
from frigate.util.camera_cleanup import cleanup_camera_files
from frigate.util.file import delete_event_snapshot, delete_linked_angles

LINKED = {"shared": {"linked": True}}


class LinkedZonesTestCase(PipelineTestCase):
    """Feeds camera states and collects what the linked zones make of them."""

    def setUp(self) -> None:
        super().setUp()
        angles_dir = os.path.join(self.clips, "linked_angles")

        for target, value in {
            "frigate.track.linked_zones.BASE_DIR": self.root,
            "frigate.track.linked_zones.LINKED_ANGLES_DIR": angles_dir,
            "frigate.util.file.LINKED_ANGLES_DIR": angles_dir,
            "frigate.util.camera_cleanup.LINKED_ANGLES_DIR": angles_dir,
        }.items():
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        self.published: list[dict[str, Any]] = []
        self.sent: list[Any] = []

    def start(self, config: FrigateConfig) -> LinkedZones:
        self.config = config
        self.shared = SharedFrame()
        self.states = {
            name: CameraState(name, config, self.shared, MagicMock())
            for name in config.cameras
        }
        self.linked = LinkedZones(
            config,
            self.states,
            lambda topic, payload: self.published.append((topic, json.loads(payload))),
            lambda data: self.sent.append(json.loads(json.dumps(data))),
        )
        self.addCleanup(self.linked.stop)
        return self.linked

    def frame(
        self, camera: str, frame_time: float, *people: dict[str, Any], level: int = 100
    ) -> None:
        """Process one frame, the way the processor loop does."""
        name = f"{camera}-{frame_time}"
        self.shared.levels[name] = level
        self.states[camera].update(
            name, frame_time, {p["id"]: p for p in people}, [], []
        )

        if self.linked.active:
            self.linked.update(camera, frame_time)

    def sets(self) -> list[dict[str, Any]]:
        """All sets, after they have been written and published."""
        self.linked.stop()
        self.assertTrue(all(topic == "linked_angles" for topic, _ in self.published))
        return [data for _, data in self.published]

    def last_sent(self, event_id: str) -> dict[str, Any]:
        return [e[4] for e in self.sent if e[4]["id"] == event_id][-1]["linked_angles"]


class TestLinkedZoneCapture(LinkedZonesTestCase):
    def test_two_cameras_link_the_same_person(self):
        self.start(make_config({"cam_a": LINKED, "cam_b": LINKED}))
        now = START + 0.4

        for i in range(2):
            t = START + i * 0.2
            self.frame("cam_a", t, person("a1", OUTSIDE, t))
            self.frame("cam_b", t + 0.15, person("b1", OUTSIDE, t + 0.15))

        self.assertEqual(self.linked.events, {})
        # b1 was already in the zone, but only just, so that no set was taken yet
        self.states["cam_b"].tracked_objects["b1"].current_zones = ["shared"]
        self.frame("cam_a", now, person("a1", IN_ZONE, now), level=30)
        (angle_set,) = self.sets()

        self.assertEqual(angle_set["zone"], "shared")
        self.assertEqual(angle_set["trigger_event"], "a1")
        self.assertEqual(angle_set["camera"], "cam_a")
        self.assertEqual(angle_set["time"], now)
        self.assertFalse(angle_set["ambiguous"])
        self.assertEqual(angle_set["missing"], [])
        angle_a, angle_b = angle_set["angles"]
        self.assertEqual(angle_a["frame_time"], now)
        self.assertEqual(angle_a["event_ids"], ["a1"])
        self.assertEqual(angle_a["boxes"][0]["box"], list(IN_ZONE))
        self.assertEqual(angle_b["frame_time"], START + 0.2 + 0.15)
        self.assertEqual(angle_b["event_ids"], ["b1"])

        # both sides know the other event
        for event_id, camera, other in (("a1", "cam_b", "b1"), ("b1", "cam_a", "a1")):
            data = self.last_sent(event_id)
            self.assertEqual(data["sets"], [angle_set])
            (link,) = data["links"]
            self.assertEqual((link["camera"], link["event_id"]), (camera, other))
            self.assertFalse(link["ambiguous"])

    def test_pictures_show_the_moment_of_the_trigger(self):
        """The writer is behind while the shared buffer is already reused."""
        self.start(make_config({"cam_a": LINKED, "cam_b": LINKED}))
        gate = threading.Event()
        write_image = LinkedAngleWriter._write_image

        def wait_then_write(writer, image):
            gate.wait(5)
            write_image(writer, image)

        with patch.object(LinkedAngleWriter, "_write_image", wait_then_write):
            self.frame("cam_b", START, level=180)
            self.frame("cam_a", START, person("a1", IN_ZONE, START))
            self.frame(
                "cam_a", START + 0.2, person("a1", IN_ZONE, START + 0.2), level=60
            )

            for i in range(2, 6):
                t = START + i * 0.2
                self.frame("cam_a", t, person("a1", IN_ZONE, t), level=250)
                self.frame("cam_b", t, level=5)

            gate.set()
            (angle_set,) = self.sets()

        for angle, level in zip(angle_set["angles"], (60, 180)):
            image = cv2.imread(os.path.join(self.root, angle["image"]))
            self.assertEqual(image.shape, (HEIGHT, WIDTH, 3))
            expected = (level - 16) * 255 / 219
            self.assertAlmostEqual(float(image.mean()), expected, delta=3)

    def test_four_cameras_with_nobody_on_one(self):
        self.start(make_config({f"cam_{c}": LINKED for c in "abcd"}))

        for i in range(3):
            t = START + i * 0.2
            self.frame("cam_b", t, person("b1", OUTSIDE if i < 2 else IN_ZONE, t))

        # cam_b triggers alone, the others have no frame yet
        self.assertEqual(self.linked.last_sets, {})

        for i in range(3, 20):
            t = START + i * 0.2
            self.frame("cam_a", t)
            self.frame("cam_c", t, person("c1", IN_ZONE, t))
            self.frame("cam_d", t, person("d1", OUTSIDE, t))
            self.frame("cam_b", t, person("b1", IN_ZONE, t))

        angle_set = self.sets()[-1]
        angles = {angle["camera"]: angle for angle in angle_set["angles"]}
        self.assertEqual(set(angles), set(self.states))
        self.assertEqual(angles["cam_a"]["boxes"], [])
        self.assertEqual(angles["cam_a"]["event_ids"], [])
        self.assertTrue(angles["cam_a"]["detect"])
        # seen by the camera, but not in the zone
        self.assertEqual(angles["cam_d"]["event_ids"], [])
        self.assertFalse(angles["cam_d"]["boxes"][0]["in_zone"])

        for angle in angle_set["angles"]:
            self.assertTrue(os.path.isfile(os.path.join(self.root, angle["image"])))

        self.assertEqual(
            [link["event_id"] for link in self.last_sent("b1")["links"]], ["c1"]
        )

    def test_two_people_make_the_links_ambiguous(self):
        self.start(make_config({"cam_a": LINKED, "cam_b": LINKED}))

        for i in range(2):
            t = START + i * 0.2
            self.frame("cam_b", t, person("b1", IN_ZONE, t), person("b2", IN_ZONE_2, t))
            self.frame("cam_a", t, person("a1", IN_ZONE, t))

        self.linked.last_sets.clear()
        t = START + 2.5
        self.frame("cam_b", t, person("b1", IN_ZONE, t), person("b2", IN_ZONE_2, t))
        self.frame("cam_a", t, person("a1", IN_ZONE, t))
        angle_set = self.sets()[-1]
        self.assertTrue(angle_set["ambiguous"])

        links = self.last_sent("a1")["links"]
        self.assertEqual({link["event_id"] for link in links}, {"b1", "b2"})
        self.assertTrue(all(link["ambiguous"] for link in links))

        for event_id in ("b1", "b2"):
            (link,) = self.last_sent(event_id)["links"]
            self.assertEqual(link["event_id"], "a1")
            self.assertTrue(link["ambiguous"])

    def test_repeat_schedule_and_cap(self):
        self.start(make_config({"cam_a": LINKED, "cam_b": LINKED}))

        for i in range(5 * 200):
            t = START + i * 0.2
            self.frame("cam_b", t)
            self.frame("cam_a", t, person("a1", IN_ZONE, t))

        times = [round(s["time"] - self.published[0][1]["time"]) for s in self.sets()]
        self.assertEqual(times, [0, 2, 4, 6, 8, 10, 20, 30, 40, 50, 60, 70])
        self.assertEqual(self.linked.writer.dropped, 0)
        self.assertEqual(len(self.last_sent("a1")["sets"]), 12)
        self.assertEqual(len(self.files()), 24)

    def test_cameras_triggering_together_share_a_set(self):
        self.start(make_config({"cam_a": LINKED, "cam_b": LINKED}))

        for i in range(2 + 5 * 9):
            t = START + i * 0.2
            box = OUTSIDE if i < 2 else IN_ZONE
            self.frame("cam_a", t, person("a1", box, t))
            self.frame("cam_b", t + 0.05, person("b1", box, t + 0.05))

        sets = self.sets()
        times = [s["time"] for s in sets]
        self.assertTrue(all(b - a >= 1 for a, b in zip(times, times[1:])))
        # b1 entered just after the first set, so it gets one a second later and
        # from then on both share every set
        self.assertEqual(len(sets), 5)
        self.assertTrue(all(len(s["angles"][1]["event_ids"]) == 1 for s in sets[1:]))
        self.assertEqual(len(self.last_sent("a1")["links"]), 1)

    def test_leaving_stops_and_returning_starts_again(self):
        self.start(make_config({"cam_a": LINKED, "cam_b": LINKED}))

        for i in range(5 * 40):
            t = START + i * 0.2
            inside = i < 15 or i >= 150
            self.frame("cam_b", t)
            self.frame("cam_a", t, person("a1", IN_ZONE if inside else OUTSIDE, t))

        times = [s["time"] - START for s in self.sets()]
        self.assertFalse([t for t in times if 3 < t < 30])
        self.assertEqual(len([t for t in times if t >= 30]), 5)

    def test_disabled_and_stale_cameras_are_missing(self):
        self.start(make_config({f"cam_{c}": LINKED for c in "abcd"}))
        self.config.cameras["cam_c"].enabled = False
        self.frame("cam_b", START)
        self.frame("cam_c", START)
        self.frame("cam_a", START, person("a1", IN_ZONE, START))
        self.frame("cam_a", START + 0.2, person("a1", IN_ZONE, START + 0.2))
        # cam_b has stopped sending
        self.frame("cam_a", START + 5, person("a1", IN_ZONE, START + 5))
        (angle_set,) = self.sets()
        self.assertEqual([a["camera"] for a in angle_set["angles"]], ["cam_a", "cam_b"])
        self.assertEqual(angle_set["missing"], ["cam_c", "cam_d"])

    def test_nobody_seen_is_marked_when_detection_is_off(self):
        self.start(make_config({"cam_a": LINKED, "cam_b": LINKED}))
        self.config.cameras["cam_b"].detect.enabled = False
        self.frame("cam_b", START)
        self.frame("cam_a", START, person("a1", IN_ZONE, START))
        self.frame("cam_a", START + 0.2, person("a1", IN_ZONE, START + 0.2))
        (angle_set,) = self.sets()
        self.assertEqual([a["detect"] for a in angle_set["angles"]], [True, False])

    def test_who_can_trigger(self):
        """Not a car, a false positive, a lost track or a skipped frame."""
        config = make_config(
            {"cam_a": LINKED, "cam_b": LINKED}, objects={"track": ["person", "car"]}
        )
        self.start(config)

        for i in range(3):
            t = START + i * 0.2
            self.frame("cam_b", t)
            self.frame(
                "cam_a",
                t,
                person("car", IN_ZONE, t, label="car"),
                person("weak", IN_ZONE, t, score=0.55),
                person("lost", IN_ZONE if i == 0 else OUTSIDE, START),
            )

        # no frame in memory
        t = START + 0.6
        self.states["cam_a"].update("gone", t, {}, [], [])
        self.linked.update("cam_a", t)
        self.assertEqual(self.sets(), [])
        self.assertEqual(self.linked.events, {})

    def test_same_name_without_the_option_stays_apart(self):
        self.start(
            make_config({"cam_a": LINKED, "cam_b": LINKED, "cam_c": {"shared": {}}})
        )
        self.assertEqual(self.linked.zone_cameras, {"shared": ["cam_a", "cam_b"]})
        self.frame("cam_b", START)

        for t in (START, START + 0.2):
            self.frame("cam_c", t, person("c1", IN_ZONE, t))

        self.assertEqual(self.sets(), [])
        self.assertEqual(self.linked.events, {})

    def test_errors_do_not_reach_the_tracking_loop(self):
        self.start(make_config({"cam_a": LINKED, "cam_b": LINKED}))
        self.linked.send_event = MagicMock(side_effect=RuntimeError)
        self.frame("cam_b", START)
        self.frame("cam_a", START, person("a1", IN_ZONE, START))

        with self.assertLogs("frigate.track.linked_zones", "ERROR"):
            self.frame("cam_a", START + 0.2, person("a1", IN_ZONE, START + 0.2))

        self.config.cameras["cam_a"].zones = None

        with self.assertLogs("frigate.track.linked_zones", "ERROR"):
            self.linked.refresh()


class TestLinkedZoneConfig(LinkedZonesTestCase):
    def test_config_output_only_changes_when_used(self):
        config = make_config({"cam_a": {"shared": {}}, "cam_b": LINKED})
        zones = {
            name: camera["zones"]["shared"]
            for name, camera in config.model_dump(mode="json")["cameras"].items()
        }
        self.assertNotIn("linked", zones["cam_a"])
        self.assertTrue(zones["cam_b"]["linked"])
        # what is written out can be read again
        FrigateConfig(
            **{
                **config.model_dump(include={"mqtt"}, exclude_unset=True),
                "cameras": {
                    "cam_a": {
                        "ffmpeg": {
                            "inputs": [{"path": "rtsp://a", "roles": ["detect"]}]
                        },
                        "zones": {
                            "shared": {"coordinates": "0,0,1,0,1,1", "linked": True}
                        },
                    }
                },
            }
        )

    def test_one_camera_warns_and_does_nothing(self):
        with self.assertLogs("frigate.config.config", "WARNING") as logs:
            config = make_config({"cam_a": LINKED, "cam_b": {"shared": {}}})

        self.assertIn("linked on camera cam_a only", "".join(logs.output))
        self.start(config)
        self.assertFalse(self.linked.active)
        self.assertIsNone(self.linked.writer)

    def test_replay_cameras_are_left_out(self):
        config = make_config({"cam_a": LINKED, "cam_b": LINKED})
        config.cameras["_replay_cam_a"] = config.cameras["cam_a"]
        self.assertEqual(
            LinkedZones(config, {}, MagicMock(), MagicMock()).zone_cameras,
            {"shared": ["cam_a", "cam_b"]},
        )

    def test_config_changes_while_running(self):
        self.start(make_config({"cam_a": {"shared": {}}, "cam_b": LINKED}))
        self.assertFalse(self.linked.active)
        self.config.cameras["cam_a"].zones["shared"].linked = True
        self.linked.refresh()
        self.assertTrue(self.linked.active)
        self.frame("cam_b", START)
        self.frame("cam_a", START, person("a1", IN_ZONE, START))
        self.frame("cam_a", START + 0.2, person("a1", IN_ZONE, START + 0.2))
        self.config.cameras["cam_a"].zones["shared"].enabled = False
        self.linked.refresh()
        # still looking after the running event
        self.assertTrue(self.linked.active)
        self.frame("cam_a", START + 0.4)
        self.frame("cam_a", START + 0.6)
        self.assertFalse(self.linked.active)
        self.assertEqual(len(self.linked.writer._orphan_checks), 1)
        self.assertEqual(len(self.sets()), 1)


class TestLinkedAngleWriter(LinkedZonesTestCase):
    def test_full_queue_drops_and_recovers(self):
        self.start(make_config({"cam_a": LINKED, "cam_b": LINKED}))
        gate = threading.Event()
        write = LinkedAngleWriter._write

        def wait_then_write(writer, *args):
            gate.wait(5)
            write(writer, *args)

        frame_bytes = HEIGHT * 3 // 2 * WIDTH

        with (
            patch.object(LinkedAngleWriter, "_write", wait_then_write),
            patch.object(linked_zones, "MAX_QUEUED_BYTES", 4 * frame_bytes),
            self.assertLogs("frigate.track.linked_zones", "WARNING"),
        ):
            for i in range(5 * 9):
                t = START + i * 0.2
                self.frame("cam_b", t, person("b1", IN_ZONE, t))
                self.frame("cam_a", t, person("a1", IN_ZONE, t))

            writer = self.linked.writer
            self.assertEqual(writer.dropped, 3)
            self.assertLessEqual(writer._queued_bytes, 4 * frame_bytes)
            data = self.last_sent("b1")
            self.assertEqual(len(data["sets"]), 2)
            # the link is known even though its pictures were dropped
            self.assertGreater(data["links"][0]["last_time"], data["sets"][-1]["time"])
            gate.set()
            self.assertEqual(len(self.sets()), 2)
            self.assertEqual(writer._queued_bytes, 0)

        self.assertEqual(len(self.files()), 4)

    def test_failed_write_is_published_without_image(self):
        self.start(make_config({"cam_a": LINKED, "cam_b": LINKED}))

        with (
            patch("frigate.track.linked_zones.cv2.imencode", side_effect=OSError),
            self.assertLogs("frigate.track.linked_zones", "ERROR"),
        ):
            self.frame("cam_b", START)
            self.frame("cam_a", START, person("a1", IN_ZONE, START))
            self.frame("cam_a", START + 0.2, person("a1", IN_ZONE, START + 0.2))
            (angle_set,) = self.sets()

        self.assertEqual([a["image"] for a in angle_set["angles"]], [None, None])
        self.assertEqual(self.files(), [])

    def test_shutdown_does_not_hang(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        writer = LinkedAngleWriter(MagicMock())

        with patch.object(LinkedAngleWriter, "_write", lambda *_: gate.wait(10)):
            writer.start()

            for _ in range(3):
                self.assertTrue(writer.submit({}, []))

            with self.assertLogs("frigate.track.linked_zones", "WARNING"):
                writer.stop(timeout=0.2)

            self.assertFalse(writer.submit({}, []))
            gate.set()
            writer.join(5)
            self.assertFalse(writer.is_alive())

    def test_leftovers_of_unsaved_events_are_removed(self):
        for event_id in ("saved", "lost"):
            os.makedirs(os.path.join(self.clips, "linked_angles/cam_a", event_id))

        self.insert_event("saved")
        writer = LinkedAngleWriter(MagicMock())
        writer.start()
        writer.stop()
        self.assertEqual(
            os.listdir(os.path.join(self.clips, "linked_angles/cam_a")), ["saved"]
        )

    def test_pictures_of_unsaved_event_are_removed_after_it_ended(self):
        with patch.object(linked_zones, "ORPHAN_CHECK_DELAY", 0.05):
            writer = LinkedAngleWriter(MagicMock())
            writer.start()

            for event_id in ("saved", "lost"):
                os.makedirs(os.path.join(self.clips, "linked_angles/cam_a", event_id))

            self.insert_event("saved")
            writer.check_orphan("cam_a", "saved")
            writer.check_orphan("cam_a", "lost")

            for _ in range(100):
                if not os.path.isdir(
                    os.path.join(self.clips, "linked_angles/cam_a/lost")
                ):
                    break

                threading.Event().wait(0.05)

            writer.stop()

        self.assertEqual(
            os.listdir(os.path.join(self.clips, "linked_angles/cam_a")), ["saved"]
        )

    @staticmethod
    def insert_event(event_id: str, **values: Any) -> None:
        Event.insert(
            **{
                "id": event_id,
                "label": "person",
                "camera": "cam_a",
                "start_time": START,
                "end_time": START + 10,
                "zones": [],
                "has_clip": False,
                "has_snapshot": True,
                "data": {},
                **values,
            }
        ).execute()


class TestLinkedAnglesCleanup(LinkedZonesTestCase):
    def make_files(self, event_id: str, camera: str = "cam_a") -> str:
        folder = os.path.join(self.clips, "linked_angles", camera, event_id)
        os.makedirs(folder)
        open(os.path.join(folder, "01-cam_b.webp"), "w").close()
        return folder

    def test_removed_with_the_snapshot(self):
        folder, other = self.make_files("e1"), self.make_files("e2")
        event = Event(id="e1", camera="cam_a")
        self.assertTrue(delete_event_snapshot(event))
        self.assertFalse(os.path.exists(folder))
        self.assertTrue(os.path.exists(other))
        # and there is nothing to delete for most events
        self.assertTrue(delete_event_snapshot(event))
        # an empty id must not take the other events with it
        delete_linked_angles("cam_a", "")
        self.assertTrue(os.path.exists(other))

    def test_removed_with_the_snapshot_retention(self):
        config = make_config({"cam_a": LINKED, "cam_b": LINKED})
        TestLinkedAngleWriter.insert_event("old", has_clip=True)
        TestLinkedAngleWriter.insert_event("kept", retain_indefinitely=True)
        old, kept = self.make_files("old"), self.make_files("kept")
        EventCleanup(config, MagicMock(), MagicMock()).expire_snapshots()
        self.assertFalse(os.path.exists(old))
        self.assertTrue(os.path.exists(kept))

    def test_removed_with_an_event_that_has_no_snapshot(self):
        config = make_config({"cam_a": LINKED, "cam_b": LINKED})
        TestLinkedAngleWriter.insert_event("e1", has_snapshot=False)
        folder = self.make_files("e1")
        stop_event = MagicMock()
        stop_event.wait.side_effect = [False, True]
        cleanup = EventCleanup(config, stop_event, MagicMock())

        with (
            patch.object(cleanup, "expire_clips", return_value=[]),
            patch.object(cleanup, "expire_snapshots"),
        ):
            cleanup.run()

        self.assertFalse(os.path.exists(folder))
        self.assertEqual(Event.select().count(), 0)

    def test_removed_with_the_camera(self):
        folder, other = self.make_files("e1"), self.make_files("e2", "cam_a-2")

        with (
            patch("frigate.util.camera_cleanup.CLIPS_DIR", self.clips),
            patch("frigate.util.camera_cleanup.THUMB_DIR", self.clips + "/thumbs"),
            patch("frigate.util.camera_cleanup.RECORD_DIR", self.root + "/recordings"),
        ):
            cleanup_camera_files("cam_a")

        self.assertFalse(os.path.exists(folder))
        self.assertTrue(os.path.exists(other))


class TestLinkedAnglesApi(BaseTestHttp):
    def setUp(self):
        super().setUp([Event, Timeline])
        self.app = self.create_app()

    def test_returned_with_the_event_and_deleted_with_it(self):
        linked = {"sets": [{"zone": "shared"}], "links": [{"event_id": "b1"}]}

        with (
            tempfile.TemporaryDirectory() as angles_dir,
            patch("frigate.util.file.LINKED_ANGLES_DIR", angles_dir),
            AuthTestClient(self.app) as client,
        ):
            for event_id in ("a1", "a2"):
                self.insert_mock_event(event_id, data={"linked_angles": linked})
                os.makedirs(os.path.join(angles_dir, "front_door", event_id))

            event = client.get("/events/a1").json()
            self.assertEqual(event["data"]["linked_angles"], linked)
            self.assertEqual(client.delete("/events/a1").status_code, 200)
            self.assertEqual(os.listdir(f"{angles_dir}/front_door"), ["a2"])


class TestLinkedZonePipeline(LinkedZonesTestCase):
    def frames(self) -> list[Any]:
        frames = []

        for i in range(40):
            t = START + i * 0.2
            box = IN_ZONE if 5 <= i < 30 else OUTSIDE
            frames.append(("cam_a", t, [person("a1", box, t)] if i < 35 else []))
            frames.append(("cam_b", t, [person("b1", box, t)] if i < 38 else []))

        return frames

    def test_nothing_happens_without_the_option(self):
        zones = {"shared": {}}

        with (
            patch.object(LinkedZones, "update") as update,
            patch.object(LinkedAngleWriter, "start") as start,
        ):
            result = self.run_pipeline(
                make_config({"cam_a": zones, "cam_b": zones}), self.frames()
            )

        update.assert_not_called()
        start.assert_not_called()
        self.assertFalse(self.processor.linked_zones.active)
        self.assertNotIn("linked_angles", [topic for topic, *_ in result["published"]])
        self.assertEqual({e[0] for e in result["events"]}, {"tracked_object"})
        self.assertEqual(set(result["rows"]), {"a1", "b1"})
        self.assertFalse(any("linked" in name for name in result["files"]))
        self.assertNotIn("linked", json.dumps(result["rows"]))

    def test_only_additions_with_the_option(self):
        """Everything Frigate did before stays as it is."""
        off = self.run_pipeline(
            make_config({"cam_a": {"shared": {}}, "cam_b": {"shared": {}}}),
            self.frames(),
        )
        Event.delete().execute()
        on = self.run_pipeline(
            make_config({"cam_a": LINKED, "cam_b": LINKED}), self.frames()
        )

        linked = [json.loads(p) for t, p, _ in on["published"] if t == "linked_angles"]
        self.assertGreaterEqual(len(linked), 3)
        self.assertEqual(
            [m for m in on["published"] if m[0] != "linked_angles"], off["published"]
        )
        self.assertEqual(
            [e for e in on["events"] if e[0] != "linked_angles"], off["events"]
        )
        self.assertEqual(on["detections"], off["detections"])
        self.assertEqual(
            [f for f in on["files"] if "linked_angles" not in f], off["files"]
        )

        for event_id, other in (("a1", "b1"), ("b1", "a1")):
            # the final write of the event still has them
            data = on["rows"][event_id]["data"].pop("linked_angles")
            self.assertIsNotNone(on["rows"][event_id]["end_time"])
            self.assertEqual(data["links"][0]["event_id"], other)
            self.assertEqual(data["sets"], linked[-len(data["sets"]) :])

            for angle_set in data["sets"]:
                for angle in angle_set["angles"]:
                    self.assertIn(angle["image"], on["files"])

        self.assertEqual(on["rows"], off["rows"])
        self.assertEqual(self.event_processor.linked_angles, {})

    def test_stored_while_the_event_is_running(self):
        result = self.run_pipeline(
            make_config({"cam_a": LINKED, "cam_b": LINKED}), self.frames()[:50]
        )
        row = result["rows"]["a1"]
        self.assertIsNone(row["end_time"])
        self.assertTrue(row["data"]["linked_angles"]["sets"])
        self.assertEqual(row["data"]["type"], "object")


if __name__ == "__main__":
    unittest.main()
