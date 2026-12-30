"""Types for event management."""

from enum import Enum


class EventTypeEnum(str, Enum):
    api = "api"
    tracked_object = "tracked_object"
    linked_angles = "linked_angles"


class EventStateEnum(str, Enum):
    start = "start"
    update = "update"
    end = "end"


class RegenerateDescriptionEnum(str, Enum):
    thumbnails = "thumbnails"
    snapshot = "snapshot"
