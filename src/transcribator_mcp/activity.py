import itertools
import threading
import time
from collections import deque

_LOCK = threading.Lock()
_ACTIVE = {}
_RECENT = deque(maxlen=10)
_IDS = itertools.count(1)
MIN_FRACTION_FOR_ETA = 0.03


class Operation:
    def __init__(self, tool, video):
        self.id = next(_IDS)
        self.tool = tool
        self.video = video
        self.started = time.time()
        self.fraction = 0.0
        self.message = "Starting"

    def update(self, fraction, message=None):
        with _LOCK:
            self.fraction = max(self.fraction, min(max(float(fraction), 0.0), 1.0))
            if message:
                self.message = message

    def finish(self, error=None):
        with _LOCK:
            _ACTIVE.pop(self.id, None)
            _RECENT.appendleft({
                "tool": self.tool,
                "video": self.video,
                "seconds": round(time.time() - self.started, 1),
                "error": error,
                "finished": time.time(),
            })


def start(tool, video=None):
    operation = Operation(tool, video)
    with _LOCK:
        _ACTIVE[operation.id] = operation
    return operation


def snapshot():
    now = time.time()
    with _LOCK:
        active = []
        for op in _ACTIVE.values():
            elapsed = now - op.started
            eta = None
            if op.fraction >= MIN_FRACTION_FOR_ETA and op.fraction < 1.0:
                eta = round(elapsed * (1.0 - op.fraction) / op.fraction, 1)
            active.append({
                "id": op.id, "tool": op.tool, "video": op.video, "message": op.message,
                "percent": round(op.fraction * 100, 1), "elapsed": round(elapsed, 1), "eta": eta,
            })
        return {"active": active, "recent": list(_RECENT)}
