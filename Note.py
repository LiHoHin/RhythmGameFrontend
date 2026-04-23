NOTE_SPEED = 300

class Note:
    def __init__(self, kind, x, timestamp_ms=0, mode=1, duration_ms=0, y=-50):
        self.kind = kind
        self.x = x
        self.y = y
        self.timestamp_ms = timestamp_ms
        self.mode = mode  # 1: hit, 2: hold
        self.duration_ms = duration_ms
        self.hit = False
        # hold tracking
        self.hold_started_at = None
        self.hold_completed = False

    def update(self, dt):
        self.y += NOTE_SPEED * dt
