from sentry.hand_gestures import HAND_GESTURES
from sentry.voting import Voter

# Gestures are finger shapes, read by the hand model in hand_gestures.py. This
# module decides when one counts. The pose model is still needed, but only to
# tie hands to the verified person (binder.py); it no longer supplies gestures.

# Everything the system can recognise, for validating permissions.toml.
ALL_GESTURES = HAND_GESTURES


class GestureWatcher:
    # A gesture has to hold for a few frames before it counts, and it fires once
    # rather than on every frame it stays up. Without the latch a raised hand
    # would trigger thirty times a second.
    def __init__(self):
        self.voters = {name: Voter() for name in ALL_GESTURES}
        self.active = None

    def update(self, hands=()):
        stable = None
        for name, test in HAND_GESTURES.items():
            # bool() is deliberate: a numpy bool here would never match `is True`.
            hit = self.voters[name].update(bool(any(test(h) for h in hands)))
            if stable is None and hit is True:
                stable = name

        fired = stable is not None and stable != self.active
        self.active = stable
        return stable, fired
