from builders import thumbs_down_hand, thumbs_up_hand, upright_hand
from sentry.gestures import ALL_GESTURES, GestureWatcher
from sentry.hand_gestures import (
    HAND_GESTURES,
    fingers_up,
    fist,
    open_palm,
    peace,
    pointing,
    thumbs_down,
    thumbs_up,
)

# The arm poses read from the skeleton until they were removed.
ARM_POSES = {"hands_up", "left_arm_raised", "right_arm_raised", "arms_crossed", "t_pose"}
FIST = upright_hand(False, False, False, False, False)


# --- finger shapes ----------------------------------------------------------

def test_fingers_up_reads_each_digit():
    assert fingers_up(upright_hand(True, True, False, False, True).lm) == [
        True, True, False, False, True]


def test_open_palm_and_fist():
    assert open_palm(upright_hand(True, True, True, True, True))
    assert fist(upright_hand(False, False, False, False, False))
    assert not fist(upright_hand(True, False, False, False, False))


def test_peace_and_pointing():
    peace_sign = upright_hand(False, True, True, False, False)
    point = upright_hand(False, True, False, False, False)
    assert peace(peace_sign) and not pointing(peace_sign)
    assert pointing(point) and not peace(point)


def test_thumbs_up_and_down():
    up, down = thumbs_up_hand(), thumbs_down_hand()
    assert thumbs_up(up) and not thumbs_down(up)
    assert thumbs_down(down) and not thumbs_up(down)
    assert not fist(up)


def test_an_upright_open_thumb_alone_is_not_thumbs_up():
    # Thumb out sideways with the fingers folded: its tip is level with the
    # folded fingertips rather than above them.
    assert not thumbs_up(upright_hand(True, False, False, False, False))


# --- the catalogue and its priority order -----------------------------------

def test_gesture_priority_order():
    assert list(HAND_GESTURES) == ["thumbs_up", "thumbs_down", "peace",
                                   "pointing", "open_palm", "fist"]
    assert set(ALL_GESTURES) == set(HAND_GESTURES)


def test_arm_poses_are_no_longer_gestures():
    assert not ARM_POSES & set(ALL_GESTURES)


# --- the watcher: hold, fire once, re-arm -----------------------------------

def test_a_gesture_must_hold_for_three_frames_and_fires_once():
    watcher = GestureWatcher()
    results = [watcher.update([thumbs_up_hand()]) for _ in range(4)]
    assert results == [(None, False), (None, False),
                       ("thumbs_up", True), ("thumbs_up", False)]


def test_a_gesture_fires_again_after_it_is_released():
    watcher = GestureWatcher()
    for _ in range(4):
        watcher.update([thumbs_up_hand()])
    released = [watcher.update(()) for _ in range(3)]
    assert released[-1] == (None, False)
    again = [watcher.update([thumbs_up_hand()]) for _ in range(3)]
    assert again[-1] == ("thumbs_up", True)


def test_the_earlier_gesture_in_the_list_wins_when_two_hands_disagree():
    watcher = GestureWatcher()
    for _ in range(3):
        result = watcher.update([FIST, thumbs_up_hand()])
    assert result == ("thumbs_up", True)


def test_nothing_fires_without_hands():
    watcher = GestureWatcher()
    assert [watcher.update() for _ in range(5)] == [(None, False)] * 5
