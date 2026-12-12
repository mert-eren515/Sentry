from builders import make_person, thumbs_down_hand, thumbs_up_hand, upright_hand
from sentry.gestures import (
    ALL_GESTURES,
    GESTURES,
    GestureWatcher,
    arms_crossed,
    hands_up,
    left_arm_raised,
    right_arm_raised,
    t_pose,
)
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
from sentry.skeleton import L_SHOULDER, NOSE, R_SHOULDER

HANDS_UP = make_person(L_WRIST=(400, 50), R_WRIST=(240, 50))
LEFT_UP = make_person(L_WRIST=(410, 50))
RIGHT_UP = make_person(R_WRIST=(230, 50))
CROSSED = make_person(L_WRIST=(280, 260), R_WRIST=(360, 260))
T_POSE = make_person(L_WRIST=(520, 205), R_WRIST=(120, 205))
STANDING = make_person()


# --- arm poses --------------------------------------------------------------

def test_hands_up():
    assert hands_up(HANDS_UP)
    assert not hands_up(STANDING)
    assert not hands_up(make_person(drop=(NOSE,), L_WRIST=(400, 50), R_WRIST=(240, 50)))


def test_one_arm_raised_uses_the_persons_own_side():
    assert left_arm_raised(LEFT_UP) and not right_arm_raised(LEFT_UP)
    assert right_arm_raised(RIGHT_UP) and not left_arm_raised(RIGHT_UP)


def test_both_arms_up_is_not_one_arm_raised():
    assert not left_arm_raised(HANDS_UP)
    assert not right_arm_raised(HANDS_UP)


def test_arms_crossed():
    assert arms_crossed(CROSSED)
    assert not arms_crossed(STANDING)
    # Crossed but down by the hips is not arms crossed.
    assert not arms_crossed(make_person(L_WRIST=(280, 400), R_WRIST=(360, 400)))


def test_t_pose():
    assert t_pose(T_POSE)
    assert not t_pose(STANDING)


def test_poses_need_both_shoulders():
    assert not t_pose(make_person(drop=(L_SHOULDER,), L_WRIST=(520, 205), R_WRIST=(120, 205)))
    assert not arms_crossed(make_person(drop=(R_SHOULDER,), L_WRIST=(280, 260), R_WRIST=(360, 260)))


def test_poses_reject_a_collapsed_shoulder_line():
    squashed = make_person(L_SHOULDER=(320, 200), R_SHOULDER=(320.5, 200),
                           L_WRIST=(520, 205), R_WRIST=(120, 205))
    assert not t_pose(squashed)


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
    assert list(GESTURES) == ["t_pose", "arms_crossed", "hands_up",
                              "left_arm_raised", "right_arm_raised"]
    assert set(ALL_GESTURES) == set(HAND_GESTURES) | set(GESTURES)


# --- the watcher: hold, fire once, re-arm -----------------------------------

def test_a_pose_must_hold_for_three_frames_and_fires_once():
    watcher = GestureWatcher()
    results = [watcher.update(HANDS_UP) for _ in range(4)]
    assert results == [(None, False), (None, False),
                       ("hands_up", True), ("hands_up", False)]


def test_a_pose_fires_again_after_it_is_released():
    watcher = GestureWatcher()
    for _ in range(4):
        watcher.update(HANDS_UP)
    released = [watcher.update(STANDING) for _ in range(3)]
    assert released[-1] == (None, False)
    again = [watcher.update(HANDS_UP) for _ in range(3)]
    assert again[-1] == ("hands_up", True)


def test_finger_shapes_win_over_arm_poses():
    watcher = GestureWatcher()
    for _ in range(3):
        result = watcher.update(HANDS_UP, [thumbs_up_hand()])
    assert result == ("thumbs_up", True)


def test_nothing_fires_without_a_person_or_hands():
    watcher = GestureWatcher()
    assert [watcher.update(None) for _ in range(5)] == [(None, False)] * 5
