import numpy as np
import pytest

from builders import FACE_BOX, FACE_WIDTH, make_hand, make_person
from sentry.binder import (
    HAND_MATCH,
    MAX_REACH,
    IdentityBinder,
    foreign_hands,
    in_reach,
    match_hands,
    match_owner,
    owner_hands,
)
from sentry.skeleton import L_ELBOW, L_EYE, L_WRIST, NOSE, R_EYE, R_WRIST

# --- which skeleton belongs to the face -------------------------------------

def test_match_owner_picks_the_skeleton_whose_head_is_in_the_face_box():
    owner = make_person()
    elsewhere = make_person(NOSE=(600, 100))
    assert match_owner([elsewhere, owner], FACE_BOX) is owner


def test_match_owner_returns_none_when_no_head_is_in_the_box():
    assert match_owner([make_person(NOSE=(600, 100))], FACE_BOX) is None
    assert match_owner([], FACE_BOX) is None


def test_match_owner_accepts_a_head_inside_the_padding():
    # The box is 60 wide, so 25% padding reaches 15 px past its right edge.
    just_inside = make_person(NOSE=(364, 95))
    just_outside = make_person(NOSE=(366, 95))
    assert match_owner([just_inside], FACE_BOX) is just_inside
    assert match_owner([just_outside], FACE_BOX) is None


def test_match_owner_prefers_the_head_closest_to_the_box_centre():
    near = make_person(NOSE=(321, 96))
    far = make_person(NOSE=(345, 70))
    assert match_owner([far, near], FACE_BOX) is near


def test_match_owner_falls_back_to_the_eyes_when_the_nose_is_lost():
    person = make_person(drop=(NOSE,))
    assert match_owner([person], FACE_BOX) is person


# --- reach and the arm chain ------------------------------------------------

def test_in_reach_boundary_is_inclusive():
    head = (0.0, 0.0)
    assert in_reach((MAX_REACH * 10, 0.0), head, 10)
    assert not in_reach((MAX_REACH * 10 + 0.01, 0.0), head, 10)


def test_owner_hands_returns_both_chained_wrists():
    wrists = owner_hands(make_person(), FACE_WIDTH)
    assert set(wrists) == {"left", "right"}
    np.testing.assert_allclose(wrists["left"], (410, 360))


def test_owner_hands_ignores_a_wrist_without_its_elbow():
    wrists = owner_hands(make_person(drop=(L_ELBOW,)), FACE_WIDTH)
    assert set(wrists) == {"right"}


def test_owner_hands_ignores_a_wrist_out_of_reach():
    far = make_person(L_WRIST=(320 + MAX_REACH * FACE_WIDTH + 50, 100))
    assert set(owner_hands(far, FACE_WIDTH)) == {"right"}


def test_owner_hands_is_empty_without_a_head():
    assert owner_hands(make_person(drop=(NOSE, L_EYE, R_EYE)), FACE_WIDTH) == {}


# --- tying MediaPipe hands to wrists -----------------------------------------

def test_match_hands_splits_owned_from_loose():
    wrists = {"left": np.array([410.0, 360.0])}
    on_wrist = make_hand((415, 365))
    stranger = make_hand((600, 100))
    owned, loose = match_hands([on_wrist, stranger], wrists, FACE_WIDTH)
    assert owned == [on_wrist]
    assert loose == [stranger]


def test_match_hands_boundary_is_inclusive():
    wrists = {"left": np.array([0.0, 0.0])}
    edge = make_hand((HAND_MATCH * 10, 0))
    past = make_hand((HAND_MATCH * 10 + 0.5, 0))
    owned, loose = match_hands([edge, past], wrists, 10)
    assert owned == [edge] and loose == [past]


def test_match_hands_without_wrists_makes_every_hand_loose():
    hand = make_hand((410, 360))
    assert match_hands([hand], {}, FACE_WIDTH) == ([], [hand])


def test_foreign_hands_counts_visible_wrists_of_everyone_but_the_owner():
    owner = make_person()
    other = make_person(drop=(R_WRIST,))        # one wrist showing
    assert foreign_hands([owner, other], owner) == 1
    assert foreign_hands([owner], owner) == 0


# --- the state machine ------------------------------------------------------

def step(binder, identity, owner=None, people=None, hands=(), face_seen=None):
    if face_seen is None:
        face_seen = identity is not None
    if people is None:
        people = [owner] if owner is not None else []
    return binder.update(identity, face_seen, owner, FACE_WIDTH, people, hands)


@pytest.fixture
def bound(clock):
    """A binder that has just verified Mert by both hands."""
    binder = IdentityBinder()
    owner = make_person()
    for _ in range(3):
        result = step(binder, "Mert", owner)
    assert binder.state == binder.BOUND
    assert result == ("OK", "Mert VERIFIED")
    return binder, owner


def test_starts_idle_with_no_identity(clock):
    binder = IdentityBinder()
    assert binder.state == binder.IDLE
    assert step(binder, None) == ("OK", "NO IDENTITY")


def test_known_face_asks_for_both_hands(clock):
    binder = IdentityBinder()
    owner = make_person(drop=(R_WRIST,))
    assert step(binder, "Mert", owner) == ("OK", "Mert: SHOW BOTH HANDS (1/2)")
    assert binder.state == binder.AWAITING_HANDS


def test_both_hands_must_hold_for_three_frames(clock):
    binder = IdentityBinder()
    owner = make_person()
    step(binder, "Mert", owner)
    step(binder, "Mert", owner)
    assert binder.state == binder.AWAITING_HANDS
    step(binder, "Mert", owner)
    assert binder.state == binder.BOUND


def test_losing_the_face_while_awaiting_hands_resets(clock):
    binder = IdentityBinder()
    step(binder, "Mert", make_person())
    step(binder, None)
    assert binder.state == binder.IDLE
    assert binder.identity is None


def test_refusing_to_show_hands_times_out(clock):
    binder = IdentityBinder()
    one_hand = make_person(drop=(R_WRIST,))
    step(binder, "Mert", one_hand)
    clock.advance(14.9)
    step(binder, "Mert", one_hand)
    assert binder.state == binder.AWAITING_HANDS
    clock.advance(0.2)
    step(binder, "Mert", one_hand)
    assert binder.state == binder.IDLE
    assert binder.identity is None


def test_hands_may_leave_the_frame_once_bound(bound):
    binder, _ = bound
    no_arms = make_person(drop=(L_WRIST, R_WRIST))
    assert step(binder, "Mert", no_arms) == ("OK", "Mert VERIFIED")
    assert binder.state == binder.BOUND


def test_face_leaving_starts_the_lease(bound, clock):
    binder, _ = bound
    assert step(binder, None) == ("WARN", "Mert LEFT FRAME")
    assert binder.state == binder.WARN
    assert binder.identity == "Mert"


def test_face_returning_within_the_lease_restores_the_binding(bound, clock):
    binder, owner = bound
    step(binder, None)
    clock.advance(4.9)
    step(binder, "Mert", owner)
    assert binder.state == binder.BOUND


def test_lease_expiry_drops_the_identity(bound, clock):
    binder, _ = bound
    step(binder, None)
    clock.advance(5.1)
    assert step(binder, None) == ("OK", "NO IDENTITY")
    assert binder.state == binder.IDLE
    assert binder.identity is None


def test_unknown_face_alarms_after_three_frames(clock):
    binder = IdentityBinder()
    for _ in range(2):
        assert step(binder, None, face_seen=True) == ("OK", "NO IDENTITY")
    assert step(binder, None, face_seen=True) == ("ALARM", "UNKNOWN PERSON")


def test_recognised_face_without_a_skeleton_reports_no_chain(bound):
    binder, _ = bound
    assert step(binder, "Mert", owner=None) == ("WARN", "Mert: NO BODY CHAIN")
    assert binder.state == binder.BOUND


def test_a_second_person_with_a_hand_up_raises_unchained_hand(bound):
    binder, owner = bound
    intruder = make_person(points={L_WRIST: (600, 300)})
    people = [owner, intruder]
    for _ in range(2):
        assert step(binder, "Mert", owner, people) == ("OK", "Mert VERIFIED")
    assert step(binder, "Mert", owner, people) == ("ALARM", "UNCHAINED HAND")


def test_a_loose_hand_with_no_body_raises_unchained_hand(bound):
    binder, owner = bound
    stray = [make_hand((600, 100))]
    for _ in range(2):
        step(binder, "Mert", owner, hands=stray)
    assert step(binder, "Mert", owner, hands=stray) == ("ALARM", "UNCHAINED HAND")


def test_hands_on_the_owners_wrists_are_owned_not_intruders(bound):
    binder, owner = bound
    own = make_hand((412, 362))
    for _ in range(3):
        result = step(binder, "Mert", owner, hands=[own])
    assert result == ("OK", "Mert VERIFIED")
    assert binder.owned_hands == [own]


def test_intruders_are_not_reported_after_the_owner_left(bound, clock):
    binder, _ = bound
    intruder = make_person(points={L_WRIST: (600, 300)})
    for _ in range(3):
        result = step(binder, None, people=[intruder])
    assert result == ("WARN", "Mert LEFT FRAME")


# --- switching to a different recognised person -----------------------------
# The hands were proved for one person; a different face has proved nothing.

def test_switch_while_bound_asks_the_new_person_for_both_hands(bound):
    binder, owner = bound
    assert step(binder, "Ayse", owner) == ("OK", "Ayse: SHOW BOTH HANDS (2/2)")
    assert binder.state == binder.AWAITING_HANDS
    assert binder.identity == "Ayse"


def test_switch_while_warn_asks_the_new_person_for_both_hands(bound, clock):
    binder, owner = bound
    step(binder, None)
    step(binder, "Ayse", owner)
    assert binder.state == binder.AWAITING_HANDS
    assert binder.identity == "Ayse"


def test_new_person_needs_three_fresh_frames_of_hands(bound):
    # Hand votes collected for the old identity must not carry over.
    binder, owner = bound
    step(binder, "Ayse", owner)
    step(binder, "Ayse", owner)
    step(binder, "Ayse", owner)
    assert binder.state == binder.AWAITING_HANDS
    step(binder, "Ayse", owner)
    assert binder.state == binder.BOUND
    assert binder.identity == "Ayse"


def test_new_person_gets_a_fresh_hands_timeout(bound, clock):
    binder, _ = bound
    one_hand = make_person(drop=(R_WRIST,))
    clock.advance(60)                       # long after Mert was verified
    step(binder, "Ayse", one_hand)
    clock.advance(14.9)
    step(binder, "Ayse", one_hand)
    assert binder.state == binder.AWAITING_HANDS
    clock.advance(0.2)
    step(binder, "Ayse", one_hand)
    assert binder.state == binder.IDLE
    assert binder.identity is None


def test_the_same_person_returning_keeps_the_binding(bound, clock):
    binder, owner = bound
    step(binder, None)
    step(binder, "Mert", owner)
    assert binder.state == binder.BOUND
