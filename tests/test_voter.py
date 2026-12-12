from sentry.voting import Voter


def feed(voter, values):
    return [voter.update(v) for v in values]


def test_needs_three_of_five_votes():
    assert feed(Voter(), ["Mert", "Mert", "Mert"]) == [None, None, "Mert"]


def test_majority_survives_a_bad_frame():
    voter = Voter()
    feed(voter, ["Mert"] * 3)
    assert voter.update(None) == "Mert"
    assert voter.update("Ayse") == "Mert"


def test_old_votes_fall_out_of_the_window():
    voter = Voter()
    feed(voter, ["Mert"] * 5)
    assert feed(voter, ["Ayse"] * 3) == ["Mert", "Mert", "Ayse"]


def test_a_stable_false_is_returned_as_false_not_none():
    # Callers compare with `is True`, so the distinction matters.
    assert feed(Voter(), [False] * 3)[-1] is False


def test_custom_window_and_threshold():
    assert feed(Voter(window=3, min_votes=2), ["a", "b", "a"]) == [None, None, "a"]


def test_reset_forgets_every_vote():
    voter = Voter()
    feed(voter, ["Mert"] * 5)
    voter.reset()
    assert feed(voter, ["Ayse"] * 3) == [None, None, "Ayse"]
