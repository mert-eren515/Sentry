"""Names that moved to the light modules are still importable from the old ones."""


def test_old_import_paths_still_work():
    import pose_detector
    import recognizer
    from sentry import skeleton, voting

    assert pose_detector.Person is skeleton.Person
    assert pose_detector.ARMS is skeleton.ARMS
    for name in ("NOSE", "L_EYE", "R_EYE", "L_SHOULDER", "R_SHOULDER",
                 "L_ELBOW", "R_ELBOW", "L_WRIST", "R_WRIST"):
        assert getattr(pose_detector, name) == getattr(skeleton, name)
    assert recognizer.Voter is voting.Voter
