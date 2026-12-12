import pytest

from sentry.permissions import Permissions


def write(tmp_path, body):
    path = tmp_path / "permissions.toml"
    path.write_text("[permissions]\n" + body, encoding="utf-8")
    return path


def test_listed_gestures_are_granted_and_the_rest_denied(tmp_path):
    rights = Permissions(write(tmp_path, 'Mert = ["thumbs_up", "fist"]\n'))
    assert rights.allowed("Mert", "thumbs_up")
    assert rights.allowed("Mert", "fist")
    assert not rights.allowed("Mert", "peace")


def test_unlisted_person_is_denied(tmp_path):
    rights = Permissions(write(tmp_path, 'Mert = ["*"]\n'))
    assert not rights.allowed("Ayse", "thumbs_up")


def test_star_gesture_grants_everything(tmp_path):
    rights = Permissions(write(tmp_path, 'Mert = ["*"]\n'))
    assert rights.allowed("Mert", "peace")
    assert rights.allowed("Mert", "anything")


def test_star_person_covers_anyone_recognised(tmp_path):
    rights = Permissions(write(tmp_path, '"*" = ["thumbs_up"]\n'))
    assert rights.allowed("Ayse", "thumbs_up")
    assert not rights.allowed("Ayse", "fist")


def test_an_unidentified_caller_is_always_refused(tmp_path):
    rights = Permissions(write(tmp_path, '"*" = ["*"]\n'))
    assert not rights.allowed(None, "thumbs_up")
    assert not rights.allowed("", "thumbs_up")


def test_missing_file_denies_everything(tmp_path, capsys):
    rights = Permissions(tmp_path / "nope.toml")
    assert not rights.allowed("Mert", "thumbs_up")
    assert "missing" in capsys.readouterr().out


def test_missing_section_denies_everything(tmp_path):
    path = tmp_path / "permissions.toml"
    path.write_text("# nothing here\n", encoding="utf-8")
    assert not Permissions(path).allowed("Mert", "thumbs_up")


def test_unknown_gesture_name_is_reported(tmp_path, capsys):
    Permissions(write(tmp_path, 'Mert = ["thumb_up"]\n'))
    assert "unknown gesture 'thumb_up' for 'Mert'" in capsys.readouterr().out


def test_known_gesture_names_are_not_reported(tmp_path, capsys):
    Permissions(write(tmp_path, 'Mert = ["thumbs_up", "*"]\n'))
    assert "WARNING" not in capsys.readouterr().out


def test_removed_arm_poses_are_reported_as_unknown(tmp_path, capsys):
    # A file written while arm poses existed says so at startup instead of
    # silently granting nothing for them.
    rights = Permissions(write(tmp_path, '"*" = ["hands_up", "thumbs_up"]\n'))
    assert "unknown gesture 'hands_up' for '*'" in capsys.readouterr().out
    assert rights.allowed("Ayse", "thumbs_up")


# --- a file that is written wrongly ----------------------------------------

def test_a_plain_string_value_is_ignored_and_reported(tmp_path, capsys):
    rights = Permissions(write(tmp_path, 'Mert = "thumbs_up"\n'))
    assert not rights.allowed("Mert", "thumbs_up")
    out = capsys.readouterr().out
    assert "'Mert' must be a list" in out
    assert "unknown gesture" not in out        # no letter-by-letter noise


def test_a_string_star_does_not_grant_everything(tmp_path):
    rights = Permissions(write(tmp_path, 'Mert = "*"\n'))
    assert not rights.allowed("Mert", "fist")


def test_non_text_entries_are_dropped_and_reported(tmp_path, capsys):
    rights = Permissions(write(tmp_path, 'Mert = ["fist", 3]\n'))
    assert rights.allowed("Mert", "fist")
    assert "'Mert' has a non-text entry 3" in capsys.readouterr().out


def test_other_entries_survive_a_bad_one(tmp_path):
    rights = Permissions(write(tmp_path, 'Mert = "fist"\nAyse = ["peace"]\n'))
    assert rights.allowed("Ayse", "peace")


def test_malformed_toml_stops_with_a_clear_message(tmp_path):
    path = tmp_path / "permissions.toml"
    path.write_text("[permissions\nMert = [\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="permissions.toml is not valid TOML"):
        Permissions(path)


def test_a_permissions_key_that_is_not_a_table_stops(tmp_path):
    path = tmp_path / "permissions.toml"
    path.write_text('permissions = ["fist"]\n', encoding="utf-8")
    with pytest.raises(SystemExit, match=r"\[permissions\] must be a table"):
        Permissions(path)
