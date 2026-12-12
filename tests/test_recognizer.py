from types import SimpleNamespace

import numpy as np
import pytest

from sentry.recognizer import Recognizer, face_file, name_problem


def unit(*values):
    v = np.array(values, dtype=np.float32)
    return v / np.linalg.norm(v)


def face(*values):
    return SimpleNamespace(normed_embedding=unit(*values))


@pytest.fixture
def enrolled(tmp_path):
    np.save(tmp_path / "Mert.npy", np.array([unit(1, 0, 0), unit(1, 1, 0)]))
    np.save(tmp_path / "Ayse.npy", np.array([unit(0, 0, 1)]))
    return tmp_path


def test_loads_every_vector_of_every_person(enrolled, capsys):
    recognizer = Recognizer(folder=enrolled)
    assert sorted(set(recognizer.names)) == ["Ayse", "Mert"]
    assert len(recognizer.embeddings) == 3
    assert "2 person, 3 vector" in capsys.readouterr().out


def test_identifies_the_closest_vector(enrolled):
    recognizer = Recognizer(folder=enrolled)
    name, score = recognizer.identify(face(1, 1, 0.05))
    assert name == "Mert"
    assert score == pytest.approx(0.9994, abs=1e-3)
    assert recognizer.identify(face(0, 0.1, 1))[0] == "Ayse"


def test_below_threshold_is_nobody(enrolled):
    recognizer = Recognizer(folder=enrolled)
    name, score = recognizer.identify(face(-2, 2, 1))
    assert name is None
    assert score == pytest.approx(1 / 3, abs=1e-3)


def test_threshold_is_exclusive(enrolled):
    recognizer = Recognizer(folder=enrolled, threshold=1.0)
    assert recognizer.identify(face(1, 0, 0))[0] is None


def test_nobody_enrolled(tmp_path):
    assert Recognizer(folder=tmp_path).identify(face(1, 0, 0)) == (None, 0.0)


def test_a_pickled_file_is_refused_not_executed(tmp_path):
    # np.load keeps allow_pickle=False, so a crafted .npy cannot run code.
    np.save(tmp_path / "evil.npy", np.array([{"x": 1}], dtype=object),
            allow_pickle=True)
    with pytest.raises(ValueError):
        Recognizer(folder=tmp_path)


# --- names that can be enrolled ---------------------------------------------

@pytest.mark.parametrize("name", ["Mert", "Ayşe Yılmaz", "jean-luc", "O'Brien",
                                  "Mert.E", "x" * 64])
def test_ordinary_names_are_accepted(name):
    assert name_problem(name) is None


@pytest.mark.parametrize("name, reason", [
    ("", "empty"),
    ("x" * 65, "longer than 64"),
    ("../evil", "cannot contain /"),
    ("..\\evil", "cannot contain \\"),
    ("C:evil", "cannot contain :"),
    ("*", "cannot contain *"),
    ("a?b", "cannot contain ?"),
    ("tab\there", "cannot contain '\\t'"),
    ("..", "end with a dot"),
    ("Mert.", "end with a dot"),
    (" Mert", "start or end with a space"),
    ("con", "reserved"),
    ("LPT1.txt", "reserved"),
])
def test_unsafe_names_are_refused_with_a_reason(name, reason):
    assert reason in name_problem(name)


def test_faces_live_in_the_project_folder_whatever_the_working_directory():
    from sentry import paths
    assert face_file("Mert") == paths.PROJECT_DIR / "faces" / "Mert.npy"
    assert face_file("Mert").is_absolute()
    assert Recognizer.__init__.__defaults__[0] == paths.FACES_DIR
