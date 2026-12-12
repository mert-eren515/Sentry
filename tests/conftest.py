from types import SimpleNamespace

import pytest

from builders import FakeClock


@pytest.fixture
def clock(monkeypatch):
    """Freeze the binder's clock; advance it explicitly with clock.advance()."""
    from sentry import binder

    fake = FakeClock()
    monkeypatch.setattr(binder, "time", SimpleNamespace(monotonic=fake))
    return fake
