import numpy as np
import pytest

from core.config import Config
from core.session_manager import Session


class TinyEncoder:
    """Small deterministic feature map for tests only."""

    def __init__(self, c):
        self.calls = 0

    def fits(self, text):
        return len(text) <= 120

    def encode(self, texts, progress=None):
        self.calls += 1
        if progress:
            progress(1.0)
        return np.array(
            [[t.lower().count("red"), t.lower().count("blue"), 0.1] for t in texts],
            dtype=np.float32,
        )

    def query(self, text):
        return self.encode([text])


@pytest.fixture
def session():
    return Session(Config(), TinyEncoder)


@pytest.fixture
def loaded(session):
    session.process_file(
        [
            ("a.txt", b"Red apples cost 20 rupees in 2024."),
            ("b.txt", b"Blue pears cost 15 rupees in 2023."),
        ]
    )
    return session
