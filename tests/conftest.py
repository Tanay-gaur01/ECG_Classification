import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from synthetic import make_study  # noqa: E402


@pytest.fixture(scope="session")
def study():
    return make_study(n_beats=250)
