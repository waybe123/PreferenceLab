import sys

import fire
import pytest

from preferencelab.cli import main


def test_help(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["preferencelab", "--help"])
    with pytest.raises(fire.core.FireExit) as e:
        main()
    assert e.value.code == 0
