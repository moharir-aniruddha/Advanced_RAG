"""The port comes from the PORT setting (hosting services choose it)."""
import os
import subprocess
import sys

import pytest

from app import config

CODE = (
    "import sys, types; fake = types.ModuleType('dotenv'); fake.load_dotenv = lambda *a, **k: False; "
    "sys.modules['dotenv'] = fake; from app import config; print(config.PORT)"
)


def port_with(value):
    """The port a fresh interpreter reads, with .env loading off and PORT set to value (None = not set)."""
    env = {k: v for k, v in os.environ.items() if k != "PORT"}
    if value is not None:
        env["PORT"] = value
    result = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, env=env,
                            cwd=config.PROJECT_ROOT, check=True)
    return result.stdout.strip()


@pytest.mark.parametrize("value,expected", [
    (None, "8000"),        # not set: the usual local port
    ("10000", "10000"),    # what a host passes in
    ("", "8000"),
    ("abc", "8000"),       # not a number: fall back instead of crashing
])
def test_port_comes_from_the_environment(value, expected):
    assert port_with(value) == expected
