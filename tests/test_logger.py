"""Log messages must reach the console (a hosting service only shows the console), not just the file."""
import subprocess
import sys

from app import config


def test_messages_are_printed_to_the_console():
    code = (
        "from app.observability.logger import logger; "
        "logger.error('console-check-message')"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            cwd=config.PROJECT_ROOT, check=True)
    assert "console-check-message" in result.stderr
    assert "ERROR" in result.stderr
