import logging
from pathlib import Path


LOG_DIR = Path(__file__).resolve().parents[2] / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


# Messages go to the log file AND to the console. On a hosting service only the console is shown
# in the dashboard, so without it our own error messages would never be seen.
logging.basicConfig(
    handlers=[
        logging.FileHandler(str(LOG_DIR / "rag_logs.log")),
        logging.StreamHandler(),
    ],
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(message)s"
    )
)


logger = logging.getLogger(__name__)
