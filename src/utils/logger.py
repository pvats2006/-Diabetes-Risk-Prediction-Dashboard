import logging
from pathlib import Path
from .helpers import ensure_dir
from src.config.settings import LOGS_DIR

def get_logger(name: str) -> logging.Logger:
    """
    Return a logger that logs to both console and file.
    """
    ensure_dir(LOGS_DIR)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # avoid duplicate handlers

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    ch.setLevel(logging.INFO)
    logger.addHandler(ch)

    # File handler
    fh_path = Path(LOGS_DIR) / f"{name}.log"
    fh = logging.FileHandler(fh_path)
    fh.setFormatter(formatter)
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

    return logger