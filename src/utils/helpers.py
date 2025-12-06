from pathlib import Path

def ensure_dir(path):
    """
    Create a directory if it does not exist.
    """
    p = Path(path)
    if not p.exists():
        p.mkdir(parents=True, exist_ok=True)