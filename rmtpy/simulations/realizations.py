from hashlib import file_digest
from pathlib import Path


def physical_inputs(value):
    if isinstance(value, dict):
        is_ensemble = "seed" in value and "stream" in value
        return {
            key: physical_inputs(item)
            for key, item in value.items()
            if not (is_ensemble and key in {"seed", "stream"})
        }
    if isinstance(value, list):
        return [physical_inputs(item) for item in value]
    return value


def payload_hash(path: Path) -> str:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing or invalid payload {path.name}")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()
