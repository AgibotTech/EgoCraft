"""Keep RoboCasa's adjacent temporary XML writes off a read-only asset mount."""

import functools
import hashlib
import json
from pathlib import Path


def writable_mjcf_path(source: str, cache: Path) -> str:
    """Copy only the requested XML; link its unchanged neighboring assets."""
    source = Path(source).resolve(strict=True)
    key = hashlib.sha256(str(source.parent).encode()).hexdigest()[:24]
    destination = cache / key
    destination.mkdir(parents=True, exist_ok=True)
    for neighbor in source.parent.iterdir():
        if neighbor.name == source.name:
            continue
        link = destination / neighbor.name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(neighbor, target_is_directory=neighbor.is_dir())
        # Other XMLs from this directory may already have their own copied version.
        elif (not link.is_symlink() or link.readlink() != neighbor) and not (
            link.is_file() and neighbor.is_file() and link.read_bytes() == neighbor.read_bytes()
        ):
            raise ValueError(f"Conflicting simulation asset: {link}")
    target = destination / source.name
    content = source.read_bytes()
    if target.is_symlink():
        if target.resolve() != source:
            raise ValueError(f"Conflicting simulation XML link: {target}")
        target.unlink()
    if target.exists() and target.read_bytes() != content:
        raise ValueError(f"Conflicting simulation XML: {target}")
    target.write_bytes(content)
    (destination / (source.name + ".receipt.json")).write_text(
        json.dumps(
            {
                "source": str(source),
                "copy": str(target),
                "sha256": hashlib.sha256(content).hexdigest(),
                "neighboring_assets": "unchanged symlinks",
                "physics_changes": False,
            },
            indent=2,
        )
        + "\n"
    )
    return str(target)


def enable_writable_assets(cache: Path) -> None:
    """Redirect only MJCFObject's XML location in this client process."""
    from robocasa.models.objects.objects import MJCFObject

    original = MJCFObject.__init__

    @functools.wraps(original)
    def initialize(self, name, mjcf_path, *args, **kwargs):
        return original(self, name, writable_mjcf_path(mjcf_path, cache), *args, **kwargs)

    MJCFObject.__init__ = initialize
