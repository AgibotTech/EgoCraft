"""Relocate read-only frozen views across /mnt and /mnt/public mount aliases."""

import argparse
import hashlib
import json
from pathlib import Path


def prepare(source: Path, destination: Path) -> dict:
    resolved = []
    for entry in sorted(source.rglob("*")):
        if entry.is_dir():
            continue
        target = entry.resolve()
        if not target.exists() and str(target).startswith("/mnt/zhonglinqing/"):
            target = Path(str(target).replace("/mnt/zhonglinqing/", "/mnt/public/zhonglinqing/", 1))
        if not target.exists():
            raise FileNotFoundError(f"Unresolved frozen source file: {entry} -> {target}")
        resolved.append((entry.relative_to(source), target))
    signature = source / "meta/forge_robocasa365_source.json"
    original = json.loads(signature.read_text())
    for name, target in resolved:
        link = destination / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            if link.readlink() != target:
                raise RuntimeError(f"Existing link differs: {link}")
        elif link.exists():
            raise FileExistsError(link)
        else:
            link.symlink_to(target, target_is_directory=target.is_dir())
    return {
        "source": str(source),
        "destination": str(destination),
        "linked_files": len(resolved),
        "episodes": original["episodes"],
        "frames": original["frames"],
        "signature_sha256": hashlib.sha256(signature.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    receipts = [
        prepare(args.source / name, args.destination / name)
        for name in ("robocasa365-pretrain-atomic", "robocasa365-pretrain-composite")
    ]
    (args.destination / "relocation_receipt.json").write_text(json.dumps(receipts, indent=2) + "\n")
    print(json.dumps(receipts, indent=2))
