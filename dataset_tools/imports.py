"""Optional explicit schema for local sources, with portable paths."""

import hashlib
from pathlib import Path

import yaml


def read_spec(spec_path, existing):
    from dataset_tools.presets import INFO

    cfg = yaml.safe_load(Path(spec_path).read_text(encoding="utf8"))
    source = cfg["source"]
    if source in existing:
        raise ValueError(f"Source already defined: {source}")
    INFO[source] = (
        cfg["repository"],
        str(cfg.get("version", "")),
        cfg.get("license", "unknown"),
    )
    rows = []
    for item in cfg["files"]:
        path = Path(item["image"])
        path.relative_to("datasets")
        board = item.get("board_id")
        split = item.get("split")
        if split is None:
            group = board or path.as_posix()
            bucket = (
                int(hashlib.sha256(f"42:{source}:{group}".encode()).hexdigest()[:8], 16)
                % 100
            )
            split = "train" if bucket < 70 else "val" if bucket < 85 else "test"
        if split not in {"train", "val", "test", "review", "demo"}:
            raise ValueError(f"Unknown split {split}")
        rows.append(
            (
                path,
                source,
                cfg["domain"],
                split,
                cfg["format"],
                Path(item["annotation"]) if "annotation" in item else None,
                board,
            )
        )
    return rows, cfg.get("mapping", {})
