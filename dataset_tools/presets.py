from pathlib import Path

from dataset_tools.sources import SMT, VERSION, WANG, WANG_VERSION

MAPPING = {
    "missing": "missing_component",
    "tombstone": "tombstone",
    "shift": "shifted_component",
    "bridge": "solder_bridge",
    "ok": "normal",
    "tilt": "ambiguous",
    "rotate": "ambiguous",
}
INFO = {
    "wang": (WANG, WANG_VERSION, "CC BY 4.0"),
    "smt_v4": (SMT, VERSION, "MIT (репозиторий)"),
    "pcb_solder": (
        "hshgogogo/pcb-solder-defect-yolov8-experiment",
        "667136e70620f07f6da4e07bbcc5414d35004e26",
        "не установлена",
    ),
    "namdayroi": (
        "namdayroi/detect-missing-component-pcb",
        "a9f94e1ce78faabc55eb3762f1c073cae984e2e9",
        "не установлена",
    ),
    "nano": (
        "LalitPradhan/NanoNetsPCBChecker",
        "5788f4520454948a20ba3b6ea86f3fb9ccf30f5c",
        "MIT код, фото неизвестно",
    ),
    "visa": (
        "WorldOfQuiet/pcb-anomaly-inspector",
        "1830e577c6f64a0ef62977cb68cdbe38c4c61d86",
        "VisA CC BY 4.0",
    ),
    "parsa": (
        "ParsaVictor/pcb-component-detection-yolo26",
        "123768b1712fd37435f36d929b1c8748bc72e231",
        "Roboflow CC BY 4.0 по описанию",
    ),
    "spots": (
        "hugh-98/spotsDatasets",
        "fc202b7acf0731bab99358e26251cd56f4904df1",
        "не установлена",
    ),
    "furkan": (
        "furkanulger/solder-joint-dataset",
        "2fddbaf6105f442faf760ba78a8f951d2e22ca97",
        "не установлена",
    ),
    "resistor": ("lyh111222/PCB-Resistor-dataset", "", "не установлена"),
    "roland": (
        "RolandWa/AOI",
        "fbd7b74b121c2833dbaac10dae2ba439c216b885",
        "GPL-3.0 код",
    ),
}


def items():
    root = Path("datasets")
    for p in root.glob("dataset_v4/*/*/*.jpg"):
        yield p, "smt_v4", "component_roi", p.parts[-3], "class", None, None
    for p in (root / "images").glob("*.jpg"):
        yield (
            p,
            "pcb_solder",
            "solder_macro",
            "test",
            "yolo",
            root / "labels" / (p.stem + ".txt"),
            None,
        )
    for p in (root / "wang/images/val").glob("*"):
        yield (
            p,
            "wang",
            "full_board",
            "val",
            "yolo",
            root / "wang/labels/val" / (p.stem + ".txt"),
            None,
        )
    for p in (root / "boards/images").glob("*.jpg"):
        yield (
            p,
            "namdayroi",
            "full_board",
            "test",
            "yolo",
            root / "boards/labels" / (p.stem + ".txt"),
            "namdayroi-series",
        )
    for p in (root / "nano").glob("*.jpg"):
        yield (
            p,
            "nano",
            "reference_pairs",
            "test",
            "voc",
            p.with_suffix(".xml"),
            "nano-pair",
        )
    for p in (root / "visa").glob("*.jpg"):
        yield p, "visa", "reference_pairs", "test", "class", None, "visa-pcb1-demo"
    for p in (root / "v3").glob("*.jpg"):
        yield p, "parsa", "full_board", "demo", "none", None, None
    for p in (root / "416x416/JPEGImages").glob("*.jpg"):
        yield (
            p,
            "spots",
            "board_region",
            "review",
            "voc",
            root / "416x416/Annotations" / (p.stem + ".xml"),
            None,
        )
    for key in ["normal", "short", "shifted_component"]:
        for p in (root / key).glob("*"):
            if p.is_file():
                yield p, "furkan", "solder_macro", "review", "class", None, None
    for p in (root / "image").glob("*.jpg"):
        yield (
            p,
            "resistor",
            "component_roi",
            "review",
            "mask",
            root / "GT" / p.name,
            None,
        )
    for name in ["golden.jpg", "inspect.jpg"]:
        p = root / name
        if p.exists():
            yield p, "roland", "reference_pairs", "demo", "none", None, "roland-pair"
