"""Small pinned pilot from the official SMT v4 train split."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.download_assets import fetch

SMT = "lovelypoet/Uni-Graduate-Thesis-2026"
VERSION = "c38a8510afd4d16072d07ca1093788f30239ed71"
WANG = "wangshnegqi/pcb-component-detection-dataset-yolo"
WANG_VERSION = "0d7ae7310fa607389779b6132285336ad73e96e1"
TRAIN = Path(__file__).with_name("train.txt")


def download():
    def get(path):
        fetch(f"{SMT}/{VERSION}/{path}", f"datasets/{path}")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, TRAIN.read_text().splitlines()))

        def get_external(path):
            dest = Path("datasets/wang") / path.removeprefix("dataset/")
            # The pinned Git tree records a zero-byte annotation for this frame.
            if dest.name == "IMG_20260529_164428.txt":
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.touch(exist_ok=True)
                return
            fetch(f"{WANG}/{WANG_VERSION}/{path}", dest)

        list(
            pool.map(
                get_external, TRAIN.with_name("wang_val.txt").read_text().splitlines()
            )
        )


if __name__ == "__main__":
    download()
