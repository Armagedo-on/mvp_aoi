import sys
from pathlib import Path
from subprocess import run

from scripts.download_assets import fetch

if __name__ == "__main__":
    for role, stamp in [("golden", "190228"), ("inspect", "190622")]:
        fetch(
            f"RolandWa/AOI/fbd7b74b121c2833dbaac10dae2ba439c216b885/working_code/test/AOI_log/DEBUG_IMAGES/AOI_{role}_20260105_{stamp}.jpg",
            f"datasets/{role}.jpg",
        )
    args = (
        []
        if Path("profiles/roland.png").exists()
        else ["--golden", "datasets/golden.jpg"]
    )
    run(
        [
            sys.executable,
            "-m",
            "scripts.reference",
            "roland",
            "datasets/inspect.jpg",
            *args,
        ],
        check=True,
    )
