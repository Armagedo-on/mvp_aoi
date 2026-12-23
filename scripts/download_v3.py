from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.download_assets import fetch

COMP = "ParsaVictor/pcb-component-detection-yolo26/123768b1712fd37435f36d929b1c8748bc72e231/"
SOLDER = "ParsaVictor/pcb-solder-defect-detection-yolo26/0169131415e5d75d6949afa3ab9dc395c72b93ef/"
ANY = "1065cdb4a32d65799b6308dc267ec9c66a1a0d261293738417bff316697725ec"
FINE = "79a0f399c2fb33a89c8036f1ebc52a6fa2f1785c520cae53f6dccd8548661208"


def files(name):
    return Path(__file__).with_name(name + ".txt").read_text().splitlines()


def get():
    jobs = [
        (COMP + "weights/" + key + "_best.pt", "models/" + key + "_best.pt", digest)
        for key, digest in [("any", ANY), ("fine", FINE)]
    ]
    jobs += [(COMP + "data/samples/" + f, "datasets/v3/" + f) for f in files("native")]
    jobs += [
        (
            "LalitPradhan/NanoNetsPCBChecker/5788f4520454948a20ba3b6ea86f3fb9ccf30f5c/DLAssignment/DLAssignment/"
            + f,
            "datasets/nano/" + f,
        )
        for f in ["1.jpg", "1.1.jpg", "1.xml", "1.1.xml"]
    ]
    jobs += [
        (
            "WorldOfQuiet/pcb-anomaly-inspector/1830e577c6f64a0ef62977cb68cdbe38c4c61d86/examples/images/"
            + f,
            "datasets/visa/" + f,
        )
        for f in ["normal.jpg", "anomaly.jpg", "false-alarm.jpg"]
    ]
    jobs.append((SOLDER + "weights/thresholds.json", "models/thresholds.json"))
    for role, stamp in [("golden", "190228"), ("inspect", "190622")]:
        jobs.append(
            (
                f"RolandWa/AOI/fbd7b74b121c2833dbaac10dae2ba439c216b885/working_code/test/AOI_log/DEBUG_IMAGES/AOI_{role}_20260105_{stamp}.jpg",
                f"datasets/{role}.jpg",
            )
        )
    for f in files("boards"):
        for part in ["images/" + f, "labels/" + f.replace(".jpg", ".txt")]:
            jobs.append(
                (
                    "namdayroi/detect-missing-component-pcb/a9f94e1ce78faabc55eb3762f1c073cae984e2e9/DATASET%20test/"
                    + part,
                    "datasets/boards/" + part,
                )
            )
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda job: fetch(*job), jobs))


if __name__ == "__main__":
    get()
