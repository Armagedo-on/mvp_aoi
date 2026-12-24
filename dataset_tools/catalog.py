"""Generate the local inventory catalog with the recorded source review."""

import csv
from collections import Counter
from pathlib import Path

from dataset_tools.inventory import OUT, load
from dataset_tools.presets import INFO

DOCS = Path("docs")
REVIEW = [
    (
        "PCB-SAID",
        "Mineo et al.",
        "https://openaccess.thecvf.com/content/ICCV2025W/VISION%2725/papers/Mineo_PCB-SAID_A_Low-Cost_Camera-Based_Dataset_for_Few-Shot_SMD_Assembly_Inspection_ICCVW_2025_paper.pdf",
        "2025",
        "PDF 403, Crossref недоступен",
        "выдачу файлов не подтвердили",
    ),
    (
        "UniPCB",
        "ffxx76",
        "https://github.com/ffxx76/UniPCB",
        "HEAD",
        "GitHub доступен",
        "VLM benchmark, локальные пары и подходящие метки не подтверждены",
    ),
    (
        "VisA PCB2–PCB4",
        "Amazon Science",
        "https://github.com/amazon-science/spot-diff",
        "ECCV 2022",
        "репозиторий доступен",
        "полный архив не загружен, проверены отдельные PCB1 из WorldOfQuiet",
    ),
    (
        "ParsaVictor solder",
        "ParsaVictor",
        "https://github.com/ParsaVictor/pcb-solder-defect-detection-yolo26",
        "0169131",
        "GitHub доступен, HF 403",
        "нет оригинального размеченного test",
    ),
    (
        "solder-joint ZIP",
        "zhouyongbing125-rgb",
        "https://github.com/zhouyongbing125-rgb/PCB-solder-joint-dataset",
        "202a903",
        "GitHub, 2 ZIP",
        "50 кадров по описанию, лицензия и применимость классов неизвестны, не загружен",
    ),
    (
        "ASL-YOLO",
        "Lssppssl",
        "https://github.com/Lssppssl/Dataset-and-key-code-for-PCB-soldering-defect-detection-based-on-ASL-YOLO",
        "59b113b",
        "GitHub, только README",
        "подходящий локальный split не найден",
    ),
    (
        "PCBSPDefect",
        "cairs-project-5",
        "https://github.com/cairs-project-5/PCBSPDefect",
        "eec9b06",
        "GitHub, только README",
        "направление пайки при малом объёме данных, изображения в дереве отсутствуют",
    ),
    (
        "PCB Inspector TCC",
        "jvpvargas",
        "https://github.com/jvpvargas/PCB_Inspector_TCC",
        "172d281",
        "GitHub, два эталона и ROI",
        "нет размеченных пар с дефектами",
    ),
    (
        "Synthetic PCB SMT",
        "studioozk",
        "https://github.com/studioozk/aoi-synthetic-defect-pcb-smt",
        "26e91aa",
        "GitHub, README и contact sheet",
        "синтетика, вне основной оценки",
    ),
    (
        "DeepPCB",
        "tangsanli5201",
        "https://github.com/tangsanli5201/DeepPCB",
        "08e98c4",
        "GitHub, аннотации и пары",
        "голые PCB и дефекты проводников, отклонён",
    ),
]
NOTES = {
    "smt_v4": "Официальные split, пилот 84 train, ROI без координат. tilt и rotate неоднозначны.",
    "pcb_solder": "Полигональная разметка, только сопоставимые макроклассы избытка и недостатка.",
    "namdayroi": "Сходные виды платы, координаты, для локализации.",
    "wang": "13 из 13 официального val. По описанию 117 train. Типы компонентов сохранены как исходные классы.",
    "nano": "XML ожидаемых позиций и поворотов, использован для reference comparison.",
    "spots": "Метки spot, дефектность не подтверждена.",
    "resistor": "Маски корпуса, не подтверждают аномалию.",
    "furkan": "Съёмка отдельных соединений. Сохранены исходные метки без переноса на целевые дефекты.",
    "parsa": "Шесть авторских кадров без GT. HF разметка недоступна.",
    "visa": "Три PCB1 из примеров, двоичные метки, контрольные пары.",
    "roland": "Пара без GT, демонстрация регистрации.",
}


def run():
    data = load(OUT / "inventory.json")
    rows = []
    for source, count in Counter(r["source_dataset"] for r in data).items():
        frames = [r for r in data if r["source_dataset"] == source]
        repo, version, license = INFO[source]
        labels = set()
        unified = set()
        for r in frames:
            for field, items in [
                ("original_class", labels),
                ("unified_class", unified),
            ]:
                x = r[field]
                items.update(x if isinstance(x, list) else [x] if x is not None else [])
        wh = [f"{r['width']}×{r['height']}" for r in frames]
        rows.append(
            {
                "name": source,
                "author": repo.split("/")[0],
                "url": "https://github.com/" + repo,
                "version": version,
                "license": license,
                "access": "локальный пилот",
                "images": count,
                "objects": sum(len(r["objects"]) for r in frames),
                "classes": len(labels),
                "resolution": "; ".join(k for k, _ in Counter(wh).most_common(4)),
                "annotation": "/".join(sorted({r["annotation_type"] for r in frames})),
                "domain": frames[0]["domain"],
                "origin": "фотографии, производственный статус не подтверждён",
                "normal": sum(r["unified_class"] == "normal" for r in frames),
                "mapping": ", ".join(sorted(unified)),
                "decision": NOTES[source],
            }
        )
    for name, author, url, version, access, decision in REVIEW:
        rows.append(
            dict.fromkeys(rows[0], "")
            | {
                "name": name,
                "author": author,
                "url": url,
                "version": version,
                "access": access,
                "decision": decision,
            }
        )
    with (DOCS / "DATASET_CATALOG.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Каталог источников SMT AOI",
        "",
        "Числа относятся к локальному пилоту. Пустое поле в CSV означает, что показатель не проверен. Ноль объектов у классификации означает отсутствие координатной разметки.",
        "",
        "| Источник | Доступ | Изображения / объекты | Решение |",
        "|---|---|---:|---|",
    ]
    for r in rows:
        counts = f"{r['images']} / {r['objects']}" if r["images"] != "" else "—"
        lines.append(
            f"| [{r['name']}]({r['url']}) | {r['access']} | {counts} | {r['decision']} |"
        )
    lines += [
        "",
        "Запросы GitHub включали PCB solder dataset, PCB component detection dataset, PCB SMT inspection, PCB golden board comparison и DeepPCB dataset. Поиск по SMT assembly defect dataset вернул пустой результат. Запросы Kaggle, Roboflow Universe, Hugging Face, Zenodo, Mendeley Data, Figshare и Crossref возвратили HTTP 403 через прокси. Отсутствие данных на этих платформах из этого не следует.",
        "",
        "В предоставленных вложениях и подключённой папке не обнаружено снимков внутренней производственной линии. Доступны публичные исходники и материалы прошлых экспериментов.",
    ]
    (DOCS / "DATASET_CATALOG.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()
