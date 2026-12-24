# Каталог источников SMT AOI

Числа относятся к локальному пилоту. Пустое поле в CSV означает, что показатель не проверен. Ноль объектов у классификации означает отсутствие координатной разметки.

| Источник | Доступ | Изображения / объекты | Решение |
|---|---|---:|---|
| [spots](https://github.com/hugh-98/spotsDatasets) | локальный пилот | 60 / 238 | Метки spot, дефектность не подтверждена. |
| [namdayroi](https://github.com/namdayroi/detect-missing-component-pcb) | локальный пилот | 10 / 512 | Сходные виды платы, координаты, для локализации. |
| [smt_v4](https://github.com/lovelypoet/Uni-Graduate-Thesis-2026) | локальный пилот | 359 / 0 | Официальные split, пилот 84 train, ROI без координат. tilt и rotate неоднозначны. |
| [roland](https://github.com/RolandWa/AOI) | локальный пилот | 2 / 0 | Пара без GT, демонстрация регистрации. |
| [resistor](https://github.com/lyh111222/PCB-Resistor-dataset) | локальный пилот | 60 / 0 | Маски корпуса, не подтверждают аномалию. |
| [pcb_solder](https://github.com/hshgogogo/pcb-solder-defect-yolov8-experiment) | локальный пилот | 80 / 80 | Полигональная разметка, только сопоставимые макроклассы избытка и недостатка. |
| [nano](https://github.com/LalitPradhan/NanoNetsPCBChecker) | локальный пилот | 2 / 119 | XML ожидаемых позиций и поворотов, использован для reference comparison. |
| [furkan](https://github.com/furkanulger/solder-joint-dataset) | локальный пилот | 160 / 0 | Съёмка отдельных соединений. Сохранены исходные метки без переноса на целевые дефекты. |
| [parsa](https://github.com/ParsaVictor/pcb-component-detection-yolo26) | локальный пилот | 6 / 0 | Шесть авторских кадров без GT. HF разметка недоступна. |
| [visa](https://github.com/WorldOfQuiet/pcb-anomaly-inspector) | локальный пилот | 3 / 0 | Три PCB1 из примеров, двоичные метки, контрольные пары. |
| [wang](https://github.com/wangshnegqi/pcb-component-detection-dataset-yolo) | локальный пилот | 13 / 196 | 13 из 13 официального val. По описанию 117 train. Типы компонентов сохранены как исходные классы. |
| [PCB-SAID](https://openaccess.thecvf.com/content/ICCV2025W/VISION%2725/papers/Mineo_PCB-SAID_A_Low-Cost_Camera-Based_Dataset_for_Few-Shot_SMD_Assembly_Inspection_ICCVW_2025_paper.pdf) | PDF 403, Crossref недоступен | — | выдачу файлов не подтвердили |
| [UniPCB](https://github.com/ffxx76/UniPCB) | GitHub доступен | — | VLM benchmark, локальные пары и подходящие метки не подтверждены |
| [VisA PCB2–PCB4](https://github.com/amazon-science/spot-diff) | репозиторий доступен | — | полный архив не загружен, проверены отдельные PCB1 из WorldOfQuiet |
| [ParsaVictor solder](https://github.com/ParsaVictor/pcb-solder-defect-detection-yolo26) | GitHub доступен, HF 403 | — | нет оригинального размеченного test |
| [solder-joint ZIP](https://github.com/zhouyongbing125-rgb/PCB-solder-joint-dataset) | GitHub, 2 ZIP | — | 50 кадров по описанию, лицензия и применимость классов неизвестны, не загружен |
| [ASL-YOLO](https://github.com/Lssppssl/Dataset-and-key-code-for-PCB-soldering-defect-detection-based-on-ASL-YOLO) | GitHub, только README | — | подходящий локальный split не найден |
| [PCBSPDefect](https://github.com/cairs-project-5/PCBSPDefect) | GitHub, только README | — | направление пайки при малом объёме данных, изображения в дереве отсутствуют |
| [PCB Inspector TCC](https://github.com/jvpvargas/PCB_Inspector_TCC) | GitHub, два эталона и ROI | — | нет размеченных пар с дефектами |
| [Synthetic PCB SMT](https://github.com/studioozk/aoi-synthetic-defect-pcb-smt) | GitHub, README и contact sheet | — | синтетика, вне основной оценки |
| [DeepPCB](https://github.com/tangsanli5201/DeepPCB) | GitHub, аннотации и пары | — | голые PCB и дефекты проводников, отклонён |

Запросы GitHub включали PCB solder dataset, PCB component detection dataset, PCB SMT inspection, PCB golden board comparison и DeepPCB dataset. Поиск по SMT assembly defect dataset вернул пустой результат. Запросы Kaggle, Roboflow Universe, Hugging Face, Zenodo, Mendeley Data, Figshare и Crossref возвратили HTTP 403 через прокси. Отсутствие данных на этих платформах из этого не следует.

В предоставленных вложениях и подключённой папке не обнаружено снимков внутренней производственной линии. Доступны публичные исходники и материалы прошлых экспериментов.
