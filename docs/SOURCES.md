# Проверка источников

Просмотрены README, деревья HEAD и GitHub Releases (у первых восьми релизов нет). Совместимость по типу файлов ориентировочная, запуск проверен только для выбранных весов в Linux CPU. Чужой код не переносился.

|Проект|Лицензия|Материалы и решение|
|---|---|---|
|[ParsaVictor](https://github.com/ParsaVictor/pcb-solder-defect-detection-yolo26/tree/0169131415e5d75d6949afa3ab9dc395c72b93ef)|MIT по заявлению автора для кода и весов, Ultralytics AGPL-3.0 или Enterprise|Python, best.pt YOLO26m, CPU. Девять классов из весов в README проекта. YOLO test отсутствует в Git, Roboflow требует ключа, у изображений отдельные лицензии. Выбран для SMT.|
|[axe-hat](https://github.com/axe-hat/pcb-aoi-inspection)|MIT|Python, синтетический YOLO train/val/test, missing, misaligned, bridge, wrong polarity. Нет готовых весов, генерация возможна на CPU.|
|[leiruoshan](https://github.com/leiruoshan/PCB-Resistor-Defect-Dataset)|не найдена|Описание, примеры, Baidu, боковое положение, переворот и отсутствие резистора, аугментации. Формат полного набора и split не проверены, кода и весов в дереве нет.|
|[furkanulger](https://github.com/furkanulger/solder-joint-dataset)|не найдена|Кропы SMD/IC, категории по папкам normal, excessive, insufficient, shifted, short. Читаются на CPU, нет боксов, явного split, кода и весов.|
|[lyh111222](https://github.com/lyh111222/PCB-Resistor-dataset)|не найдена|400 серых кропов и маски резисторов, demo, нет целевых классов дефектов и готового детектора.|
|[RolandWa](https://github.com/RolandWa/AOI)|GPL-3.0|Python, Windows, golden sample, OCR, выравнивание, yolov8n.pt. Не подтверждены специализированные классы и размеченный split, аппаратные зависимости.|
|[aryan-programmer](https://github.com/aryan-programmer/pcb-fault-detection/tree/6e1c728a02d3389718225856384fab9b132c3532)|не найдена|Код, YOLO11 PT/ONNX пригодны для CPU, дорожки и компоненты, внешние наборы YOLO. Использованы только три фото test_images без GT для демонстрации.|
|[UniPCB](https://github.com/ffxx76/UniPCB)|MIT репозитория|VLM benchmark, 14 задач, внешние данные, нет локальных весов детектора или подтверждённого YOLO split.|
|[HF collection](https://huggingface.co/collections/ParsaVictor/pcb-inspection-suite)|не проверена|HTTP 403 на прокси. Состав и совместимость не подтверждены.|
|[hshgogogo](https://github.com/hshgogogo/pcb-solder-defect-yolov8-experiment/tree/667136e70620f07f6da4e07bbcc5414d35004e26)|явная лицензия не обнаружена|Python YOLOv8, исходный pcb_solder train/val/test, полигоны good, exc_solder, spike, no_good, poor_solder. Только test двух сопоставимых категорий, чтение на CPU. Веса этого проекта не использованы.|

Без явного разрешения не распространять чужие фотографии, включая производные иллюстрации. Получение для локальной проверки отделено от исходников. Перед публикацией и коммерческим использованием проверить права на данные и условия Ultralytics.

Для второго эксперимента использованы фрагменты [furkanulger, версия 2fddbaf](https://github.com/furkanulger/solder-joint-dataset/tree/2fddbaf6105f442faf760ba78a8f951d2e22ca97). Для проверки регистрации использованы фотографии из [RolandWa, версия fbd7b74](https://github.com/RolandWa/AOI/tree/fbd7b74b121c2833dbaac10dae2ba439c216b885/working_code/test/AOI_log/DEBUG_IMAGES). Состояние исправности платы не верифицировано.

## Дополнительный поиск на этапе 2

Проверены GitHub README, деревья файлов, метаданные и доступные конфигурации. Поиск по описаниям и README включал tombstone, tombstoning, standing resistor, SMT, PCBA assembly defect и solder joint. Подъём вывода, наклон, разворот и установка на бок не объединялись с надгробием.

| Источник | Наличие данных и кода | Вывод для прототипа |
|---|---|---|
| [Duybatne](https://github.com/Duybatne/aoi-inspection-system/tree/6623416e12485517805172994517e1333d5c161c) | Код, notebook и YOLOv8 ONNX, один RGB кадр 640, без эталона и глубины. README заявляет MIT, метаданные ONNX указывают AGPL-3.0. | Интегрирован как Assembly, 12 267 681 байт. В файле 4 выхода, включая tombstone. В notebook есть синтетическая и реальная ветви. Точный состав обучения весов неизвестен. Срабатывание требует проверки. |
| [lovelypoet](https://github.com/lovelypoet/Uni-Graduate-Thesis-2026/tree/c38a8510afd4d16072d07ca1093788f30239ed71/dataset_v4) | MIT, 979 реальных ROI по описанию, HTML-разметчик/инструменты, 7 классов. В дереве и Releases не подтверждены пригодные веса TFLite, PT, ONNX или IR. | 138 test, 137 val скачаны отдельно. Анализировались метки папок, видимые корпуса и открытые площадки. Класс tombstone выделен автором отдельно от tilt, shift, rotate. Ракурс и фактическая высота не верифицированы. |
| [hugh-98](https://github.com/hugh-98/spotsDatasets/tree/fc202b7acf0731bab99358e26251cd56f4904df1) | 1157 JPEG разных масштабов, разметка VOC, без явной лицензии. | Взяты первые 60 пар 416×416 по дереву, 238 рамок spot. Метка точки пайки не удостоверяет дефект. |
| [Naveen232002](https://github.com/Naveen232002/Real-Time-AI-Based-Fault-Detection-in-PCB-Assembly/tree/7485a4baae9ff2d6a507b04e99d5f105f93c4d17) | Код и ONNX для STM32, float и int8. У float 6,3 МБ подтверждена CPU-загрузка, вход RGB 384, выход 9×24×24. Основа YOLOv8n AGPL, данные для исследований. | Карта тайлов с теми же классами, что у ParsaVictor, без надгробия. Отдельная сеть компонентов не классифицирует дефекты. Не включали в сравнение рамок. |
| [samarthsirsatt](https://github.com/samarthsirsatt/PCB_detection) | Описаны 12 классов с Tombstone и отдельным Liftup. Исходники и checkpoint nq30 RT-DETR около 66 МБ. Явное разрешение не подтверждено. | В статическом просмотре словаря PT найден Liftup, Tombstone не подтверждён. Google Drive 403. Веса не исполнялись. |
| [Mint1125](https://github.com/Mint1125/TUK_PCA) | Логи и AOI промышленной линии, 33 записи Tombstone, LICENSE в дереве. | Не найден готовый детектор по фото. Записи событий не считались изображениями. |
| [Merati22](https://github.com/Merati22/openAOI) | Код, LICENSE, YOLO PT. | Конфигурация содержит SolderSlopeDefect и SolderBridgingDefect, отдельного надгробия нет. |
| [ismh16](https://github.com/ismh16/PCBA-Dataset) | Код и PT, mainBoard.yaml перечисляет крепёж, вентилятор, царапины. | Не подтверждено соответствие целевым дефектам. |
| [Holly233](https://github.com/Holly233/vehicle-solder-joint-partly-dataset) | VOC и 687 JPG без подтверждённой лицензии. | Проверенное фото handian_132 показывает сварное соединение металла. Исключено. |
| [VisA](https://github.com/amazon-science/spot-diff) | Отдельная лицензия данных, разделение по PCB1–4, аномалии. | Архив S3 недоступен (403). Нет оснований использовать общую аномалию как надгробие. |

Повторно проверены leiruoshan (в дереве только описание и иллюстрации), UniPCB (нет подходящих весов), ParsaVictor (best.pt). Репозитории lyh111222 и furkanulger использованы дополнительно для отдельных тестов. Для остальных кандидатов затраты ОЗУ без запуска неизвестны. Лицензии на сторонние фото необходимо проверить до распространения. Код сторонних проектов не копировался.

При обращениях к Hugging Face, Roboflow Universe, Kaggle, Zenodo, Mendeley Data, Papers with Code и OpenAlex запросы отклонил сетевой прокси (403). По этим площадкам нельзя утверждать отсутствие готовых моделей. Новые загрузки V2 ограничены параметром download_limit_mb (2000 МБ на запуск). Весь архив VisA не запрашивался для скачивания.

## Этап 3

Фиксированные версии GitHub и пути перечислены в scripts/download_v3.py, перечни фотографий в scripts/native.txt и scripts/boards.txt. Условия публикации фотографий нужно проверить отдельно.

|Проект|Вход|Реальные данные|Веса|Родной test|Классы|Лицензия|CPU|Статус запуска|
|---|---|---|---|---|---|---|---|---|
|[ParsaVictor components](https://github.com/ParsaVictor/pcb-component-detection-yolo26)|Плата|6 samples|any_best.pt, fine_best.pt|[HF](https://huggingface.co/datasets/ParsaVictor/pcb-component-detection) 403|компонент, 13 типов|MIT код, Roboflow CC BY 4.0, Ultralytics AGPL|да|VERIFIED для локализации any на внешней разметке, fine EXPERIMENTAL|
|[ParsaVictor solder](https://github.com/ParsaVictor/pcb-solder-defect-detection-yolo26)|Пайка|чужие samples|best.pt|[HF](https://huggingface.co/ParsaVictor/pcb-solder-defect-detection-yolo26) 403|9, см. отчёт|MIT по автору, Ultralytics AGPL|да|запуск успешен, оценка BLOCKED|
|[Duybatne](https://github.com/Duybatne/aoi-inspection-system)|RGB 640|SMT v4|assembly.onnx|нет подтверждения|missing, bridge, misaligned, tombstone|конфликт MIT и AGPL|да|REJECTED как основной|
|[PCBInspect](https://huggingface.co/JcProg/PCBInspect-BodyDefect)|ROI предположительно|не проверены|не получены|не получен|не установлены|не установлена|не проверен|BLOCKED, 403|
|[NanoNets](https://github.com/LalitPradhan/NanoNetsPCBChecker)|Пара плат|JPEG, происхождение изменений не подтверждено|не нужны|XML 1 и 1.1|позиции, rotated|MIT код, фото неясно|да|EXPERIMENTAL, наш алгоритм|
|[namdayroi](https://github.com/namdayroi/detect-missing-component-pcb)|Плата|10 видов|использованы только данные|DATASET test|9 категорий YOLO|не установлена|да|оценка рамок|
|[VisA, примеры WorldOfQuiet](https://github.com/WorldOfQuiet/pcb-anomaly-inspector)|PCB1|3 кадра|не нужны|демо|normal, anomaly|VisA CC BY 4.0|да|EXPERIMENTAL, наш алгоритм|

VisA — Zou et al., SPot-the-Difference, ECCV 2022. [PCB-SAID, Mineo et al.](https://openaccess.thecvf.com/content/ICCV2025W/VISION%2725/papers/Mineo_PCB-SAID_A_Low-Cost_Camera-Based_Dataset_for_Few-Shot_SMD_Assembly_Inspection_ICCVW_2025_paper.pdf) — PDF вернул HTTP 403, получение изображений, прав и меток не подтверждено. UniPCB и RolandWa описаны выше.
