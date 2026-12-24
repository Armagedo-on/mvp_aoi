# SMT-AOI-MVP • этап 3

**На Windows 10 с 8 ГБ ОЗУ** распакуйте ZIP в новую папку. Все команды выполняются из неё. Codex на компьютере для запуска не требуется.

1. Дважды щёлкните **check_pc.cmd**. Или выполните `py -3.10 check_pc.py`. Для этого шага достаточно стандартной библиотеки. До установки предупреждения о недостающих пакетах и моделях ожидаемы. Результат в pc_check.json содержит путь к Python и перечень пакетов, проверьте его перед передачей другим людям.
2. Установите [Python 3.12 x64 для Windows](https://www.python.org/downloads/release/python-31210/) с Python Launcher рядом с 3.10. Проверьте `py -0p`. Оставьте существующую версию установленной. Закреплённые версии NumPy, PyTorch и ONNX Runtime требуют минимум 3.11. Проверялся Python 3.12 на Linux.
3. После ознакомления с [источниками и лицензиями](docs/SOURCES.md) запустите **setup_windows.cmd**. Потребуется интернет. Скрипт создаёт .venv, устанавливает пакеты CPU, скачивает наборы и четыре модели, проверяет версии, DLL и контрольные суммы. Если .venv уже создана с другим Python, распакуйте проект в новую папку. Альтернатива — setup.ps1.
4. Запустите **run_windows.cmd**. Для повторной диагностики check_pc.cmd сам выберет .venv. При ошибках импорта проверьте наличие библиотек Microsoft Visual C++ Redistributable x64.

## Работа с целой платой

В первой вкладке выберите режим, нажмите «Загрузить пример» и «Запустить». Для своего снимка нажмите «Плата». Колесо меняет масштаб, строка показывает ROI, двойной щелчок увеличивает позицию. Локализация ищет корпуса. Инспекция показывает предполагаемый тип корпуса и оценку fine. NOT INSPECTED означает, что исправность не установлена.

В режиме сравнения выберите плату, затем эталон той же ревизии и стороны в сходном ракурсе. При наличии загрузите XML Pascal VOC с рамками эталона после выбора эталона. Без XML сравнивается весь кадр. Справа переключаются слои. Координаты относятся к эталону. REVIEW REQUIRED требует проверки оператором. NO SIGNAL не разрешает выпуск изделия.

[Отчёт V3](docs/REPORT_DRAFT_RU_V3.md) · [Результаты](outputs/v3) · [Источники](docs/SOURCES.md)

## Повтор экспериментов V3

Сохраните копию outputs/v3 перед повтором. Из корня в cmd после установки выполните команды по очереди. Для одного локального замера достаточно первой команды и python -m scripts.benchmark_v3 с сохранёнными настройками. Можно передать путь к фото в кавычках. Закройте GUI перед замером. Результат в outputs/v3/benchmark.json, оценки ROI в research.csv. Каскад предназначен только для исследования. Для пика процесса GUI используйте показатель внизу панели после запуска в новом окне.

~~~bat
call .venv\Scripts\activate.bat
python -m scripts.original_v3
python -m scripts.solder_v3
python -m scripts.locate_v3
python -m scripts.locate_v3 --fine
python -m scripts.threshold_v3
python -m scripts.cascade_v3
python -m scripts.pairs_v3
python -m scripts.benchmark_v3
python -m scripts.figures_v3
python -m unittest discover -s tests -v
~~~

original_v3 скачивает и выполняет два авторских скрипта после проверки SHA-256. Снимки интерфейса создаёт python main.py --screenshot с необязательным --types или --reference. Для пересборки Word нужны Pandoc, requirements-dev.txt и python -m scripts.word_v3. После собственных прогонов обновите текстовые выводы вручную.

## Историческая демонстрация

5. Для демонстрации V2 на второй вкладке выберите Assembly, включите Tombstone, в списке SMT v4 оставьте tombstone, нажмите «Следующее», затем «Запустить инспекцию». Фильтр tombstone оставит только этот класс. Слабые кандидаты видны от 0,10, совпадение с меткой определяется при 0,25. У первой фотографии возможен FN при наличии слабых рамок. Двойной щелчок по строке таблицы увеличивает область. Фильтр меняет только вид, экспортируются все рамки. Без GT не присваиваются TP и FP.
6. Выбор Both запускает сначала YOLO26m, затем Assembly. Флажок Tombstone отдельно разрешает класс надгробия. При YOLO26m с флажком вторая сеть добавляет только этот класс. Assembly всегда использует 640. Сигнал надгробия требует ручной проверки, другой дефект может одновременно вызвать общий FAIL. При отключении модели её объект освобождается перед следующим запуском. В настройках low_memory включены batch 1, CPU, workers 0, потоковая обработка, без кеша изображений. Избегайте одновременного запуска экспериментов на ноутбуке. Очень большие фотографии и множество рамок требуют дополнительной памяти.

## Воспроизведение V2

Вместо python на Windows используйте .\.venv\Scripts\python.exe. Результаты записываются в outputs/experiments_v2. Чтобы сохранить исходные измерения перед повтором, скопируйте эту папку в другое место. Исходные материалы первого этапа остаются отдельно.

```sh
python check_pc.py
python -m scripts.download_assets
python -m scripts.download_v2
python -m scripts.audit
python -m scripts.study
python -m scripts.roi
python -m scripts.roi Assembly
python -m scripts.roi YOLO26m
python -m scripts.figures_v2
python -m scripts.summary_v2
python -m scripts.inspect_v2 --model Both --tomb datasets/mostly-ok.png
python main.py --screenshot --roi
python main.py --screenshot
python -m unittest discover -s tests -v
```

[Отчёт второго этапа](docs/REPORT_DRAFT_RU_V2.md) · [Word](docs/REPORT_DRAFT_RU_V2.docx) · [Сводка](outputs/experiments_v2/experiments_summary.csv). Для пересборки Word установите Pandoc и requirements-dev.txt, затем выполните python -m scripts.word_v2. Текст отчёта описывает сохранённые серверные прогоны, при повторных измерениях перепроверьте числа.

## Архив инструкций первого этапа

Локальный прототип поиска подозрительных участков после оплавления. Для исследования и ручной перепроверки. **На 80 макроснимках пропущены все целевые объекты. Автоматический допуск плат исключён.**

## Установка на Windows 10 x64

Установите [Python 3.12 x64](https://www.python.org/downloads/windows/) с Python Launcher. В PowerShell из корня проекта выполните команды ниже. Сначала ознакомьтесь с [условиями источников](docs/SOURCES.md). Нужен доступ к PyPI, download.pytorch.org и raw.githubusercontent.com. Только доверенные веса PT, проверяется SHA-256.

```powershell
.\setup.ps1
.\run.ps1
```

Если выполнение PS1 недоступно, выполните по отдельности, без изменения политик Windows. На Linux замените py -3.12 на python3.12 и .\.venv\Scripts\python.exe на .venv/bin/python.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.check_environment
.\.venv\Scripts\python.exe -m scripts.download_assets
.\.venv\Scripts\python.exe -m scripts.download_v2
.\.venv\Scripts\python.exe main.py
```

Откройте datasets/mostly-ok.png, запустите инспекцию, увеличьте интересующую область колесом. Кнопка сохранения пишет PNG, JSON и CSV с общим именем, используйте новое имя. Параметры применяются при следующем запуске. Первый вызов включает загрузку весов до включения таймера инспекции. Размер входа кратен 32. Перед уменьшением снимка проверьте видимость мелких элементов.

## Воспроизведение из корня

Здесь python означает интерпретатор .venv. Последовательность важна для построения графиков. Повторный запуск заменяет одноимённые результаты. crops отдельно получает фрагменты с GitHub.

```sh
python -m scripts.inspect_image datasets/mostly-ok.png datasets/missing.PNG --size 640 --conf 0.25 --iou 0.5
python -m scripts.evaluate
python -m scripts.crops
python -m scripts.benchmark
python -m scripts.generate_report_assets
python main.py --screenshot
python -m unittest discover -s tests -v
```

main.py содержит GUI и QThread, aoi.py — обработку, решения и экспорт, config.json — пороги, scripts/ — команды, tests/ — проверки. models/ и datasets/ загружаются отдельно. В outputs/ находятся predictions (CLI), metrics (JSON и CSV), plots, comparisons (слева GT), crops и screenshots. См. [отчёт](docs/REPORT_DRAFT_RU.md).

## Классы и решения

Индексы весов 0–8 по порядку — insufficient_solder, excess_solder, solder_bridge, solder_void, missing_component, shifted_component, burn, physical_damage, oxidation. Целевые ID 0, 3, 5 соответствуют индексам весов 4, 5, 2. Нет tombstone, skewed_component, flipped_component. Наличие выхода не доказывает его качество.

FAIL при хотя бы одной рамке от conf включительно, REVIEW REQUIRED при наличии только слабых кандидатов (от 0,10 до conf), NO DEFECTS DETECTED при пустом списке, ERROR при ошибке GUI. Если conf ниже 0,10, показываются все рамки от conf. Балл модели не является измеренной точностью. Координаты xyxy в пикселях исходного снимка. YOLO26 работает end-to-end, поэтому встроенный параметр IoU может не влиять на одиночный проход.

## Сравнение и большие платы

```sh
python -m scripts.inspect_image datasets/mostly-ok.png --tile 800 --size 640
python -m scripts.reference_demo
python -m scripts.reference board_v1 sample.jpg --golden known_good.jpg
python -m scripts.reference board_v1 next.jpg
```

Первая команда перезапишет одноимённый результат CLI. Фрагменты 800 px с перекрытием не менее 20% приводятся к входу сети, координаты возвращаются на общий кадр, затем NMS по классам с порогом --iou. Обычный проход уменьшает ширину 1065 px до примерно 496 при высоте 1373, фрагмент сохраняет 80% линейного размера. Для детали 10 px это около 5 против 8 px. Края фрагментов могут дать дубли. Прирост качества не доказан.

reference_demo скачивает пару RolandWa. В последних двух командах укажите собственные файлы. Профиль хранит эталон в profiles/, его повторная запись запрещена. ORB и RANSAC проверяют совпадения, охват и перекрытие. При плохом выравнивании формируется JSON без нового PNG. После сглаживания сравниваются яркости с порогом 50, затем замыкание и фильтрация площади. Любое существенное отличие даёт visual_anomaly и REVIEW REQUIRED. Смотрите outputs/reference/. Обе дополнительные функции доступны через CLI.

## Подготовка данных и аугментация

Модуль dataset_tools выполняет инвентаризацию, унификацию, аудит, экспорт, аугментацию train и тест устойчивости готового локализатора. Для новой установки после setup_windows.cmd запустите python -m dataset_tools download в окружении проекта. [Воспроизводимые команды](docs/DATASET_WORKFLOW.md) · [Каталог данных](docs/DATASET_CATALOG.md) · [Общий отчёт](docs/PRACTICE_REPORT_RU.md)
