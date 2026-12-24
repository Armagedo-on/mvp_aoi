# Воспроизведение на CPU

Установите зависимости проекта через setup_windows.cmd в Python 3.12 x64. Откройте cmd в каталоге проекта. На Linux активируйте то же окружение командой source .venv/bin/activate.

~~~bat
call .venv\Scripts\activate.bat
python -m dataset_tools download
python -m dataset_tools unify
python -m dataset_tools.catalog
python -m dataset_tools augment --profile geometry
python -m dataset_tools augment --profile lighting
python -m dataset_tools augment --profile camera
python -m dataset_tools augment --profile combined
python -m dataset_tools augment --profile combined --count 3
python -m dataset_tools augment --profile combined --count 5
python -m dataset_tools augment --profile combined --count 2 --minority
python -m dataset_tools export --format yolo --augmented combined_3
python -m dataset_tools export --format coco
python -m dataset_tools evaluate
python -m dataset_tools robustness-test --limit 4
python -m dataset_tools statistics
python -m dataset_tools galleries
~~~

Для первичной загрузки материалов V1–V3 на Linux выполните scripts.download_assets, scripts.download_v2 и scripts.download_v3 через python -m. В Windows это делает setup_windows.cmd. Загрузчик dataset_tools скачивает только недостающие файлы закреплённого пилота и wang val. Обработка последовательная, --limit ограничивает число входов. Повтор с неизменной конфигурацией сохраняет идентификаторы и переиспользует готовые файлы. Лимит max_disk_mib в YAML относится к обычной аугментации. Тест устойчивости с четырьмя платами занимает около 633 МиБ на диске из-за PNG полного разрешения. Экспорт создаёт отдельные копии. При смене входного состава используйте свежий каталог data_prepared, чтобы старые файлы не остались в папках классов. Манифест всегда описывает текущий прогон.

Команды inventory, validate, split и unify выполняют один проход с проверкой файлов, сохранением официальных split и аудитом дубликатов. Внешний импорт работает через unify --spec source.yaml. Изображения должны лежать в datasets. В CSV используются колонки image,class,xmin,ymin,xmax,ymax и координаты в пикселях. В COCO поддерживаются прямоугольники и полигональная сегментация. RLE преобразуйте в отдельный растр до импорта. Для масок используйте format: mask. Указывайте board_id, когда связь подтверждена. Если внешний файл не содержит split, разделение идёт по детерминированному хешу группы с ожидаемыми долями 70/15/15. На малых группах доли могут отличаться.

~~~yaml
source: local_pcba
repository: owner/repository
version: sample-v1
license: "укажите условия"
domain: full_board
format: coco
mapping:
  component: component
files:
  - image: datasets/local/board.jpg
    annotation: datasets/local/annotations.json
    board_id: board-A
    split: test
~~~

В режиме class исходная метка берётся из имени родительского каталога. Удерживайте один экземпляр каждой платы в одной выборке. Папки review и demo хранят экспертный резерв и примеры без аттестации. Для отчёта Word требуются Pandoc и python-docx.

Команда пересборки Word после обновления текста и графиков — python -m dataset_tools.reports.
