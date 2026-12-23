import random
import sys
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from aoi import CLASSES, CONFIG, draw, read, save
from engine import CANON, ROOT, Engine
from scripts.download_assets import FILES
from scripts.evaluate import match, truth


class View(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setDragMode(self.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(self.ViewportAnchor.AnchorUnderMouse)

    def show_image(self, im):
        self.scene().clear()
        h, w = im.shape[:2]
        pix = QPixmap.fromImage(
            QImage(im.data, w, h, im.strides[0], QImage.Format.Format_BGR888)
        )
        self.scene().addPixmap(pix).setTransformationMode(Qt.SmoothTransformation)
        self.setSceneRect(0, 0, w, h)
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)

    def wheelEvent(self, event):
        k = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        self.scale(k, k)

    def mouseDoubleClickEvent(self, event):
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)


class Worker(QThread):
    done = Signal(object)
    failed = Signal(str)
    model = None

    def run(self):
        try:
            if self.model is None:
                self.model = Engine()
            self.done.emit(self.model.inspect(self.im, **self.options))
        except Exception as e:  # noqa: BLE001 - display errors at GUI boundary
            self.failed.emit(str(e))


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SMT-AOI-MVP • Post-Reflow")
        self.resize(1220, 900)
        self.setStyleSheet("""
 QWidget {background:#0d1926;color:#e3edf6;font:14px 'DejaVu Sans'}
 QComboBox,QPushButton,QSpinBox,QDoubleSpinBox {background:#20364a;padding:8px;border-radius:5px}
 QPushButton:disabled {color:#738698}
 QPushButton#run:enabled {background:#28d4b0;color:#061a25;font-weight:bold}
 QGraphicsView,QTableWidget {background:#07101b;border:1px solid #294459}
 QHeaderView::section {background:#1b3249;padding:5px;border:none}
 """)
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)
        title = QLabel(
            "SMT   /   AOI      •      POST-REFLOW                                     V2    /    CPU"
        )
        title.setStyleSheet("font-size:20px;font-weight:bold;color:#57e4c3")
        root.addWidget(title)
        bar = QHBoxLayout()
        root.addLayout(bar)
        self.open_btn = QPushButton("Открыть фото")
        self.open_btn.clicked.connect(self.choose)
        bar.addWidget(self.open_btn)
        self.inputs = {}
        for key, label in [("size", "Вход"), ("conf", "Confidence"), ("iou", "IoU")]:
            field = QSpinBox() if key == "size" else QDoubleSpinBox()
            if key == "size":
                field.setRange(32, 2048)
                field.setSingleStep(32)
            else:
                field.setRange(0.01, 1)
                field.setSingleStep(0.05)
            field.setValue(CONFIG[key])
            bar.addWidget(QLabel(label))
            bar.addWidget(field)
            self.inputs[key] = field
        self.go = QPushButton("Запустить инспекцию")
        self.go.setObjectName("run")
        self.go.clicked.connect(self.inspect)
        self.export = QPushButton("Сохранить PNG")
        self.export.clicked.connect(self.write)
        for b in [self.go, self.export]:
            bar.addWidget(b)
            b.setEnabled(False)
        options = QHBoxLayout()
        root.addLayout(options)
        self.model = QComboBox()
        self.model.addItems(["YOLO26m", "Assembly", "Both"])
        self.model.setToolTip(
            "Both — последовательный запуск YOLO26m и Assembly. Порог применяется к каждой модели отдельно."
        )
        self.tomb = QCheckBox("Tombstone · ONNX")
        self.tile = QCheckBox("Тайлы 800")
        self.mode = QComboBox()
        self.mode.addItems(["raw", "CLAHE", "light"])
        self.filter = QComboBox()
        self.filter.setToolTip(
            "Меняет вид таблицы и фото. При сохранении экспортируются все детекции."
        )
        self.filter.addItem("Все классы")
        self.filter.currentIndexChanged.connect(self.filter_view)
        self.settings = [self.model, self.tomb, self.tile, self.mode]
        for field in [QLabel("Модель"), *self.settings, QLabel("Фильтр"), self.filter]:
            options.addWidget(field)
        self.classes = QLabel()
        self.classes.setWordWrap(True)
        root.addWidget(self.classes)
        self.model.currentIndexChanged.connect(self.describe)
        self.tomb.toggled.connect(self.describe)
        self.describe()
        demo = QHBoxLayout()
        root.addLayout(demo)
        self.source = QComboBox()
        self.source.addItems(["SMT v4 • ROI", "pcb_solder • GT", "Платы без GT"])
        self.category = QComboBox()
        self.next_btn = QPushButton("Следующее")
        self.random_btn = QPushButton("Случайное")
        self.next_btn.clicked.connect(lambda: self.demo(False))
        self.random_btn.clicked.connect(lambda: self.demo(True))
        self.demo_fields = [self.source, self.category, self.next_btn, self.random_btn]
        for field in [QLabel("Демо"), *self.demo_fields]:
            demo.addWidget(field)
        self.current = None
        self.source.currentIndexChanged.connect(self.categories)
        self.categories()
        self.annotation = QLabel(
            "Слева — исходное фото. Двойной щелчок по строке увеличивает область."
        )
        root.addWidget(self.annotation)
        panels = QHBoxLayout()
        root.addLayout(panels, 1)
        self.left, self.right = View(), View()
        self.file = QLabel("Исходное изображение")
        for view, label in [
            (self.left, self.file),
            (
                self.right,
                QLabel("Результат   •   колесо — масштаб, двойной щелчок — вписать"),
            ),
        ]:
            col = QVBoxLayout()
            panels.addLayout(col)
            col.addWidget(label)
            col.addWidget(view)
        self.status = QLabel("Откройте фотографию платы")
        self.status.setStyleSheet("font-size:17px;font-weight:bold")
        root.addWidget(self.status)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Метод", "Класс", "Confidence", "x1, y1, x2, y2", "Решение"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(self.table.EditTrigger.NoEditTriggers)
        self.table.setFixedHeight(135)
        root.addWidget(self.table)
        self.table.cellDoubleClicked.connect(self.zoom)
        note = QLabel(
            "Нет детекций ≠ годная плата. Без CAD пустые площадки и смещения неоднозначны. Высота и скрытая пайка недоступны.\nTombstone — только ручная проверка. Переворот не поддерживается. Блики и мелкие детали требуют ручной проверки."
        )
        note.setStyleSheet("color:#acc1d3;font-size:12px")
        root.addWidget(note)
        self.worker = Worker()
        self.worker.done.connect(self.display)
        self.worker.failed.connect(self.error)
        self.worker.finished.connect(lambda: self.busy(False))

    def describe(self):
        names = [] if self.model.currentIndex() == 1 else CLASSES.copy()
        if self.model.currentIndex() != 0:
            names += ["missing_component", "solder_bridge", "misaligned"]
        if self.tomb.isChecked():
            names.append("tombstone")
        self.classes.setText("ONNX 640 фикс.   •   " + "  ".join(dict.fromkeys(names)))

    def categories(self):
        self.category.clear()
        self.category.addItems(
            [
                ["tombstone", "ok", "missing", "shift", "rotate", "tilt", "bridge"],
                ["excess_solder", "insufficient_solder"],
                ["Платы"],
            ][self.source.currentIndex()]
        )

    def demo(self, shuffle):
        c = self.category.currentText()
        i = self.source.currentIndex()
        if i == 0:
            paths = sorted(Path("datasets/dataset_v4/test", c).glob("*.jpg"))
        elif i == 1:
            paths = [
                Path("datasets/images") / f
                for f in FILES
                if f.startswith("exc" if c == "excess_solder" else "poor")
            ]
        else:
            paths = [
                Path("datasets") / name
                for name in ["mostly-ok.png", "missing.PNG", "missing-lots.png"]
            ]
        if not paths:
            self.error("Запустите python -m scripts.download_v2")
            return
        path = (
            random.choice(paths)
            if shuffle
            else paths[(paths.index(self.current) + 1) % len(paths)]
            if self.current in paths
            else paths[0]
        )
        self.load(path)
        if not self.go.isEnabled():
            return
        self.current = path
        if i == 0:
            self.gt = CANON.get(c, c)
        if i == 1:
            try:
                self.gt = truth(path.name, self.worker.im)
            except (OSError, ValueError, KeyError) as e:
                self.error(str(e))
                return
            self.left.show_image(draw(self.worker.im, self.gt, (255, 155, 50)))
        self.annotation.setText(
            "GT  •  "
            + c
            + (
                "  /  метка фрагмента, координаты неизвестны"
                if i == 0
                else "  /  синие рамки"
                if i == 1
                else "  /  без разметки"
            )
        )

    def zoom(self, row, col):
        x, y, u, v = self.result["boxes"][row]["box"]
        self.right.fitInView(
            QRectF(x - 24, y - 24, u - x + 48, v - y + 48), Qt.KeepAspectRatio
        )

    def filter_view(self):
        if not self.export.isEnabled():
            return
        boxes = []
        for i, b in enumerate(self.result["boxes"]):
            show = (
                self.filter.currentIndex() == 0
                or b["name"] == self.filter.currentText()
            )
            self.table.setRowHidden(i, not show)
            if show:
                boxes.append(b)
        self.right.show_image(draw(self.worker.im, boxes))

    def busy(self, value):
        for b in [
            self.go,
            self.open_btn,
            *self.inputs.values(),
            *self.settings,
            *self.demo_fields,
        ]:
            b.setEnabled(not value)

    def error(self, msg):
        self.status.setText("ERROR   •   " + msg[:105])

    def choose(self):
        path = QFileDialog.getOpenFileName(
            self, "Открыть", "", "Фото (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.PNG)"
        )[0]
        if path:
            self.load(path)

    def clear(self):
        self.export.setEnabled(False)
        self.right.scene().clear()
        self.table.setRowCount(0)

    def load(self, path):
        self.gt = None
        self.annotation.setText("Нет GT")
        self.clear()
        self.go.setEnabled(False)
        self.left.scene().clear()
        self.file.setText(Path(path).name)
        try:
            self.worker.im = read(path)
            self.left.show_image(self.worker.im)
            self.go.setEnabled(True)
            self.status.setText("Изображение загружено")
        except Exception as e:  # noqa: BLE001 - display errors at GUI boundary
            self.error(str(e))

    def inspect(self):
        self.clear()
        self.busy(True)
        self.status.setText("Обработка на CPU…")
        self.worker.options = {k: v.value() for k, v in self.inputs.items()}
        self.worker.options.update(
            model=self.model.currentText(),
            tomb=self.tomb.isChecked(),
            mode=self.mode.currentText(),
            tile=800 if self.tile.isChecked() else 0,
        )
        self.worker.start()

    def display(self, pair):
        self.im, r = pair
        self.result = r | {"file": self.file.text()}
        self.right.show_image(self.im)
        n = 0
        for i, b in enumerate(r["boxes"]):
            high = b["status"] == "FAIL"
            n += high
            self.table.insertRow(i)
            for j, v in enumerate(
                [
                    b["method"] + (" +" if "also" in b else ""),
                    b["name"],
                    f"{b['score']:.3f}",
                    ", ".join(str(round(x)) for x in b["box"]),
                    "FAIL" if high else "REVIEW REQUIRED",
                ]
            ):
                self.table.setItem(i, j, QTableWidgetItem(v))
        self.status.setText(
            f"{r['status']}    /    FAIL: {n}     На проверку: {len(r['boxes']) - n}     •     {r['ms']:.1f} мс"
        )
        self.filter.clear()
        self.filter.addItems(
            ["Все классы", *dict.fromkeys(b["name"] for b in r["boxes"])]
        )
        pred = [b for b in r["boxes"] if b["score"] >= r["settings"]["conf"]]
        if self.gt:
            self.result["gt"] = self.gt
            supported = set(CLASSES if "YOLO26m" in r["methods_ms"] else [])
            if r["model"] != "YOLO26m":
                supported.update(["missing_component", "solder_bridge", "misaligned"])
            if r["settings"]["tomb"]:
                supported.add("tombstone")
            if isinstance(self.gt, str):
                hit = any(b["name"] == self.gt for b in pred)
                msg = (
                    ("FP" if pred else "TN")
                    if self.gt == "ok"
                    else ("TP" if hit else "FN")
                    if self.gt in supported
                    else "N/A"
                )
                text = f"ROI   •   GT {self.gt}   /   {msg} при conf ≥ {r['settings']['conf']:.2f}   /   координаты не оценены"
            else:
                tp = fp = fn = 0
                for c in ["excess_solder", "insufficient_solder"]:
                    count, rank, hits = match({"im": {"gt": self.gt, "pred": pred}}, c)
                    tp += int(hits.sum())
                    fp += len(rank) - int(hits.sum())
                    fn += count - int(hits.sum())
                text = (
                    f"Слева GT   •   Два класса припоя   TP {tp}   FP {fp}   FN {fn}"
                    if "YOLO26m" in r["methods_ms"]
                    else "GT • классы не поддерживаются"
                )
            self.annotation.setText(text)
            self.result["assessment"] = text
        self.export.setEnabled(True)

    def write(self):
        path = QFileDialog.getSaveFileName(
            self, "Экспорт", "inspection.png", "PNG (*.png)"
        )[0]
        if path:
            try:
                save(Path(path).with_suffix(".png"), self.im, self.result)
            except Exception as e:  # noqa: BLE001 - display errors at GUI boundary
                self.error(str(e))

    def closeEvent(self, event):
        if self.worker.isRunning():
            event.ignore()
        else:
            event.accept()


if __name__ == "__main__":
    app = QApplication([])
    win = Window()
    if "--legacy" not in sys.argv and "--roi" not in sys.argv:
        from PySide6.QtWidgets import QTabWidget

        from board import ROOT as V3
        from board_ui import Boards

        class Tabs(QTabWidget):
            def closeEvent(self, event):
                if boards.worker.isRunning() or win.worker.isRunning():
                    event.ignore()
                else:
                    event.accept()

        tabs = Tabs()
        tabs.setWindowTitle("SMT-AOI-MVP V3")
        tabs.resize(1220, 900)
        tabs.setStyleSheet(
            win.styleSheet()
            + "QTabBar::tab {padding:10px;background:#20364a;color:white} QTabBar::tab:selected {color:#58e6bf}"
        )
        boards = Boards(View)
        tabs.addTab(boards, "Инспекция платы")
        tabs.addTab(win, "Экспериментальный baseline V2")
        tabs.currentChanged.connect(
            lambda i: (
                setattr(win.worker, "model", None)
                if i == 0 and not win.worker.isRunning()
                else None
            )
        )
        boards.worker.started.connect(lambda: tabs.setTabEnabled(1, False))
        boards.worker.finished.connect(lambda: tabs.setTabEnabled(1, True))
        win.worker.started.connect(lambda: tabs.setTabEnabled(0, False))
        win.worker.finished.connect(lambda: tabs.setTabEnabled(0, True))
        tabs.show()
        if "--screenshot" in sys.argv:
            mode = 2 if "--reference" in sys.argv else 1 if "--types" in sys.argv else 0
            boards.mode.setCurrentIndex(mode)
            boards.demo()

            def snap():
                path = V3 / "screens" / f"mode{mode}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                print(boards.status.text())
                app.exit(
                    0
                    if boards.export.isEnabled() and tabs.grab().save(str(path))
                    else 1
                )

            boards.worker.finished.connect(lambda: QTimer.singleShot(300, snap))
            boards.start()
        sys.exit(app.exec())
    win.show()
    if "--screenshot" in sys.argv:

        def capture():
            if not win.export.isEnabled():
                print(win.status.text())
                app.exit(1)
                return
            path = ROOT / (
                "screenshots/tombstone.png"
                if "--roi" in sys.argv
                else "screenshots/gui.png"
            )
            path.parent.mkdir(exist_ok=True, parents=True)
            app.exit(0 if win.grab().save(str(path)) else 1)

        win.worker.finished.connect(lambda: QTimer.singleShot(300, capture))
        if "--roi" in sys.argv:
            win.model.setCurrentIndex(1)
            win.tomb.setChecked(True)
            win.demo(False)
            win.worker.done.connect(lambda _: win.filter.setCurrentText("tombstone"))
        else:
            win.load("datasets/mostly-ok.png")
        if not win.go.isEnabled():
            sys.exit(win.status.text())
        win.go.click()
    sys.exit(app.exec())
