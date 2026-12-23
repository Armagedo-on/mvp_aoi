from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from aoi import save
from board import crop, process
from scripts.download_v3 import files
from scripts.study import peak


class Job(QThread):
    done = Signal(object)
    failed = Signal(str)

    def run(self):
        try:
            self.done.emit(process(*self.args))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class Boards(QWidget):
    def __init__(self, view):
        super().__init__()
        self.worker = Job()
        self.worker.done.connect(self.display)
        self.worker.failed.connect(
            lambda msg: self.status.setText("NOT INSPECTED   •   " + msg[:115])
        )
        self.worker.finished.connect(lambda: self.controls.setEnabled(True))
        self.paths = [None, None, None]
        self.views = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 15, 20, 20)
        title = QLabel("SMT  /  AOI     •     V3     /     CPU")
        title.setStyleSheet("font-size:21px;color:#51d8be;font-weight:bold")
        root.addWidget(title)
        self.controls = QWidget()
        bar = QHBoxLayout(self.controls)
        root.addWidget(self.controls)
        self.mode = QComboBox()
        self.mode.addItems(
            [
                "Локализация компонентов",
                "Инспекция • тип корпуса",
                "Сравнение с эталоном",
            ]
        )
        bar.addWidget(self.mode)
        self.buttons = []
        for i, name in enumerate(["Плата", "Эталон", "XML позиций"]):
            b = QPushButton(name)
            b.clicked.connect(lambda _, k=i: self.pick(k))
            bar.addWidget(b)
            self.buttons.append(b)
        self.example = QPushButton("Загрузить пример")
        self.example.clicked.connect(self.demo)
        self.go = QPushButton("Запустить")
        self.go.setObjectName("run")
        self.go.clicked.connect(self.start)
        self.export = QPushButton("Сохранить")
        self.export.clicked.connect(self.write)
        for b in [self.example, self.go, self.export]:
            bar.addWidget(b)
        self.caption = QLabel()
        root.addWidget(self.caption)
        panels = QHBoxLayout()
        root.addLayout(panels, 1)
        self.left = view()
        self.right = view()
        self.layer = QComboBox()
        self.layer.currentTextChanged.connect(self.layer_changed)
        for a, label in [
            (self.left, QLabel("Проверяемая плата   /   колесо — масштаб")),
            (self.right, self.layer),
        ]:
            col = QVBoxLayout()
            panels.addLayout(col, 1)
            col.addWidget(label)
            col.addWidget(a, 1)
        self.status = QLabel()
        root.addWidget(self.status)
        bottom = QHBoxLayout()
        root.addLayout(bottom)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Метод", "Класс / позиция", "Балл / NCC", "Координаты", "Статус"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(self.table.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(self.table.SelectionBehavior.SelectRows)
        self.table.currentCellChanged.connect(self.select)
        self.table.cellDoubleClicked.connect(self.zoom)
        self.table.setFixedHeight(165)
        bottom.addWidget(self.table, 1)
        self.roi = view()
        self.roi.setFixedSize(220, 165)
        bottom.addWidget(self.roi)
        root.addWidget(
            QLabel(
                "Выберите строку для ROI, двойной щелчок — увеличить. Тип корпуса не подтверждает исправность. Автоматического допуска нет."
            )
        )
        self.mode.currentIndexChanged.connect(self.clear)
        self.clear()

    def clear(self):
        ref = self.mode.currentIndex() == 2
        for i, b in enumerate(self.buttons):
            b.setVisible(not i or ref)
            b.setToolTip(str(self.paths[i] or ""))
        self.table.setRowCount(0)
        self.views = {}
        self.layer.clear()
        for v in [self.left, self.right, self.roi]:
            v.scene().clear()
        self.export.setEnabled(False)
        self.caption.setText(
            "  •  ".join(
                Path(p).name for p in (self.paths if ref else self.paths[:1]) if p
            )
        )
        self.status.setText(
            "NOT INSPECTED   •   "
            + (
                "XML Pascal VOC необязателен. Координаты в системе эталона."
                if ref
                else "YOLO26s   /   1024 px   /   confidence 0,20"
            )
        )

    def pick(self, k):
        f = QFileDialog.getOpenFileName(
            self,
            "Выбор файла",
            "",
            "XML (*.xml)" if k == 2 else "Фото (*.png *.jpg *.jpeg *.bmp *.tiff)",
        )[0]
        if f:
            self.paths[k] = f
            if k == 1:
                self.paths[2] = None
            self.clear()

    def demo(self):
        self.paths = (
            ["datasets/nano/1.1.jpg", "datasets/nano/1.jpg", "datasets/nano/1.xml"]
            if self.mode.currentIndex() == 2
            else ["datasets/boards/images/" + files("boards")[0], None, None]
        )
        self.clear()

    def start(self):
        if not self.paths[0]:
            self.status.setText("Выберите плату или загрузите пример")
            return
        self.clear()
        self.controls.setEnabled(False)
        self.status.setText("Обработка на CPU…")
        self.worker.args = (self.paths[0], self.mode.currentIndex(), *self.paths[1:])
        self.worker.start()

    def layer_changed(self, label):
        if label in self.views:
            self.right.show_image(self.views[label])

    def display(self, pair):
        self.views, self.result = pair
        r = self.result
        self.left.show_image(self.views["Проверяемая плата"])
        self.layer.addItems(list(reversed(self.views)))
        self.rows = r.get("checks") or r["boxes"]
        self.table.setRowCount(len(self.rows))
        for i, b in enumerate(self.rows):
            score = b.get("score", b.get("ncc"))
            for j, val in enumerate(
                [
                    r["method"],
                    b.get("id", b.get("name")),
                    f"{score:.3f}" if score is not None else "—",
                    ", ".join(str(round(x)) for x in b["box"]),
                    b.get("status", "REVIEW REQUIRED"),
                ]
            ):
                self.table.setItem(i, j, QTableWidgetItem(val))
        if self.rows:
            self.table.selectRow(0)
        r["peak_mib"] = peak()
        self.status.setText(
            f"{r['status']}    •    {r['method']}    /    областей {len(r['boxes'])}    /    {r['total_ms']:.0f} мс    /    пик {r['peak_mib']:.0f} МиБ"
            + ("   •   совмещение отклонено" if r.get("reason") == "alignment" else "")
        )
        self.export.setEnabled("Результат" in self.views)

    def select(self, i, *args):
        if i >= 0:
            base = self.views.get("Совмещение", self.views["Проверяемая плата"])
            self.roi.show_image(np.ascontiguousarray(crop(base, self.rows[i])))

    def zoom(self, i, j):
        self.layer.setCurrentText("Результат")
        x, y, u, v = self.rows[i]["box"]
        self.right.fitInView(
            QRectF(x - 24, y - 24, u - x + 48, v - y + 48), Qt.KeepAspectRatio
        )

    def write(self):
        path = QFileDialog.getSaveFileName(
            self, "Сохранить", "board.png", "PNG (*.png)"
        )[0]
        if path:
            try:
                save(
                    Path(path).with_suffix(".png"), self.views["Результат"], self.result
                )
            except OSError as exc:
                self.status.setText(str(exc))
