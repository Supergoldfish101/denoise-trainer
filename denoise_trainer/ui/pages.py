"""The five steps."""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QHeaderView, QLineEdit,
                               QMessageBox, QProgressBar, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .. import guide, lightcraft
from ..presets import PRESETS, SHOWN
from ..store import free_bytes, size_text, time_text
from . import theme
from .widgets import Card, Lines, Meter, Page, Viewer, button, label, row, set_name

ROLES = (("auto", "Sort for me"), ("clean", "Clean photos"), ("dark", "Lens-cap frames"), ("test", "Tripod scenes"))
SHUTTERS = (("", "Shutter: not sure"), ("mechanical", "Mechanical shutter"), ("electronic", "Electronic shutter"))


def _clear(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        if item.widget():
            item.widget().hide()
            item.widget().deleteLater()
        elif item.layout():
            _clear(item.layout())


def _steps(items) -> QGridLayout:
    g = QGridLayout()
    g.setHorizontalSpacing(8)
    g.setVerticalSpacing(7)
    for i, t in enumerate(items):
        g.addWidget(label(f"{i + 1}.", "soft", wrap=False), i, 0, Qt.AlignTop | Qt.AlignRight)
        g.addWidget(label(t), i, 1)
    g.setColumnStretch(1, 1)
    return g


def _facts(pairs) -> QGridLayout:
    g = QGridLayout()
    g.setHorizontalSpacing(20)
    g.setVerticalSpacing(5)
    for i, (a, b) in enumerate(pairs):
        g.addWidget(label(a, "soft", wrap=False), i, 0, Qt.AlignTop)
        g.addWidget(label(b), i, 1)
    g.setColumnStretch(1, 1)
    return g


class KindCard(Card):
    """One kind of photo: how many there are, how many are needed, and how to shoot it."""

    def __init__(self, kind: guide.Kind):
        super().__init__()
        self.kind = kind
        self.count = label("", "soft", wrap=False)
        self.meter = Meter()
        self.more = button("How to shoot these", self.toggle, "link")
        head = row(label(kind.title, "h2", wrap=False), self.count, stretch=True)
        head.addWidget(self.meter)
        self.add(head, label(kind.why, "soft"))
        self.isos = QGridLayout()
        self.isos.setHorizontalSpacing(18)
        self.box.addLayout(self.isos)
        self.add(row(self.more))
        self.details = QWidget()
        d = QVBoxLayout(self.details)
        d.setContentsMargins(0, 2, 0, 4)
        d.setSpacing(7)
        d.addLayout(_steps(kind.steps))
        d.addSpacing(6)
        d.addWidget(label("Camera settings", "h2"))
        d.addLayout(_facts((*guide.ALWAYS, *kind.settings)))
        self.details.hide()
        self.add(self.details)

    def toggle(self) -> None:
        show = self.details.isHidden()
        self.details.setVisible(show)
        self.more.setText("Hide" if show else "How to shoot these")

    def show_needs(self, needs: dict[str, dict]) -> None:
        _clear(self.isos)
        if self.kind.key == "dark":
            rows = [n for k, n in needs.items() if k.startswith("dark") and (n["goal"] or n["have"])]
            have, goal = sum(min(n["have"], n["goal"] or n["have"]) for n in rows), sum(n["goal"] for n in rows)
            for i, n in enumerate(rows):
                cell = QVBoxLayout()
                cell.setSpacing(3)
                top = row(label(f"ISO {n['key'][4:]}", wrap=False), stretch=True)
                top.addWidget(label(f"{n['have']} of {n['goal']}" if n["goal"] else str(n["have"]), "soft", wrap=False))
                m = Meter()
                m.setMinimumWidth(110)
                m.set(n["have"], n["goal"] or n["have"], n["minimum"])
                cell.addLayout(top)
                cell.addWidget(m)
                self.isos.addLayout(cell, i // 3, i % 3)
            least = 0
        else:
            n = needs.get(self.kind.key, {"have": 0, "goal": 1, "minimum": 0})
            have, goal, least = n["have"], n["goal"], n["minimum"]
        if not needs:
            self.count.setText("")
            self.meter.hide()
            return
        self.meter.show()
        self.meter.set(have, goal, least)
        left = max(goal - have, 0)
        self.count.setText(f"{have} {self.kind.unit} found. {left} more is ideal." if left else f"{have} {self.kind.unit} found. That is plenty.")


class PhotosPage(Page):
    def __init__(self, app):
        super().__init__("Photos", "The app learns from three kinds of photos that you take with your A1 II. Shoot them, add the folders below, and it sorts "
                         "them for you. Your photos are only read, never moved or changed.")
        self.app = app
        head, items = guide.FIRST
        self.first = Card("notice").add(label(head, "h2"), _steps(items))
        self.add(self.first)
        folders = Card()
        folders.add(label("Your folders", "h2"))
        self.list = QVBoxLayout()
        self.list.setSpacing(6)
        folders.add(self.list, row(button("Add folder…", self.add_folder)))
        self.add(folders)
        self.kinds = [KindCard(k) for k in guide.KINDS]
        self.add(*self.kinds)
        self.refused = Card()
        self.refused_title = label("", "h2")
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Photo", "Why it is not used"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setMinimumHeight(240)
        self.refused.add(self.refused_title, self.table)
        self.add(self.refused)
        self.box.addStretch(1)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedWidth(220)
        self.bar.hide()
        self.look = button("Look through my photos", self.scan, "primary")
        self.next = button("Next: Prepare", lambda: app.go(1), "primary")
        self.foot.addWidget(self.bar)
        self.foot.addWidget(self.look)
        self.foot.addWidget(self.next)

    def add_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose a folder with A1 II raw photos")
        if path:
            self.use_folder(path)

    def use_folder(self, path: str) -> None:
        folders = self.app.state.settings["folders"]
        path = str(Path(path))
        if path not in [f["path"] for f in folders]:
            self.app.state.settings["folders"] = [*folders, {"path": path, "role": "auto", "shutter": ""}]
        self.app.refresh()
        self.scan()

    def change(self, i: int, **values) -> None:
        folders = [dict(f) for f in self.app.state.settings["folders"]]
        folders[i] |= values
        self.app.state.settings["folders"] = folders
        self.app.stale = True
        self.app.refresh()

    def remove(self, i: int) -> None:
        self.app.state.settings["folders"] = [f for k, f in enumerate(self.app.state.settings["folders"]) if k != i]
        self.app.stale = True
        self.app.refresh()

    def scan(self) -> None:
        self.app.run("scan")

    def refresh(self) -> None:
        s, app = self.app.state, self.app
        busy = app.runner.task == "scan"
        _clear(self.list)
        folders = s.settings["folders"]
        for i, f in enumerate(folders):
            w = QWidget()
            l = QHBoxLayout(w)
            l.setContentsMargins(0, 0, 0, 0)
            name = label(f["path"] + ("" if Path(f["path"]).is_dir() else "  (not found)"), wrap=False)
            name.setToolTip(f["path"])
            name.setMinimumWidth(60)
            l.addWidget(name, 1)
            if f["role"] == "dark":
                l.addWidget(self._choice(SHUTTERS, f["shutter"], lambda v, i=i: self.change(i, shutter=v), "Shutter type"))
            l.addWidget(self._choice(ROLES, f["role"], lambda v, i=i: self.change(i, role=v), "What is in this folder"))
            l.addWidget(button("Remove", lambda i=i: self.remove(i), "link", "Take this folder off the list. The photos stay where they are."))
            w.setEnabled(not busy)
            self.list.addWidget(w)
        if not folders:
            self.list.addWidget(label("No folders yet.", "faint"))
        needs = s.needs if folders else {}
        for k in self.kinds:
            k.show_needs(needs)
        self.first.setVisible(not s.files("clean"))
        bad = s.files("unused") if folders else []
        self.refused.setVisible(bool(bad))
        self.refused_title.setText(f"{len(bad)} photos not used" if len(bad) != 1 else "1 photo not used")
        self.table.setRowCount(len(bad))
        for i, p in enumerate(bad):
            for c, text in enumerate((Path(p["path"]).name, p["why"])):
                item = QTableWidgetItem(text)
                item.setToolTip(p["path"] if c == 0 else text)
                self.table.setItem(i, c, item)
        ready = s.scanned and not s.photos.get("problem") and folders and not app.stale
        self.bar.setVisible(busy)
        self.look.setVisible(not ready or busy)
        self.look.setEnabled(bool(folders) and not app.runner.busy)
        self.look.setText("Looking…" if busy else "Look through my photos")
        self.next.setVisible(bool(ready) and not busy)
        if busy:
            return
        if not folders:
            self.tell("Add a folder to begin.")
        elif app.stale or not s.scanned:
            self.tell("Press the button to read the folders." if folders else "")
        elif s.photos.get("problem"):
            self.tell(s.photos["problem"], True)
        else:
            clean, dark = len(s.files("clean")), len(s.files("dark"))
            text = f"{clean} clean photos and {dark} lens-cap frames are ready."
            if s.files("noisy"):
                text += f" {len(s.files('noisy'))} high-ISO photos help to measure the noise and to compare."
            if not dark:
                text += " You can go on without lens-cap frames, but the model will not know your camera's own noise."
            elif clean < 30:
                text += " That is enough for a quick test. For a good model, add more."
            self.tell(text)

    @staticmethod
    def _choice(options, value, on, tip) -> QComboBox:
        c = QComboBox()
        c.setAccessibleName(tip)
        c.setToolTip(tip)
        for key, text in options:
            c.addItem(text, key)
        c.setCurrentIndex(max(c.findData(value), 0))
        c.activated.connect(lambda _: QTimer.singleShot(0, lambda: on(c.currentData())))
        c.wheelEvent = lambda e: e.ignore()
        return c

    def progress(self, e: dict) -> None:
        self.bar.setRange(0, max(e["of"], 1))
        self.bar.setValue(e["at"])
        self.tell(f"Reading photo {e['at']} of {e['of']}…")


class PreparePage(Page):
    def __init__(self, app):
        super().__init__("Prepare", "Measures your camera's noise and cuts the photos into small squares that the graphics card can read quickly. "
                         "You only need to do this again when you add photos.")
        self.app = app
        self.disk = Card()
        self.disk_text = label("", "")
        self.place = label("", "soft")
        self.disk.add(label("Disk space", "h2"), self.disk_text, self.place, row(button("Choose another place…", self.move)))
        self.add(self.disk)
        self.noise = Card()
        self.chart = Lines("ISO", "Noise in a dark area (lower is cleaner)", 240)
        self.noise_text = label("", "soft")
        self.noise.add(label("Your camera's noise", "h2"), self.noise_text, self.chart)
        self.add(self.noise)
        self.box.addStretch(1)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedWidth(220)
        self.stop = button("Stop", app.runner.stop)
        self.go = button("Prepare", lambda: app.run("prepare"), "primary")
        self.next = button("Next: Train", lambda: app.go(2), "primary")
        for w in (self.bar, self.stop, self.go, self.next):
            self.foot.addWidget(w)

    def move(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose where the prepared squares go")
        if path:
            self.app.state.settings["cache"] = str(Path(path) / "denoise-trainer-cache")
            self.app.state.reload()
            self.app.refresh()

    def refresh(self) -> None:
        s, app = self.app.state, self.app
        busy = app.runner.task == "prepare"
        plan = s.photos.get("plan") or {}
        have = {str(s.settings.cache / r["file"]) for r in s.index.get("clean", []) + s.index.get("holdout", []) + s.index.get("dark", [])}
        done = s.prepared and len(have) == plan.get("clean", 0) + plan.get("dark", 0) and not app.stale
        free = free_bytes(s.settings.cache)
        if not plan or s.photos.get("problem"):
            self.disk_text.setText("Add your photos in step 1 first.")
        else:
            total = size_text(plan["bytes_total"])
            fits = done or plan["bytes_new"] + (2 << 30) <= free
            set_name(self.disk_text, "" if fits else "bad")
            self.disk_text.setText(f"The squares take up {total}. {size_text(free)} is free." if done else
                                   f"This will write about {total}. {size_text(free)} is free." + ("" if fits else " That is not enough. Choose another place."))
        self.place.setText(f"Kept in {s.settings.cache}")
        self.noise.setVisible(s.prepared)
        if s.prepared:
            self._show_noise(s.index["noise"])
        self.bar.setVisible(busy)
        self.stop.setVisible(busy)
        self.go.setVisible(not busy and not done)
        self.go.setEnabled(bool(plan) and not s.photos.get("problem") and not app.runner.busy and not app.stale)
        self.next.setVisible(done and not busy)
        if busy:
            return
        problems = s.index.get("problems") or {}
        if done:
            self.tell("Ready to train." + (f" {len(problems)} files could not be read and were left out." if problems else ""))
        elif app.stale:
            self.tell("Your folders changed. Look through your photos again in step 1.")
        else:
            self.tell("Press Prepare to begin. You can stop and carry on later." if plan and not s.photos.get("problem") else "Add your photos in step 1 first.")

    def _show_noise(self, n: dict) -> None:
        read = {int(k): v for k, v in n["read"].items()}
        isos = sorted(read) or [100, 400, 640, 1600, 6400, 25600]
        y = lambda i: math.sqrt(n["a_per_iso"] * i * 0.01 + (read[i]["sigma"] if i in read else n["typical"].get(str(i), 0)) ** 2)
        values = [(math.log2(i), math.log10(y(i) * 15871)) for i in isos]
        step = max(1, len(isos) // 6)
        ticks = [v for v in (1, 3, 10, 30, 100, 300, 1000) if values[0][1] - 0.35 <= math.log10(v) <= values[-1][1] + 0.35]
        self.chart.show_lines([("Your A1 II", theme.ACCENT, values)], [(math.log2(i), str(i)) for i in isos[::step]], [(math.log10(v), str(v)) for v in ticks])
        a = "Light noise measured from " + f"{n['a_photos']} of your own photos. " if n["a_measured"] else "Light noise is a typical value for the A1 II, because too few photos could be measured. "
        b = f"Camera noise measured at {len(read)} ISO settings from your lens-cap frames." if read else "Camera noise is a typical value for the A1 II, because there are no lens-cap frames."
        self.noise_text.setText(a + b)

    def progress(self, e: dict) -> None:
        self.bar.setRange(0, max(e["of"], 1))
        self.bar.setValue(e["at"])
        self.tell(f"Preparing photo {e['at']} of {e['of']}…")


class PresetButton(QPushButton):
    def __init__(self, key: str, on):
        super().__init__()
        self.setObjectName("choice")
        self.setCheckable(True)
        self.setAutoExclusive(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(126)
        p = PRESETS[key]
        self.setAccessibleName(p.name)
        l = QVBoxLayout(self)
        l.setContentsMargins(16, 12, 16, 12)
        l.setSpacing(4)
        self.time = label("", "", wrap=True)
        for w in (label(p.name, "h2"), label(p.text, "soft"), self.time):
            w.setAttribute(Qt.WA_TransparentForMouseEvents)
            l.addWidget(w)
        l.insertStretch(2, 1)
        self.clicked.connect(lambda _=False: on(key))


class TrainPage(Page):
    def __init__(self, app):
        super().__init__("Train", "Choose how long to train. You can pause at any time, close the app or restart the PC, and carry on where you left off.")
        self.app = app
        self.key = app.state.settings.get("preset") if app.state.settings.get("preset") in SHOWN else "quick"
        self.now: dict = {}
        self.choices = {k: PresetButton(k, self.choose) for k in SHOWN}
        cards = QHBoxLayout()
        cards.setSpacing(12)
        for b in self.choices.values():
            cards.addWidget(b, 1)
        self.presets = QWidget()
        self.presets.setLayout(cards)
        cards.setContentsMargins(0, 0, 0, 0)
        self.add(self.presets)
        self.run_card = Card()
        self.headline = label("", "big")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 1000)
        self.words = label("", "soft")
        self.run_card.add(self.headline, self.bar, self.words)
        self.add(self.run_card)
        self.pictures = Card()
        self.which = QComboBox()
        self.which.setAccessibleName("Which test picture")
        for iso in (1600, 6400, 25600):
            for k in range(2):
                self.which.addItem(f"ISO {iso}, picture {k + 1}", f"{iso}_{k}")
        self.which.setCurrentIndex(2)
        self.which.activated.connect(lambda _: self.show_pictures())
        self.against = QComboBox()
        self.against.setAccessibleName("What to compare")
        self.against.addItem("Before and after", ("before", "after"))
        self.against.addItem("After and the clean original", ("after", "clean"))
        self.against.activated.connect(lambda _: self.show_pictures())
        top = row(label("Live picture", "h2", wrap=False), stretch=True)
        top.addWidget(self.which)
        top.addWidget(self.against)
        self.viewer = Viewer(wipe=True, height=420)
        self.pictures.add(top, label("Photos that are kept out of training, with your camera's noise added. Drag the line to compare.", "faint"), self.viewer)
        self.add(self.pictures)
        self.chart_card = Card()
        self.chart = Lines("Training done", "Likeness to the clean photo, dB (higher is better)")
        self.chart_card.add(label("Progress", "h2"), self.chart)
        self.add(self.chart_card)
        self.box.addStretch(1)
        self.polite = QCheckBox("Leave room for other programs (slower)")
        self.polite.setChecked(bool(app.state.settings.get("polite")))
        self.polite.toggled.connect(self.set_polite)
        self.again = button("Start over", self.start_over)
        self.pause = button("Pause", self.do_pause)
        self.main = button("Start", self.start, "primary")
        self.next = button("Next: Compare", lambda: app.go(3), "primary")
        for w in (self.polite, self.again, self.pause, self.main, self.next):
            self.foot.addWidget(w)

    def choose(self, key: str) -> None:
        self.key = key
        self.app.state.settings["preset"] = key
        self.now = {}
        self.app.refresh()

    def set_polite(self, on: bool) -> None:
        self.app.state.settings["polite"] = on
        self.app.runner.tell("polite on" if on else "polite off")

    def start(self) -> None:
        self.app.state.settings["preset"] = self.key
        self.now = {"state": "starting"}
        self.app.run("train", preset=self.key, run=self.app.state.run_folder(self.key), polite="on" if self.polite.isChecked() else "off")

    def do_pause(self) -> None:
        self.app.runner.stop()
        self.pause.setEnabled(False)
        self.pause.setText("Saving…")

    def start_over(self) -> None:
        name = PRESETS[self.key].name
        if self.app.ask("Start over?", f"This deletes the saved training of “{name}”. Your photos and exported models are kept.", "Delete and start over"):
            self.app.state.forget_run(self.key)
            self.now = {}
            self.app.refresh()

    def enter(self) -> None:
        """Measure the real speed the first time this page is opened after preparing."""
        if self.app.state.prepared and not self.app.state.speed and not self.app.runner.busy:
            self.app.run("speed")

    def refresh(self) -> None:
        s, app = self.app.state, self.app
        busy, timing = app.runner.task == "train", app.runner.task == "speed"
        for k, b in self.choices.items():
            b.setChecked(k == self.key)
            b.setEnabled(not busy)
            part, m = s.part(k), s.speed.get(k)
            if part >= 1:
                text = "Finished"
            elif part > 0:
                text = f"Paused at {part:.0%}" + (f", about {time_text(m['seconds'] * (1 - part))} left" if m else "")
            elif m:
                text = f"About {time_text(m['seconds'])} on this PC"
            else:
                text = "Measuring the time it takes…" if timing else ""
            b.time.setText(text)
        part = s.part(self.key)
        saved = part > 0
        self.run_card.setVisible(busy or saved)
        folder = s.run_folder(self.key) / "pictures"
        self.pictures.setVisible(folder.is_dir())
        if folder.is_dir():
            self.show_pictures()
        history = s.runs[self.key].get("history", [])
        self.chart_card.setVisible(len(history) > 1)
        if len(history) > 1 and not busy:
            self.show_chart(history)
        self.again.setVisible(saved and not busy)
        self.again.setEnabled(not app.runner.busy)
        self.pause.setVisible(busy)
        self.pause.setEnabled(True)
        self.pause.setText("Pause")
        self.main.setVisible(not busy and part < 1)
        self.main.setText("Resume" if saved else "Start")
        self.main.setEnabled(s.prepared and not app.runner.busy)
        self.next.setVisible(part >= 1 and not busy)
        self.polite.setVisible(part < 1 or busy)
        if busy:
            self.show_now()
            return
        if saved:
            self.bar.setValue(int(part * 1000))
            r = s.runs[self.key]
            self.headline.setText("Training is finished" if part >= 1 else f"Paused at {part:.0%}")
            gain = f"The picture is now {history[-1]['after'] - history[-1]['before']:.1f} dB closer to the clean photo than without denoising. " if history else ""
            self.words.setText(f"{gain}Trained for {time_text(r.get('spent', 0))}" + ("." if part >= 1 else " so far."))
        if timing:
            self.tell("Measuring how fast your graphics card trains…")
        elif not s.prepared:
            self.tell("Prepare your photos in step 2 first.")
        elif part >= 1:
            self.tell("Finished. Now see how it does on your test photos.")
        elif saved:
            self.tell("Everything is saved. Press Resume to carry on, or go on to step 4 to try what you have so far.")
        else:
            self.tell("New here? Start with the quick test to see that everything works.")

    def show_now(self) -> None:
        n = self.now
        state, part = n.get("state", "starting"), n.get("samples", 0) / max(n.get("total", 1), 1)
        self.bar.setValue(int(part * 1000))
        if state in ("starting",) or not n.get("speed"):
            self.headline.setText("Getting ready…")
            self.words.setText("Loading photos onto the graphics card.")
        elif state == "waiting":
            self.headline.setText(f"Waiting at {part:.0%}")
            self.words.setText(n["note"])
        else:
            self.headline.setText(f"{part:.0%}, about {time_text(n['left'])} left")
            self.words.setText(n.get("note") or f"{plain_words(part, n['after'] - n['before'])} Learning from {n['speed']:.0f} squares a second.")
        self.tell("It saves every five minutes, and whenever you pause.")

    def event_in(self, e: dict) -> None:
        if e["event"] == "status":
            note = e.get("note") or (self.now.get("note") if e["state"] == "waiting" else "")
            self.now = e | {"note": note}
            self.show_now()
        elif e["event"] == "pictures":
            self.pictures.show()
            self.show_pictures()
        elif e["event"] == "look":
            r = self.app.state.runs[self.key]
            r.setdefault("history", []).append(e)
            if len(r["history"]) > 1:
                self.chart_card.show()
                self.show_chart(r["history"])

    def progress(self, e: dict) -> None:
        if e["what"] == "speed":
            self.tell(f"Measuring how fast your graphics card trains: {e['text']}…")

    def show_pictures(self) -> None:
        folder, which, (a, b) = self.app.state.run_folder(self.key) / "pictures", self.which.currentData(), self.against.currentData()
        names = {"before": "Before", "after": "After", "clean": "Clean original"}
        self.viewer.show_pair(QPixmap(str(folder / f"{which}_{a}.png")), QPixmap(str(folder / f"{which}_{b}.png")), names[a], names[b])

    def show_chart(self, history: list[dict]) -> None:
        total = PRESETS[self.key].samples
        pick = history[:: max(1, len(history) // 200)]
        pick = pick if pick[-1] is history[-1] else [*pick, history[-1]]
        x = lambda h: h["samples"] / total
        after, before = [(x(h), h["after"]) for h in pick], [(x(h), h["before"]) for h in pick]
        low, high = min(v for _, v in after + before), max(v for _, v in after + before)
        lo, hi = math.floor(low), math.ceil(high)
        step = max(1, (hi - lo) // 4)
        self.chart.show_lines([("Your model", theme.ACCENT, after), ("No denoising", theme.SOFT, before)],
                              [(0, "0%"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1, "100%")], [(v, str(v)) for v in range(lo, hi + 1, step)])


def plain_words(part: float, gain: float) -> str:
    if gain < 1:
        return "Just starting: it is still learning what a picture looks like."
    if part < 0.15:
        return "The worst of the noise is going. Colours and edges come first."
    if part < 0.5:
        return "Noise is mostly gone. It is now learning to keep detail."
    if part < 0.85:
        return "Fine detail is getting better, in smaller and smaller steps."
    return "Final touches: bringing back fine texture."


class LightCraftCard(Card):
    """Shown while LightCraft cannot be found. Without it a model can be trained, but not compared or tested."""

    def __init__(self, app):
        super().__init__("notice")
        self.app = app
        self.note = label("", "bad")
        self.note.hide()
        self.add(label("LightCraft is needed for this step", "h2"),
                 label("LightCraft is a free photo editor, and your model runs inside it. Install it, then come back here. If you already have it in an "
                       "unusual place, show the app the folder that holds lightcraft-cli.exe."),
                 row(button("Get LightCraft", lambda: QDesktopServices.openUrl(QUrl(lightcraft.DOWNLOAD))), button("Choose its folder…", self.choose)), self.note)

    def missing(self) -> bool:
        gone = lightcraft.find_cli() is None
        self.setVisible(gone)
        return gone

    def choose(self) -> None:
        if path := QFileDialog.getExistingDirectory(self, "Choose the folder that LightCraft is in"):
            self.use_folder(path)

    def use_folder(self, path: str) -> None:
        cli = lightcraft.cli_in(Path(path))
        self.note.setText("" if cli else f"There is no lightcraft-cli.exe in {path}. Choose the folder that LightCraft is in.")
        self.note.setVisible(cli is None)
        if cli:
            self.app.state.settings["lightcraft_cli"] = str(cli)
            self.app.refresh()


class ComparePage(Page):
    METHODS = ("none", "builtin", "camera", "mine", "rawnind", "reference")

    def __init__(self, app):
        super().__init__("Compare", "Develops your test photos in LightCraft with your model and with its built-in denoiser, so you can judge them side by side.")
        self.app = app
        self.lightcraft = LightCraftCard(app)
        self.add(self.lightcraft)
        self.empty = label("No comparison yet.", "faint")
        self.add(self.empty)
        self.view_card = Card()
        self.shot, self.left, self.right = QComboBox(), QComboBox(), QComboBox()
        for w, n in ((self.shot, "Test photo"), (self.left, "Left picture"), (self.right, "Right picture")):
            w.setAccessibleName(n)
            w.activated.connect(lambda _: self.show_pair())
        self.zoom = label("", "soft", wrap=False)
        self.zoom.setMinimumWidth(48)
        top = row(self.shot, stretch=True)
        for w in (self.zoom, button("Fit", lambda: self.viewer.zoom_to(0)), button("100%", lambda: self.viewer.zoom_to(1)), button("200%", lambda: self.viewer.zoom_to(2))):
            top.addWidget(w)
        self.viewer = Viewer(height=470)
        self.viewer.zoomed.connect(lambda z: self.zoom.setText(f"{z:.0%}"))
        sides = QHBoxLayout()
        sides.addWidget(self.left, 1)
        sides.addWidget(self.right, 1)
        self.view_card.add(top, sides, self.viewer, label("Roll the wheel to zoom, drag to move. Shows the middle of the photo.", "faint"))
        self.add(self.view_card)
        self.score_card = Card()
        self.scores = QGridLayout()
        self.scores.setHorizontalSpacing(28)
        self.scores.setVerticalSpacing(8)
        self.score_note = label("", "faint")
        self.score_card.add(label("Scores", "h2"), self.scores, self.score_note)
        self.add(self.score_card)
        self.box.addStretch(1)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedWidth(220)
        self.stop = button("Stop", app.runner.stop)
        self.go = button("Compare", self.start, "primary")
        self.next = button("Next: Use it", lambda: app.go(4), "primary")
        for w in (self.bar, self.stop, self.go, self.next):
            self.foot.addWidget(w)
        self.shown = None

    def start(self) -> None:
        """Export the newest training first, so that what is compared is what would be installed."""
        self.app.after_export = lambda ok: ok and self.app.run("compare", model=self.app.state.export.get("folder"))
        self.app.run("export", run=self.app.state.run_folder(self.app.state.best_run), name=self.app.state.settings.get("model_name"))

    def refresh(self) -> None:
        s, app = self.app.state, self.app
        busy = app.runner.task == "compare" or app.runner.task == "export" and app.after_export is not None
        c = s.compare
        self.empty.setVisible(not c and not busy)
        self.view_card.setVisible(bool(c))
        self.score_card.setVisible(bool(c))
        if c and self.shown is not c:
            self.shown = c
            self._fill(c)
        self.bar.setVisible(busy)
        self.stop.setVisible(app.runner.task == "compare")
        self.go.setVisible(not busy)
        self.go.setText("Compare again" if c else "Compare")
        set_name(self.go, "" if c else "primary")
        missing = self.lightcraft.missing()
        self.go.setEnabled(bool(s.best_run) and not app.runner.busy and not missing)
        self.next.setVisible(bool(c) and not busy)
        if busy:
            return
        if not s.best_run:
            self.tell("Train a model in step 3 first.")
        elif missing:
            self.tell("Install LightCraft first.")
        else:
            part = s.part(s.best_run)
            self.tell(f"Uses your “{PRESETS[s.best_run].name}” training" + ("." if part >= 1 else f", which is {part:.0%} done."))

    def _fill(self, c: dict) -> None:
        self.shot.clear()
        for i, shot in enumerate(c["shots"]):
            self.shot.addItem(shot["name"], i)
        have = [m for m in self.METHODS if any(m in x["pictures"] for x in c["shots"])]
        for box, first in ((self.left, "builtin"), (self.right, "mine")):
            box.clear()
            for m in have:
                box.addItem(c["names"][m], m)
            box.setCurrentIndex(max(box.findData(first), 0))
        _clear(self.scores)
        for k, text in enumerate(("", "Noise removed", "Detail kept", "Overall likeness")):
            self.scores.addWidget(label(text, "soft", wrap=False), 0, k)
        rows = [m for m in self.METHODS if m in c["summary"]]
        best = {k: max((c["summary"][m][k] for m in rows if m != "none"), default=None) for k in ("noise_removed", "detail_kept", "likeness")}
        for i, m in enumerate(rows, 1):
            v = c["summary"][m]
            self.scores.addWidget(label(c["names"][m], "h2" if m == "mine" else "", wrap=False), i, 0)
            for k, (key, text) in enumerate((("noise_removed", f"{v['noise_removed']:.0%}"), ("detail_kept", f"{v['detail_kept']:.0%}"),
                                             ("likeness", f"{v['likeness']:.1f} dB")), 1):
                self.scores.addWidget(label(text, "good" if m != "none" and v[key] == best[key] else "", wrap=False), i, k)
        self.scores.setColumnStretch(4, 1)
        note = "The model did not train on these photos. " if not c.get("seen") else ""
        if any(not x["scores"] for x in c["shots"]):
            note += "Photos marked “by eye” are not scored: there is no ISO 100 shot of the same view, or something moved between the two shots. "
        note += "Scores are measured against the clean ISO 100 picture of the same view. Green is the best. Numbers do not see everything, so trust your eyes first."
        if "camera" in have:
            note += " The camera's JPEG is only there to look at: its colours and contrast are the camera's own, so it has no scores."
        if c.get("made"):
            note += " There are no tripod scenes yet, so noise was added to photos kept out of training. Real high-ISO test shots are a fairer exam."
        if c.get("seen"):
            note += " There were too few photos to keep any aside, so the model has seen these before. Add more photos for a fair exam."
        self.score_note.setText(note)
        self.show_pair()
        self.viewer.zoom_to(1)  # noise can only be judged at full size

    def show_pair(self) -> None:
        c, i = self.app.state.compare, self.shot.currentData()
        if i is None:
            return
        from ..store import data_dir

        shot = c["shots"][i]
        pick = lambda box: QPixmap(str(data_dir() / "compare" / shot["pictures"].get(box.currentData(), "")))
        nr = shot.get("camera_nr")
        said = lambda box: box.currentText() + (f", noise reduction {nr}" if nr and box.currentData() == "camera" else "")
        self.viewer.show_pair(pick(self.left), pick(self.right), said(self.left), said(self.right))
        self.zoom.setText(f"{self.viewer.scale or self.viewer.fit_scale():.0%}")

    def progress(self, e: dict) -> None:
        self.bar.setRange(0, max(e["of"], 1))
        self.bar.setValue(e["at"])
        self.tell(e["text"] + "…")


class UsePage(Page):
    def __init__(self, app):
        super().__init__("Use it", "Writes your model in the form LightCraft reads, and tests it with a separate copy of LightCraft's settings. "
                         "Your own LightCraft is not touched.")
        self.app = app
        self.lightcraft = LightCraftCard(app)
        self.add(self.lightcraft)
        name = Card()
        self.name = QLineEdit(app.state.settings.get("model_name") or "My A1 II denoiser")
        self.name.setMaxLength(60)
        self.name.setAccessibleName("Name in LightCraft")
        self.name.editingFinished.connect(self.keep_name)
        name.add(label("Name in LightCraft", "h2"), self.name)
        self.add(name)
        self.result = Card()
        self.verdict = label("", "big")
        self.lines = QVBoxLayout()
        self.lines.setSpacing(5)
        self.result.add(self.verdict, self.lines)
        self.add(self.result)
        self.how = Card()
        self.where = label("", "soft")
        self.where.setTextInteractionFlags(Qt.TextSelectableByMouse)
        steps = _steps(("Open LightCraft and go to Settings ▸ AI Denoise.", "Press “Install from file…” and choose model.onnx in the folder below.",
                        "Read the note and confirm. LightCraft tests the model again.", "Press “Set as Default” next to your model.",
                        "On a photo: Edit ▸ Detail ▸ AI Denoise. Set Amount to taste. For older edits, choose your model under Denoise Method."))
        self.how.add(label("Install it in LightCraft", "h2"), steps, self.where,
                     row(button("Open the folder", self.open_folder), button("Copy the file path", self.copy_path)))
        self.how.add(label("It works on Uncompressed, Lossless Comp (L) and Compressed raws from the A1 II. Lossless M and S raws and JPEGs cannot be denoised with it.", "faint"))
        self.add(self.how)
        self.box.addStretch(1)
        self.go = button("Make and test the model", self.start, "primary")
        self.foot.addWidget(self.go)

    def keep_name(self) -> None:
        self.app.state.settings["model_name"] = self.name.text().strip() or "My A1 II denoiser"

    def start(self) -> None:
        self.keep_name()
        s = self.app.state
        self.app.after_export = None
        self.app.run("export", run=s.run_folder(s.best_run), name=s.settings["model_name"])

    def refresh(self) -> None:
        s, app = self.app.state, self.app
        busy = app.runner.task == "export"
        e = app.last_check or s.export
        self.result.setVisible(bool(e))
        good = bool(e) and e["ok"] and Path(e["folder"], "model.onnx").exists()
        self.how.setVisible(good)
        if e:
            _clear(self.lines)
            rows = [("LightCraft accepts it", e["ok"])]
            if e["ok"]:
                rows.append((f"Runs on the graphics card: {e['card']}, {e['card_ms']:.0f} ms a tile, about {max(e['seconds'], 1):.0f} s for a full 50 MP photo", True)
                            if e["on_card"] else (f"Runs on the processor only, about {time_text(e['seconds'])} a photo. {e['why']}", False))
                rows += [(f"LightCraft's test: {a}", ok) for a, ok in e["lines"]]
            elif e["why"]:
                rows.append((e["why"], False))
            for text, ok in rows:
                line = QHBoxLayout()
                line.setSpacing(10)
                line.addWidget(label("✓" if ok else "✕", "good" if ok else "bad", wrap=False), 0, Qt.AlignTop)
                line.addWidget(label(text), 1)
                self.lines.addLayout(line)
            self.verdict.setText("Your model is ready" if e["ok"] and e["on_card"] else "Your model works, but slowly" if e["ok"] else "LightCraft did not accept this model")
            self.where.setText(str(Path(e["folder"], "model.onnx")))
        missing = self.lightcraft.missing()
        self.go.setEnabled(bool(s.best_run) and not app.runner.busy and not missing)
        self.go.setText("Make it again" if good else "Make and test the model")
        set_name(self.go, "" if good else "primary")
        if busy:
            return
        if not s.best_run:
            self.tell("Train a model in step 3 first.")
        elif missing:
            self.tell("Install LightCraft first.")
        else:
            part = s.part(s.best_run)
            self.tell(f"Uses your “{PRESETS[s.best_run].name}” training" + ("." if part >= 1 else f", which is {part:.0%} done. It will get better if you let it finish."))

    def progress(self, e: dict) -> None:
        self.tell(e["text"] + "…")

    def open_folder(self) -> None:
        subprocess.Popen(["explorer", "/select,", os.path.normpath(self.where.text())])

    def copy_path(self) -> None:
        QGuiApplication.clipboard().setText(self.where.text())
        self.tell("Copied. Paste it into the file window in LightCraft.")


def ask(parent, title: str, text: str, yes: str, no: str = "Cancel") -> bool:
    b = QMessageBox(parent)
    b.setWindowTitle(title)
    b.setText(text)
    y = b.addButton(yes, QMessageBox.AcceptRole)
    n = b.addButton(no, QMessageBox.RejectRole)
    b.setDefaultButton(n)
    b.setEscapeButton(n)
    b.exec()
    return b.clickedButton() is y
