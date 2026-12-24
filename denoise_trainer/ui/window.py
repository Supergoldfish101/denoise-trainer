"""The main window: the five steps on the left, the chosen one on the right."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QSize, Qt, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QFrame, QHBoxLayout, QMainWindow, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from ..store import read_json
from . import theme
from .pages import ComparePage, PhotosPage, PreparePage, TrainPage, UsePage, ask
from .runner import Runner
from .state import State
from .widgets import label

STEPS = ("Photos", "Prepare", "Train", "Compare", "Use it")


class StepButton(QPushButton):
    def __init__(self, i: int, on):
        super().__init__()
        self.setObjectName("step")
        self.setCheckable(True)
        self.setAutoExclusive(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(62)
        l = QHBoxLayout(self)
        l.setContentsMargins(17, 0, 12, 0)
        l.setSpacing(13)
        self.mark = label(str(i + 1), "", wrap=False)
        self.mark.setFixedSize(26, 26)
        self.mark.setAlignment(Qt.AlignCenter)
        words = QVBoxLayout()
        words.setSpacing(0)
        words.addStretch(1)
        self.line = label("", "faint", wrap=False)
        words.addWidget(label(STEPS[i], "h2", wrap=False))
        words.addWidget(self.line)
        words.addStretch(1)
        l.addWidget(self.mark)
        l.addLayout(words, 1)
        for w in (self.mark, self.line):
            w.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.number = str(i + 1)
        self.setAccessibleName(STEPS[i])
        self.clicked.connect(lambda _=False: on(i))

    def show_state(self, text: str, done: bool) -> None:
        self.line.setText(text)
        self.setAccessibleDescription(text)
        self.mark.setText("✓" if done else self.number)
        self.mark.setStyleSheet(f"border-radius: 13px; background: {theme.GOOD if done else theme.RAISED}; color: {theme.BACK if done else theme.SOFT}; font-weight: 600;")


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Denoise Trainer")
        self.setWindowIcon(QIcon(str(theme.ICON)))
        self.setMinimumSize(QSize(980, 680))
        self.resize(1240, 860)
        self.state = State()
        self.stale = False  # folders changed since the last look
        self.after_export = None
        self.last_check: dict | None = None
        self.runner = Runner(self)
        self.runner.event.connect(self._event)
        self.runner.ended.connect(self._ended)
        rail = QFrame()
        rail.setObjectName("rail")
        rail.setFixedWidth(236)
        side = QVBoxLayout(rail)
        side.setContentsMargins(0, 22, 0, 16)
        side.setSpacing(2)
        brand = label("Denoise Trainer", "brand")
        brand.setContentsMargins(20, 0, 20, 0)
        camera = label("for the Sony A1 II", "faint")
        camera.setContentsMargins(20, 0, 20, 0)
        side.addWidget(brand)
        side.addWidget(camera)
        side.addSpacing(20)
        self.steps = [StepButton(i, self.go) for i in range(5)]
        for b in self.steps:
            side.addWidget(b)
        side.addStretch(1)
        self.pages = [PhotosPage(self), PreparePage(self), TrainPage(self), ComparePage(self), UsePage(self)]
        self.stack = QStackedWidget()
        for p in self.pages:
            self.stack.addWidget(p)
        middle = QWidget()
        l = QHBoxLayout(middle)
        l.setContentsMargins(0, 0, 0, 0)
        l.setSpacing(0)
        l.addWidget(rail)
        l.addWidget(self.stack, 1)
        self.setCentralWidget(middle)
        self.refresh()
        self.go(self._first_open_step())

    def _first_open_step(self) -> int:
        s = self.state
        if s.export.get("ok"):
            return 4
        if any(s.part(k) > 0 for k in s.runs) or s.prepared:
            return 2
        return 1 if s.scanned and not s.photos.get("problem") else 0

    ask = ask

    def go(self, i: int) -> None:
        self.steps[i].setChecked(True)
        self.stack.setCurrentIndex(i)
        page = self.pages[i]
        page.refresh()
        if hasattr(page, "enter"):
            QTimer.singleShot(0, page.enter)

    def run(self, task: str, **args) -> None:
        if self.runner.start(task, **args):
            self.refresh()

    def refresh(self) -> None:
        for p in self.pages:
            p.refresh()
        s, task = self.state, self.runner.task
        clean, dark = len(s.files("clean")), len(s.files("dark"))
        best = s.best_run
        part = max((s.part(k) for k in s.runs), default=0)
        now = self.pages[2].now
        training = f"{now.get('samples', 0) / max(now.get('total', 1), 1):.0%}" if task == "train" else ""
        words = (
            ("Looking…" if task == "scan" else f"{clean} clean, {dark} lens-cap" if s.scanned and s.settings["folders"] else "Start here", bool(clean) and not self.stale),
            ("Working…" if task == "prepare" else "Ready" if s.prepared else "Needs photos" if not clean else "To do", s.prepared),
            (f"Training, {training}" if task == "train" else "Finished" if part >= 1 else f"Paused at {s.part(best):.0%}" if best else "To do", part >= 1),
            ("Working…" if task == "compare" else "Done" if s.compare else "To do", bool(s.compare)),
            ("Testing…" if task == "export" else "Ready to install" if s.export.get("ok") else "To do", bool(s.export.get("ok"))),
        )
        for b, w in zip(self.steps, words):
            b.show_state(*w)

    def _event(self, e: dict) -> None:
        task = self.runner.task
        if e["event"] == "progress":
            page = {"scan": 0, "prepare": 1, "speed": 2, "compare": 3, "export": 3 if self.after_export else 4}.get(e["what"])
            if page is not None:
                self.pages[page].progress(e)
        elif task == "train":
            self.pages[2].event_in(e)
            if e["event"] == "status":
                self.steps[2].show_state(f"Training, {e['samples'] / max(e['total'], 1):.0%}", False)

    def _ended(self, task: str, last: dict) -> None:
        self.state.reload()
        good = last["event"] == "finished"
        if task == "scan" and good and not last.get("stopped"):
            self.stale = False
        if task == "train":
            self.pages[2].now = {}
        then, self.after_export = self.after_export, None
        if task == "export":
            self.last_check = last.get("check") if good else None
        self.refresh()
        page = {"scan": 0, "prepare": 1, "speed": 2, "train": 2, "compare": 3, "export": 3 if then else 4}[task]
        if not good:
            self.pages[page].tell(last["text"], True)
        elif task == "export" and then:
            if last["check"]["ok"]:
                then(True)
            else:
                self.pages[3].tell(f"LightCraft did not accept the model: {last['check']['why']}", True)
        elif task == "prepare" and not last.get("stopped"):
            self.state.speed = {}

    def changeEvent(self, e) -> None:
        super().changeEvent(e)
        if e.type() == QEvent.ActivationChange and self.isActiveWindow():  # LightCraft may have been installed meanwhile
            for p in (self.pages[3], self.pages[4]):
                if p.lightcraft.isVisibleTo(p):
                    p.refresh()

    def closeEvent(self, e) -> None:
        if self.runner.task == "train":
            if not ask(self, "Stop training?", "Training is running. Closing the app saves it first, and you can resume later.", "Save and close", "Keep training"):
                e.ignore()
                return
        if self.runner.busy:
            self.runner.stop()
            self.runner.wait(60_000)
        e.accept()


def main() -> int:
    import sys

    from PySide6.QtWidgets import QApplication

    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("DenoiseTrainer.App")  # its own taskbar button
    app = QApplication(sys.argv)
    theme.apply(app)
    w = Window()
    w.show()
    return app.exec()
