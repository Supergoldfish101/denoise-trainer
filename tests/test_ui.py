"""The window, opened for real but off screen, with the real background worker."""

import os
import time

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from denoise_trainer import lightcraft  # noqa: E402
from denoise_trainer.ui import theme, window  # noqa: E402


@pytest.fixture
def w(tmp_path, monkeypatch):
    monkeypatch.setenv("DENOISE_TRAINER_DATA", str(tmp_path / "data"))
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    win = window.Window()
    win.show()
    yield win
    win.runner.stop()
    win.runner.wait(20_000)
    win.close()


def idle(w, seconds=60):
    end = time.monotonic() + seconds
    while w.runner.busy and time.monotonic() < end:
        QApplication.processEvents(QEventLoop.AllEvents, 50)
    assert not w.runner.busy, "the worker did not finish"


def test_a_new_user_is_led_to_the_first_step(w):
    assert w.stack.currentIndex() == 0 and "Add a folder" in w.pages[0].say.text()
    for i in range(5):
        w.go(i)
        assert w.pages[i].say.text(), "every page says what to do next"
    assert not w.pages[1].go.isEnabled() and not w.pages[2].main.isEnabled() and not w.pages[3].go.isEnabled() and not w.pages[4].go.isEnabled()


def test_photos_then_prepare(w, photo_set):
    p = w.pages[0]
    p.use_folder(str(photo_set[0]))
    idle(w)
    assert "ready" in p.say.text() and p.next.isVisible() and p.table.rowCount() == 6
    p.next.click()
    assert w.stack.currentIndex() == 1
    w.pages[1].go.click()
    idle(w)
    assert "Ready to train" in w.pages[1].say.text() and w.state.prepared
    # a changed folder list asks for a new look
    w.pages[0].change(0, role="clean")
    assert w.stale and not w.pages[1].next.isVisible()


def test_a_failure_is_shown_in_words(w):
    w.run("prepare")
    idle(w)
    assert "a few clean photos" in w.pages[1].say.text() and w.pages[1].say.objectName() == "bad"


def test_a_folder_that_is_gone_does_not_break_it(w, tmp_path):
    w.pages[0].use_folder(str(tmp_path / "not here"))
    idle(w)
    assert w.pages[0].say.text()


def test_without_lightcraft_the_app_says_where_to_get_it(w, tmp_path, monkeypatch):
    monkeypatch.delenv("LIGHTCRAFT_CLI", raising=False)
    monkeypatch.setattr(lightcraft, "PLACES", ())
    monkeypatch.setattr(lightcraft.shutil, "which", lambda name: None)
    for i in (3, 4):
        w.go(i)
        card = w.pages[i].lightcraft
        assert card.isVisible() and not w.pages[i].go.isEnabled()
    card.use_folder(str(tmp_path))  # not in there
    assert card.isVisible() and card.note.isVisible() and lightcraft.find_cli() is None
    (tmp_path / "LightCraft").mkdir()
    (tmp_path / "LightCraft" / lightcraft.CLI).write_bytes(b"")
    card.use_folder(str(tmp_path))  # one level down, as in the portable ZIP
    assert lightcraft.find_cli() == tmp_path / "LightCraft" / lightcraft.CLI
    assert not any(w.pages[i].lightcraft.isVisible() for i in (3, 4))


def test_an_old_choice_that_is_gone_does_not_break_it(w):
    w.state.settings["preset"] = "full"  # the large model of the first versions
    w.go(2)
    assert w.state.best_run is None and window.TrainPage(w).key == "quick"
