"""Small pieces the pages are built from."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QLayout, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from . import theme


def label(text: str = "", name: str = "", wrap: bool = True) -> QLabel:
    w = QLabel(text)
    w.setWordWrap(wrap)
    w.setTextFormat(Qt.PlainText)
    if name:
        w.setObjectName(name)
    if wrap:
        w.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
    return w


def button(text: str, on, name: str = "", tip: str = "") -> QPushButton:
    b = QPushButton(text)
    if name:
        b.setObjectName(name)
    if tip:
        b.setToolTip(tip)
    b.setCursor(Qt.PointingHandCursor)
    b.clicked.connect(lambda _=False: on())
    return b


def row(*items, gap: int = 10, stretch: bool = True) -> QHBoxLayout:
    l = QHBoxLayout()
    l.setSpacing(gap)
    for i in items:
        l.addLayout(i) if isinstance(i, QLayout) else l.addWidget(i)
    if stretch:
        l.addStretch(1)
    return l


def set_name(w: QWidget, name: str) -> None:
    """Change a widget's style name and redraw it."""
    if w.objectName() != name:
        w.setObjectName(name)
        w.style().unpolish(w)
        w.style().polish(w)


class Card(QFrame):
    def __init__(self, name: str = "card", margins: tuple[int, int, int, int] = (18, 14, 18, 14), gap: int = 8):
        super().__init__()
        self.setObjectName(name)
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(*margins)
        self.box.setSpacing(gap)

    def add(self, *items) -> "Card":
        for i in items:
            self.box.addLayout(i) if isinstance(i, QLayout) else self.box.addWidget(i)
        return self


class Page(QWidget):
    """A scrolling page with a title, one line about what it is for, and a bar at the bottom for the main action."""

    def __init__(self, title: str, lead: str):
        super().__init__()
        self.setObjectName("page")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("body")
        self.box = QVBoxLayout(body)
        self.box.setContentsMargins(36, 30, 36, 24)
        self.box.setSpacing(14)
        self.lead = label(lead, "lead")
        self.box.addWidget(label(title, "title"))
        self.box.addWidget(self.lead)
        self.box.addSpacing(4)
        area.setWidget(body)
        outer.addWidget(area, 1)
        self.area = area
        foot = QFrame()
        foot.setObjectName("foot")
        foot.setStyleSheet(f"#foot {{ background: {theme.PANEL}; border-top: 1px solid {theme.LINE}; }}")
        self.foot = QHBoxLayout(foot)
        self.foot.setContentsMargins(36, 12, 36, 12)
        self.foot.setSpacing(12)
        self.say = label("", "soft")
        self.foot.addWidget(self.say, 1)
        outer.addWidget(foot)

    def add(self, *items) -> None:
        for i in items:
            self.box.addLayout(i) if isinstance(i, QLayout) else self.box.addWidget(i)

    def tell(self, text: str, bad: bool = False) -> None:
        set_name(self.say, "bad" if bad else "soft")
        self.say.setText(text)


class Meter(QWidget):
    """A thin bar for "how many of how many", with a mark at the smallest useful number."""

    def __init__(self):
        super().__init__()
        self.have, self.goal, self.least = 0, 1, 0
        self.setFixedHeight(10)
        self.setMinimumWidth(160)

    def set(self, have: int, goal: int, least: int = 0) -> None:
        self.have, self.goal, self.least = have, max(goal, 1), least
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        r = QRectF(0, 1, self.width(), 8)
        p.setBrush(QColor(theme.RAISED))
        p.drawRoundedRect(r, 4, 4)
        part = min(self.have / self.goal, 1)
        if part > 0:
            clip = QPainterPath()
            clip.addRoundedRect(r, 4, 4)
            p.setClipPath(clip)
            p.setBrush(QColor(theme.GOOD if self.have >= self.goal else theme.ACCENT))
            p.drawRect(QRectF(0, 1, self.width() * part, 8))
            p.setClipping(False)
        if 0 < self.least < self.goal:
            p.setBrush(QColor(theme.SOFT))
            p.drawRect(QRectF(self.width() * self.least / self.goal - 0.75, 0, 1.5, 10))


class Lines(QWidget):
    """A small line chart. Series are `(name, colour, [(x, y)])`; x and y may be on a logarithmic scale."""

    def __init__(self, x_label, y_label, height: int = 210):
        super().__init__()
        self.setMinimumHeight(height)
        self.series: list = []
        self.x_label, self.y_label = x_label, y_label
        self.x_ticks: list[tuple[float, str]] = []
        self.y_ticks: list[tuple[float, str]] = []

    def show_lines(self, series, x_ticks, y_ticks) -> None:
        self.series, self.x_ticks, self.y_ticks = series, x_ticks, y_ticks
        self.setAccessibleDescription("; ".join(f"{n}: {len(v)} points" for n, _, v in series))
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        f = QFont(self.font())
        f.setPixelSize(12)
        p.setFont(f)
        area = QRectF(58, 26, max(self.width() - 58 - 130, 40), self.height() - 26 - 42)
        points = [q for _, _, v in self.series for q in v]
        if not points:
            return
        xs, ys = [q[0] for q in points] + [t for t, _ in self.x_ticks], [q[1] for q in points] + [t for t, _ in self.y_ticks]
        x0, x1, y0, y1 = min(xs), max(max(xs), min(xs) + 1e-9), min(ys), max(max(ys), min(ys) + 1e-9)
        at = lambda q: QPointF(area.left() + (q[0] - x0) / (x1 - x0) * area.width(), area.bottom() - (q[1] - y0) / (y1 - y0) * area.height())
        for v, text in self.y_ticks:
            y = at((x0, v)).y()
            p.setPen(QPen(QColor(theme.RAISED), 1))
            p.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            p.setPen(QColor(theme.SOFT))
            p.drawText(QRectF(0, y - 9, area.left() - 8, 18), Qt.AlignRight | Qt.AlignVCenter, text)
        p.setPen(QColor(theme.SOFT))
        for v, text in self.x_ticks:
            p.drawText(QRectF(at((v, y0)).x() - 40, area.bottom() + 6, 80, 16), Qt.AlignCenter, text)
        p.drawText(QRectF(area.left(), area.bottom() + 23, area.width(), 16), Qt.AlignCenter, self.x_label)
        p.drawText(QRectF(0, 0, 400, 18), Qt.AlignLeft, self.y_label)
        used: list[float] = []
        for name, colour, values in self.series:
            if not values:
                continue
            path = QPainterPath(at(values[0]))
            for q in values[1:]:
                path.lineTo(at(q))
            p.setPen(QPen(QColor(colour), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
            if len(values) <= 12:
                p.setPen(QPen(QColor(theme.BACK), 2))
                p.setBrush(QColor(colour))
                for q in values:
                    p.drawEllipse(at(q), 4.5, 4.5)
            y = at(values[-1]).y()
            while any(abs(y - u) < 15 for u in used):
                y += 15
            used.append(y)
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(area.right() + 12, y - 9, 118, 18), Qt.AlignLeft | Qt.AlignVCenter, name)


class Viewer(QWidget):
    """Two pictures of the same thing: side by side, or one over the other with a line to drag. Wheel zooms, drag moves."""

    zoomed = Signal(float)

    def __init__(self, wipe: bool = False, height: int = 380):
        super().__init__()
        self.wipe = wipe
        self.pictures = [QPixmap(), QPixmap()]
        self.names = ["", ""]
        self.scale, self.centre = 0.0, QPointF(0.5, 0.5)
        self.split = 0.5
        self._grab: tuple | None = None
        self.setMinimumHeight(height)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName("Picture comparison")

    def show_pair(self, left: QPixmap, right: QPixmap, left_name: str, right_name: str) -> None:
        if left.size() != self.pictures[0].size():
            self.scale = 0.0
            self.centre = QPointF(0.5, 0.5)
        self.pictures, self.names = [left, right], [left_name, right_name]
        self.update()

    def _panes(self) -> list[QRectF]:
        w, h = self.width(), self.height()
        return [QRectF(0, 0, w, h)] * 2 if self.wipe else [QRectF(0, 0, w / 2 - 2, h), QRectF(w / 2 + 2, 0, w / 2 - 2, h)]

    def fit_scale(self) -> float:
        s, r = self.pictures[0].size(), self._panes()[0]
        return 1.0 if s.isEmpty() else min(r.width() / s.width(), r.height() / s.height())

    def zoom_to(self, scale: float) -> None:
        """`0` fits the picture; 1 is one screen pixel per picture pixel."""
        fit = self.fit_scale()
        self.scale = 0.0 if scale <= fit * 1.001 else min(scale, 8.0)
        self._keep_inside()
        self.zoomed.emit(self.scale or fit)
        self.update()

    def _real(self) -> float:
        return (self.scale or self.fit_scale()) / self.devicePixelRatioF() if self.scale else self.fit_scale()

    def _keep_inside(self) -> None:
        s, r, k = self.pictures[0].size(), self._panes()[0], self._real()
        if s.isEmpty():
            return
        half_x, half_y = min(r.width() / k / s.width() / 2, 0.5), min(r.height() / k / s.height() / 2, 0.5)
        self.centre = QPointF(min(max(self.centre.x(), half_x), 1 - half_x), min(max(self.centre.y(), half_y), 1 - half_y))

    def _target(self, pane: QRectF, picture: QPixmap) -> QRectF:
        k = self._real()
        w, h = picture.width() * k, picture.height() * k
        return QRectF(pane.center().x() - self.centre.x() * w, pane.center().y() - self.centre.y() * h, w, h)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#141515"))
        panes = self._panes()
        if self.pictures[0].isNull():
            p.setPen(QColor(theme.FAINT))
            p.drawText(self.rect(), Qt.AlignCenter, "Pictures appear here")
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform, self._real() * self.devicePixelRatioF() < 1.5)
        line = self.width() * self.split
        for i, (pane, picture) in enumerate(zip(panes, self.pictures)):
            if picture.isNull():
                continue
            p.save()
            clip = pane if not self.wipe else (QRectF(0, 0, line, self.height()) if i == 0 else QRectF(line, 0, self.width() - line, self.height()))
            p.setClipRect(clip)
            p.drawPixmap(self._target(pane, picture), picture, QRectF(picture.rect()))
            p.restore()
        if self.wipe:
            p.setPen(QPen(QColor(theme.TEXT), 2))
            p.drawLine(QPointF(line, 0), QPointF(line, self.height()))
            p.setRenderHint(QPainter.Antialiasing)
            p.setBrush(QColor(theme.TEXT))
            p.drawEllipse(QPointF(line, self.height() / 2), 7, 7)
        for i, name in enumerate(self.names):
            if not name:
                continue
            m = p.fontMetrics().horizontalAdvance(name) + 18
            x = (10 if i == 0 else self.width() - m - 10) if self.wipe else panes[i].left() + 10
            box = QRectF(x, 10, m, 26)
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(20, 21, 21, 205))
            p.drawRoundedRect(box, 5, 5)
            p.setPen(QColor(theme.TEXT))
            p.drawText(box, Qt.AlignCenter, name)

    def wheelEvent(self, e):
        if self.pictures[0].isNull() or not self.hasFocus() and self.wipe:  # let the page scroll past the live picture
            e.ignore()
            return
        self.zoom_to((self.scale or self.fit_scale()) * 1.25 ** (e.angleDelta().y() / 120))
        e.accept()

    def mousePressEvent(self, e):
        near = self.wipe and abs(e.position().x() - self.width() * self.split) < 14
        self._grab = ("split" if near or self.wipe and not self.scale else "move", e.position(), QPointF(self.centre))
        self.mouseMoveEvent(e)

    def mouseMoveEvent(self, e):
        if not self._grab:
            if self.wipe:
                self.setCursor(Qt.SplitHCursor if abs(e.position().x() - self.width() * self.split) < 14 else Qt.OpenHandCursor if self.scale else Qt.ArrowCursor)
            return
        kind, start, centre = self._grab
        if kind == "split":
            self.split = min(max(e.position().x() / max(self.width(), 1), 0.0), 1.0)
        elif not self.pictures[0].isNull():
            k, s, d = self._real(), self.pictures[0].size(), e.position() - start
            self.centre = QPointF(centre.x() - d.x() / k / s.width(), centre.y() - d.y() / k / s.height())
            self._keep_inside()
        self.update()

    def mouseReleaseEvent(self, _):
        self._grab = None

    def mouseDoubleClickEvent(self, _):
        self.zoom_to(1.0 if self.scale != 1.0 else 0.0)

    def keyPressEvent(self, e):
        step = {Qt.Key_Left: (-0.05, 0), Qt.Key_Right: (0.05, 0), Qt.Key_Up: (0, -0.05), Qt.Key_Down: (0, 0.05)}.get(e.key())
        if e.key() in (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus):
            self.zoom_to((self.scale or self.fit_scale()) * (0.8 if e.key() == Qt.Key_Minus else 1.25))
        elif step and self.wipe and not self.scale:
            self.split = min(max(self.split + step[0], 0.0), 1.0)
            self.update()
        elif step:
            self.centre += QPointF(*step)
            self._keep_inside()
            self.update()
        else:
            super().keyPressEvent(e)

    def resizeEvent(self, _):
        self._keep_inside()
