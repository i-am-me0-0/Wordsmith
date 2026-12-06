import tempfile
from pathlib import Path

COLORS = {"ok": "#15803d", "internal": "#64748b", "missing": "#b45309", "attention": "#b91c1c",
          "unchecked": "#7c3aed", "working": "#2563eb"}
GLYPH = {"ok": "✔", "internal": "●", "missing": "○", "attention": "⚠", "unchecked": "?", "working": "⟳"}

STYLE = """
* { font-family: "Segoe UI", "Inter", "Helvetica Neue", sans-serif; font-size: 13px; color: #1f2430; }
QMainWindow, QDialog { background: #f4f5f8; }
QWidget#central { background: #f4f5f8; }
QFrame#card { background: #ffffff; border: 1px solid #e2e5ea; border-radius: 10px; }
QLabel { background: transparent; }
QLabel#h1 { font-size: 17px; font-weight: 600; }
QLabel#muted { color: #6b7280; }
QLabel#section { font-weight: 600; color: #374151; font-size: 12px; }
QLabel#summary { color: #4b5563; }
QLabel#whisper_chip { font-size: 12px; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: #ffffff; border: 1px solid #d3d8df; border-radius: 6px; padding: 5px 8px;
    selection-background-color: #bfd3ff; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border: 1px solid #2563eb; }
QComboBox::drop-down { border: none; width: 22px; }
QPushButton, QToolButton {
    background: #ffffff; border: 1px solid #d3d8df; border-radius: 6px; padding: 6px 14px; }
QPushButton:hover, QToolButton:hover { background: #eef1f6; }
QPushButton:pressed, QToolButton:pressed { background: #e2e7ef; }
QPushButton:disabled, QToolButton:disabled { color: #a3a9b4; background: #f3f4f6; border-color: #e5e7eb; }
QPushButton#primary { background: #2563eb; color: #ffffff; border: 1px solid #2563eb; font-weight: 600; }
QPushButton#primary:hover { background: #1d4ed8; }
QPushButton#primary:disabled { background: #b4c8f5; border-color: #b4c8f5; color: #ffffff; }
QPushButton#danger { color: #b91c1c; }
QPushButton#danger:disabled { color: #a3a9b4; }
QPushButton[chip="true"] { border-radius: 13px; padding: 4px 12px; background: #ffffff; }
QPushButton[chip="true"]:checked { background: #e6eeff; border: 1px solid #2563eb; color: #1d4ed8; font-weight: 600; }
QToolButton::menu-indicator { image: none; width: 0px; }
QTreeWidget, QTableWidget {
    background: #ffffff; border: 1px solid #e2e5ea; border-radius: 8px;
    alternate-background-color: #fafbfc; gridline-color: #eef0f3; outline: 0; }
QTreeWidget::item { padding: 3px 2px; }
QTreeWidget::item:selected, QTableWidget::item:selected { background: #e6eeff; color: #1f2430; }
QHeaderView::section { background: #f7f8fa; border: none; border-bottom: 1px solid #e2e5ea;
    padding: 6px 8px; font-weight: 600; color: #4b5563; }
QProgressBar { background: #e4e7ed; border: none; border-radius: 5px; min-height: 10px; max-height: 10px; }
QProgressBar::chunk { background: #2563eb; border-radius: 5px; }
QPlainTextEdit#log { background: #0f172a; color: #d6dbe6; border-radius: 8px; border: none;
    font-family: Consolas, "Cascadia Mono", monospace; font-size: 12px; padding: 6px; }
QTabWidget::pane { border: 1px solid #e2e5ea; border-radius: 8px; background: #ffffff; top: -1px; }
QTabBar::tab { background: transparent; padding: 8px 16px; border: none; color: #6b7280; }
QTabBar::tab:selected { color: #1d4ed8; border-bottom: 2px solid #2563eb; font-weight: 600; }
QCheckBox { spacing: 8px; }
QSplitter::handle { background: transparent; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: #cfd4dc; border-radius: 4px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QToolTip { background: #1f2430; color: #ffffff; border: none; padding: 4px 6px; }
"""


ARROW_QSS = """
QComboBox::drop-down { border: none; width: 26px; subcontrol-origin: padding; subcontrol-position: center right; }
QComboBox::down-arrow { image: url(ARROW_URL); width: 12px; height: 12px; }
QComboBox QAbstractItemView { background: #ffffff; border: 1px solid #d3d8df; selection-background-color: #e6eeff;
    selection-color: #1f2430; outline: 0; padding: 2px; }
"""


def build_style():
    """STYLE plus a drop-down arrow drawn at start-up (QSS can only reference image files)."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
    pm = QPixmap(24, 24)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor("#6b7280"))
    pen.setWidthF(2.6)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.drawPolyline([QPointF(6, 9), QPointF(12, 15), QPointF(18, 9)])
    p.end()
    path = Path(tempfile.gettempdir()) / "subfetch_arrow.png"
    pm.save(str(path))
    return STYLE + ARROW_QSS.replace("ARROW_URL", path.as_posix())
