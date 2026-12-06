# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportCallIssue=false, reportArgumentType=false
# (PySide6 short enum names such as Qt.UserRole work at runtime; the editor stubs only know the long forms)
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QUrl, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QDesktopServices, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QDialog, QFileDialog, QFrame, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSplitter, QTableWidget,
                               QTableWidgetItem, QToolButton, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from . import engine
from .cache import CheckCache, RejectCache
from .config import Config
from .control import RunControl
from .errors import StopRequested
from .files import find_videos
from .policy import decide, describe_tracks
from .probe import ProbeCache
from .providers import build_providers
from .qt_settings import SettingsDialog
from .qt_theme import COLORS, GLYPH, build_style
from .status import is_problem, status_kind
from .sync import describe_sync
from .transcribe import estimate_minutes
from .verify import loaded_models, unload_transcribers

FILTERS = [("all", "All"), ("attention", "Needs attention"), ("missing", "Missing"), ("ok", "OK")]


def tint(hex_color, alpha):
    """'#15803d' + alpha (0-255) -> 'rgba(21,128,61,40)' for the status chip's QSS."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


class Bus(QObject):
    """Worker threads talk to the UI only through these (queued) signals."""
    log = Signal(str)
    scan_row = Signal(object)
    scan_progress = Signal(int, int)
    scan_done = Signal(str)
    stage = Signal(str, str)
    entry_done = Signal(str)
    run_progress = Signal(int, int, str, str)
    run_done = Signal(str)
    cands = Signal(str, object)
    manual_done = Signal(str, object, str, bool)
    gen_done = Signal(str, object, str)   # entry key, Result or None, error text
    test_text = Signal(str, str)       # which ("providers"/"sync"), text
    message = Signal(str)


def muted(text="", wrap=False):
    l = QLabel(text)
    l.setObjectName("muted")
    l.setWordWrap(wrap)
    return l


def card():
    f = QFrame()
    f.setObjectName("card")
    return f


class MainWindow(QMainWindow):
    def __init__(self, auto_scan=True):
        super().__init__()
        self.setWindowTitle("Wordsmith")
        self.resize(1320, 820)
        self.cfg = Config.load()
        self.bus = Bus()
        self.entries, self.items, self.groups = {}, {}, {}
        self.providers, self.rejects, self.checks = [], None, None
        self.ctl = RunControl()
        self.busy, self.scan_root, self.filter, self.mode = False, None, "all", None
        self.manual_raw = None
        self.settings = None
        self._active_key, self._active_status = None, ""
        self.ctl.set_callbacks(
            lambda: (self.log("Paused."), self.bus.message.emit("Paused")),
            lambda: (self.log("Continuing."), self.bus.message.emit("Continuing.")))
        self._build()
        self._connect()
        self.reload_providers()
        self.refresh_folder_switch()
        self._chip_timer = QTimer(self)                # the chip follows loads/unloads made inside worker threads
        self._chip_timer.setInterval(1000)
        self._chip_timer.timeout.connect(self.refresh_whisper_chip)
        self._chip_timer.start()
        if auto_scan and Path(self.folder.text()).is_dir():
            self.scan()

    # ------------------------------------------------------------------ layout
    def _build(self):
        central = QWidget()
        central.setObjectName("central")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # header ------------------------------------------------------------
        head = card()
        h = QHBoxLayout(head)
        h.setContentsMargins(12, 10, 12, 10)
        h.setSpacing(8)
        self.folder_switch = QComboBox()
        self.folder_switch.setObjectName("folder_switch")
        self.folder_switch.setMaximumWidth(240)
        self.folder_switch.setToolTip("Switch between the folders saved in Settings, or browse for another one")
        self.folder_switch.activated.connect(self._on_folder_switch)   # activated = only when the user picks one
        self.folder = QLineEdit(self.cfg.get("general", "folder", ""))
        self.folder.setPlaceholderText("Folder with your movies / series")
        self.folder.returnPressed.connect(self.scan)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse)
        self.scan_btn = QPushButton("Scan")
        self.scan_btn.clicked.connect(self.scan)
        self.langs = QLineEdit(", ".join(self.cfg.languages()))
        self.langs.setFixedWidth(90)
        self.langs.setToolTip("Languages to fetch, e.g.  en, nl")
        gear = QPushButton("⚙  Settings")
        gear.clicked.connect(self.open_settings)
        self.whisper_chip = QLabel()
        self.whisper_chip.setObjectName("whisper_chip")
        self.refresh_whisper_chip()
        h.addWidget(QLabel("Folder"))
        h.addWidget(self.folder_switch)
        h.addWidget(self.folder, 1)
        h.addWidget(browse)
        h.addWidget(self.scan_btn)
        h.addSpacing(40)                              # separate the folder group from Settings and the status chip
        h.addWidget(self.whisper_chip)
        h.addSpacing(24)
        h.addWidget(QLabel("Languages"))
        h.addWidget(self.langs)
        h.addSpacing(4)
        h.addWidget(gear)

        root.addWidget(head)

        # body --------------------------------------------------------------
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        root.addWidget(split, 1)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(8)
        frow = QHBoxLayout()
        frow.setSpacing(6)
        self.chips = {}
        for key, text in FILTERS:
            b = QPushButton(text)
            b.setCheckable(True)
            b.setProperty("chip", True)
            b.setChecked(key == "all")
            b.clicked.connect(lambda _=False, k=key: self.set_filter(k))
            self.chips[key] = b
            frow.addWidget(b)
        frow.addStretch(1)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter…")
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(180)
        self.search.textChanged.connect(self.apply_filter)
        frow.addWidget(self.search)
        lv.addLayout(frow)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Video", "Status"])
        self.tree.setAlternatingRowColors(True)
        self.tree.setUniformRowHeights(True)
        self.tree.setIndentation(16)
        self.tree.setTextElideMode(Qt.ElideRight)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        hd = self.tree.header()
        hd.setSectionResizeMode(0, QHeaderView.Interactive)
        hd.setStretchLastSection(True)
        self.tree.setColumnWidth(0, 330)
        self.tree.itemSelectionChanged.connect(self.on_select)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self.tree_menu)
        QShortcut(QKeySequence.Copy, self.tree, activated=lambda: self.copy_text("name"),
                  context=Qt.WidgetShortcut)
        lv.addWidget(self.tree, 1)
        self.summary = QLabel("Pick a folder and press Scan.")
        self.summary.setObjectName("summary")
        lv.addWidget(self.summary)
        split.addWidget(left)

        split.addWidget(self._detail_panel())
        split.setStretchFactor(0, 5)
        split.setStretchFactor(1, 4)
        split.setSizes([760, 540])

        # controls ----------------------------------------------------------
        ctrl = card()
        c = QHBoxLayout(ctrl)
        c.setContentsMargins(12, 10, 12, 10)
        c.setSpacing(8)
        self.run_btn = QPushButton("▶  Run")
        self.run_btn.setObjectName("primary")
        self.run_btn.setToolTip("Check existing subtitles, fix problems, fetch what is missing")
        self.run_btn.clicked.connect(lambda: self.start_run("run"))
        self.pause_btn = QPushButton("⏸  Pause")
        self.pause_btn.clicked.connect(self.toggle_pause)
        self.stop_btn = QPushButton("⏹  Stop")
        self.stop_btn.setObjectName("danger")
        self.stop_btn.clicked.connect(self.stop)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setValue(0)
        self.activity = QLabel("Idle")
        self.activity.setMinimumWidth(300)
        more = QToolButton()
        more.setText("More ▾")
        more.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(more)
        menu.addAction("Resolve marked subtitles now", lambda: self.start_run("replace"))
        menu.addAction("Review ads / links in all videos…", self.review_all_ads)
        menu.addSeparator()
        menu.addAction("Open removed folder", self.open_removed)
        menu.addAction("Open log file", self.open_log)
        menu.addAction("Forget rejected / cached checks", self.forget)
        more.setMenu(menu)
        self.ads_btn = QPushButton("Ads / links")
        self.ads_btn.setToolTip("Review the advertising / link lines found in all subtitles at once, "
                                "grouped by what matched, and remove the ones you choose.")
        self.ads_btn.clicked.connect(self.review_all_ads)
        self.log_btn = QPushButton("Log")
        self.log_btn.setCheckable(True)
        self.log_btn.toggled.connect(lambda on: self.logbox.setVisible(on))
        for w in (self.run_btn, self.pause_btn, self.stop_btn):
            c.addWidget(w)
        c.addSpacing(8)
        c.addWidget(self.progress, 1)
        c.addWidget(self.activity)
        c.addWidget(self.ads_btn)
        c.addWidget(more)
        c.addWidget(self.log_btn)
        root.addWidget(ctrl)
        self.logbox = QPlainTextEdit()
        self.logbox.setObjectName("log")
        self.logbox.setReadOnly(True)
        self.logbox.setMaximumBlockCount(5000)
        self.logbox.setFixedHeight(150)
        self.logbox.hide()
        root.addWidget(self.logbox)
        self.set_run_state(False)

    def _detail_panel(self):
        panel = card()
        v = QVBoxLayout(panel)
        v.setContentsMargins(16, 14, 16, 14)
        v.setSpacing(8)
        self.d_title = QLabel("Select a video")
        self.d_title.setObjectName("h1")
        self.d_title.setWordWrap(True)
        self.d_file = muted(wrap=True)
        self.d_meta = muted(wrap=True)
        for lab in (self.d_title, self.d_file, self.d_meta):          # select / copy with the mouse
            lab.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
            lab.setCursor(Qt.IBeamCursor)
        v.addWidget(self.d_title)
        v.addWidget(self.d_file)
        v.addWidget(self.d_meta)
        v.addSpacing(6)
        s1 = QLabel("SUBTITLE FILES")
        s1.setObjectName("section")
        v.addWidget(s1)
        self.files_tbl = self._table(["File", "Lang", "Result", "Details"], [150, 50, 110, 0])
        self.files_tbl.setContextMenuPolicy(Qt.CustomContextMenu)
        self.files_tbl.customContextMenuRequested.connect(self.files_menu)
        QShortcut(QKeySequence.Delete, self.files_tbl, activated=self.remove_selected_subtitle,
                  context=Qt.WidgetShortcut)
        self.files_tbl.setMaximumHeight(150)
        self.files_tbl.setMinimumHeight(90)
        v.addWidget(self.files_tbl)
        v.addSpacing(6)
        s2 = QLabel("FIND A SUBTITLE MANUALLY")
        s2.setObjectName("section")
        v.addWidget(s2)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.b_search = QPushButton("Search")
        self.b_search.clicked.connect(self.do_search)
        self.b_dl = QPushButton("Download && check")
        self.b_dl.clicked.connect(self.do_download)
        self.b_page = QPushButton("Open page")
        self.b_page.clicked.connect(self.do_open_page)
        self.b_imp = QPushButton("Import file…")
        self.b_imp.clicked.connect(self.do_import)
        for b in (self.b_search, self.b_dl, self.b_page, self.b_imp):
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        self.cand_tbl = self._table(["Source", "Fit", "SDH", "Release", "Author"], [80, 44, 44, 0, 100])
        self.cand_tbl.cellDoubleClicked.connect(lambda *_: self.do_download())
        self.cand_tbl.setMinimumHeight(130)
        v.addWidget(self.cand_tbl, 1)
        s3 = QLabel("NOTHING USABLE FOUND?")
        s3.setObjectName("section")
        v.addWidget(s3)
        grow = QHBoxLayout()
        grow.setSpacing(6)
        self.b_gen = QPushButton("Generate with Whisper")
        self.b_gen.setToolTip("Transcribe this video's audio into a subtitle (perfectly in sync, but machine-made: "
                              "names may be misspelled, no sound effects). Replaced automatically when a real "
                              "subtitle is found.")
        self.b_gen.clicked.connect(self.do_generate)
        grow.addWidget(self.b_gen)
        grow.addStretch(1)
        s2 = QLabel("THIS VIDEO")
        s2.setObjectName("section")
        v.insertWidget(v.indexOf(s3), s2)
        orow = QHBoxLayout()
        orow.setSpacing(6)
        self.b_runone = QPushButton("Check + fetch")
        self.b_runone.setToolTip("The same as Run, but only for this video, even if it looks finished.")
        self.b_runone.clicked.connect(lambda: self.start_run("run", self.selected_keys(), True))
        self.b_chk = QPushButton("Check existing")
        self.b_chk.setToolTip("Re-check the subtitle files already next to this video (sync, text) - "
                              "nothing is downloaded or changed.")
        self.b_chk.clicked.connect(lambda: self.start_run("check", self.selected_keys()))
        orow.addWidget(self.b_runone)
        orow.addWidget(self.b_chk)
        self.b_ads = QPushButton("Review ads / links…")
        self.b_ads.setToolTip("Lines with web addresses or site names found in this video's subtitle files. "
                              "You choose which to remove; the original goes to the removed folder.")
        self.b_ads.clicked.connect(lambda: self.review_ads(self.current_entry()))
        orow.addWidget(self.b_ads)
        orow.addStretch(1)
        v.insertLayout(v.indexOf(s3), orow)
        v.addLayout(grow)
        self.d_hint = muted("Downloads are synced and verified like everything else; "
                            "a replaced file is moved to the removed folder.", wrap=True)
        v.addWidget(self.d_hint)
        # scrollable: with the log open the panel gets short; it must scroll, not draw over itself
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        scroll.viewport().setStyleSheet("background: transparent;")
        scroll.setWidget(panel)
        return scroll

    def _table(self, headers, widths):
        t = QTableWidget(0, len(headers))
        t.setHorizontalHeaderLabels(headers)
        t.verticalHeader().setVisible(False)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.SingleSelection)
        t.setAlternatingRowColors(True)
        t.setShowGrid(False)
        t.setTextElideMode(Qt.ElideRight)
        hd = t.horizontalHeader()
        hd.setStretchLastSection(False)
        for i, w in enumerate(widths):
            if w == 0:
                hd.setSectionResizeMode(i, QHeaderView.Stretch)
            else:
                hd.setSectionResizeMode(i, QHeaderView.Interactive)
                t.setColumnWidth(i, w)
        return t

    def _connect(self):
        b = self.bus
        b.log.connect(self.append_log)
        b.scan_row.connect(self.add_entry)
        b.scan_progress.connect(self.on_scan_progress)
        b.scan_done.connect(self.on_scan_done)
        b.stage.connect(self.on_stage)
        b.entry_done.connect(self.on_entry_done)
        b.run_progress.connect(self.on_run_progress)
        b.run_done.connect(self.on_run_done)
        b.cands.connect(self.on_cands)
        b.manual_done.connect(self.on_manual_done)
        b.gen_done.connect(self.on_gen_done)
        b.test_text.connect(self.on_test_text)
        b.message.connect(self.on_control_message)

    # ------------------------------------------------------------------ small helpers
    def log(self, msg):
        self.bus.log.emit(msg)

    def append_log(self, msg):
        self.logbox.appendPlainText(msg)
        try:
            with open(self.cfg.path.parent / "subfetch.log", "a", encoding="utf-8") as f:
                f.write(time.strftime("%H:%M:%S ") + msg + "\n")
        except OSError:
            pass

    def lang_list(self):
        return Config({"general": {"languages": self.langs.text()}}, self.cfg.path).languages()

    def sync_cfg(self):
        folder = self.folder.text().strip()
        self.cfg.set("general", "folder", folder)
        if folder and not self.cfg.folders():       # first run: the folder in use becomes the remembered one
            self.cfg.set("general", "folders", [folder])
        self.cfg.set("general", "languages", self.lang_list())

    def current_entry(self):
        sel = self.tree.selectedItems()
        if len(sel) == 1:
            return self.entries.get(sel[0].data(0, Qt.UserRole))
        return self.entries.get(self.tree.currentItem().data(0, Qt.UserRole)) if (
            sel and self.tree.currentItem() is not None) else None

    def selected_keys(self):
        """Keys of the selected videos (a selected folder means every video inside it), in tree order."""
        keys, seen = [], set()

        def add(item):
            key = item.data(0, Qt.UserRole)
            if key in self.entries and key not in seen:
                seen.add(key)
                keys.append(key)
            for i in range(item.childCount()):
                add(item.child(i))
        for it in self.tree.selectedItems():
            add(it)
        return keys

    def copy_text(self, what):
        e = self.current_entry()
        if e is None:
            return
        text = {"name": e.path.name, "stem": e.path.stem, "path": str(e.path), "status": e.status}[what]
        QApplication.clipboard().setText(text)
        self.activity.setText(f"Copied: {text[:70]}")

    def tree_menu(self, pos):
        item = self.tree.itemAt(pos)
        if item is None or item.data(0, Qt.UserRole) is None:
            return
        if not item.isSelected():
            self.tree.clearSelection()
            self.tree.setCurrentItem(item)
        keys = self.selected_keys()
        m = QMenu(self)
        n = len(keys)
        label = "this video" if n == 1 else f"{n} selected videos"
        a1 = m.addAction(f"Run on {label}  (check existing + fetch missing)", lambda: self.start_run("run", keys, True))
        a2 = m.addAction(f"Check existing subtitles only - {label}", lambda: self.start_run("check", keys))
        a3 = m.addAction(f"Resolve marked problems - {label}", lambda: self.start_run("replace", keys))
        a4 = m.addAction(f"Generate with Whisper - {label}", lambda: self.start_run("generate", keys))
        for a in (a1, a2, a3, a4):
            a.setEnabled(not self.busy and n > 0)
        m.addSeparator()
        m.addAction("Copy file name", lambda: self.copy_text("name"))
        m.addAction("Copy file name without extension", lambda: self.copy_text("stem"))
        m.addAction("Copy full path", lambda: self.copy_text("path"))
        m.addAction("Copy status", lambda: self.copy_text("status"))
        m.addSeparator()
        e = self.entries.get(item.data(0, Qt.UserRole))
        if e is not None:
            m.addAction("Show in folder", lambda: self.reveal(e.path))
        m.exec(self.tree.viewport().mapToGlobal(pos))

    def files_menu(self, pos):
        e = self.current_entry()
        row = self.files_tbl.rowAt(pos.y())
        if e is None or row < 0 or row >= len(e.externals):
            return
        ex = e.externals[row]
        m = QMenu(self)
        m.addAction("Copy subtitle file name", lambda: QApplication.clipboard().setText(ex.path.name))
        m.addAction("Copy full path", lambda: QApplication.clipboard().setText(str(ex.path)))
        m.addAction("Show subtitle in folder", lambda: self.reveal(ex.path))
        m.addSeparator()
        n_ads = len(e.ads.get(ex.path, []))
        if n_ads:
            m.addAction(f"Review ads / links ({n_ads} line(s))…", lambda: self.review_ads(e, ex.path))
        m.addAction("Remove subtitle (move to removed folder)…", lambda: self.remove_subtitle(ex))
        m.exec(self.files_tbl.viewport().mapToGlobal(pos))

    def review_ads(self, e, only=None):
        """Show the flagged lines of one subtitle (or of each flagged file in turn) and remove the ticked ones."""
        if self.busy:
            QMessageBox.information(self, "Busy", "Wait for the current action to finish (or press Stop).")
            return
        from .qt_ads import AdReviewDialog
        paths = [only] if only is not None else list(e.ads)
        removed = 0
        for path in paths:
            hits = e.ads.get(path)
            if not hits:
                continue
            dlg = AdReviewDialog(self, path.name, hits)
            if dlg.exec() != QDialog.Accepted:
                break
            if dlg.ignore:
                engine.ignore_matches(self.cfg, dlg.ignore)
                self.log("Will no longer flag: " + ", ".join(dlg.ignore))
            if not dlg.remove:
                continue
            try:
                removed += engine.remove_ad_lines(e, path, dlg.remove, self.cfg, self.checks, self.scan_root, self.log)
            except Exception as err:  # noqa: BLE001
                QMessageBox.warning(self, "Could not remove the lines", str(err))
                break
        if removed:
            self.activity.setText(f"Removed {removed} ad/link line(s); originals are in the removed folder")
        self.on_entry_done(e.key)

    def remove_selected_subtitle(self):
        e = self.current_entry()
        rows = self.files_tbl.selectionModel().selectedRows()
        if e is not None and rows and rows[0].row() < len(e.externals):
            self.remove_subtitle(e.externals[rows[0].row()])

    def remove_subtitle(self, ex):
        """Right-click / Delete on a subtitle file. Nothing is deleted: it is moved to the removed folder."""
        e = self.current_entry()
        if e is None:
            return
        if self.busy:
            QMessageBox.information(self, "Busy", "Wait for the current action to finish (or press Stop).")
            return
        folder = self.cfg.get("general", "removed_folder", "removed")
        if QMessageBox.question(
                self, "Remove subtitle",
                f"Move this subtitle to the '{folder}' folder?\n\n{ex.path.name}\n\n"
                "It is not deleted; you can move it back from there.") != QMessageBox.Yes:
            return
        try:
            dest = engine.remove_external(e, ex, self.cfg, self.checks, self.scan_root)
        except OSError as err:
            QMessageBox.warning(self, "Could not remove", str(err))
            return
        self.log(f"Removed {ex.path.name}" + (f" -> {dest.parent.name}/{dest.name}" if dest else ""))
        self.on_entry_done(e.key)
        self.activity.setText(f"Moved {ex.path.name} to the {folder} folder")

    def restore_rows(self):
        """Put every row back to its real status (a stage text like 'Syncing…' must never stick)."""
        for k, it in self.items.items():
            e = self.entries.get(k)
            if e is not None:
                self.style_item(it, e.status)

    def removed_dir(self):
        root = self.scan_root or Path(self.folder.text())
        return root / self.cfg.get("general", "removed_folder", "removed")

    def open_path(self, p):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def reveal(self, path):
        """Open the folder with this file selected (Explorer / Finder); elsewhere just the folder."""
        import subprocess
        import sys
        path = Path(path)
        try:
            if sys.platform == "win32" and path.exists():
                import os
                # one command-line STRING: with a list, Python wraps the whole '/select,path' argument in
                # quotes when the path has spaces, and Explorer then ignores it and opens Documents
                subprocess.Popen(f'explorer /select,"{os.path.normpath(str(path))}"')
                return
            if sys.platform == "darwin" and path.exists():
                subprocess.Popen(["open", "-R", str(path)])
                return
        except OSError:
            pass
        self.open_path(path.parent)

    def open_removed(self):
        d = self.removed_dir()
        if d.is_dir():
            self.open_path(d)
        else:
            QMessageBox.information(self, "Nothing removed yet", f"{d}\ndoes not exist yet.")

    def open_log(self):
        p = self.cfg.path.parent / "subfetch.log"
        if p.exists():
            self.open_path(p)

    def forget(self):
        if self.busy:
            return
        self.rejects.clear()
        self.checks.clear()
        self.log("Cleared the rejected-candidate list and all cached subtitle checks.")

    # ------------------------------------------------------------------ providers / settings
    def reload_providers(self):
        for p in self.providers:
            p.close()
        self.cfg = Config.load(self.cfg.path)
        self.providers = build_providers(self.cfg, self.log)
        self.rejects = RejectCache(self.cfg.path.parent / "rejected.json")
        self.checks = CheckCache(self.cfg.path.parent / "checks.json")
        self.log(f"Providers: {', '.join(p.name for p in self.providers) or 'none'}   (config: {self.cfg.path})")
        if self.cfg.get("sync", "enabled", True):
            threading.Thread(target=lambda: self.log(describe_sync(self.cfg)), daemon=True).start()

    def open_settings(self):
        if self.busy:
            QMessageBox.information(self, "Busy", "Stop the current run before changing settings.")
            return
        self.sync_cfg()
        trust_generated = self.cfg.get("external", "trust_generated", True)
        dlg = SettingsDialog(self.cfg, self)
        self.settings = dlg
        dlg.test_providers.connect(self.test_providers)
        dlg.test_sync.connect(self.test_sync)
        if dlg.exec():
            self.langs.setText(", ".join(self.cfg.languages()))
            self.reload_providers()
            self.refresh_folder_switch()
            if trust_generated != self.cfg.get("external", "trust_generated", True):
                for e in self.entries.values():
                    decision = decide(e.probe, e.externals, self.cfg)
                    e.missing, e.action, e.reason = (list(decision.missing), decision.action,
                                                     decision.reason)
                    e.status = engine.entry_status(e, self.cfg)
                    if e.key in self.items:
                        self.style_item(self.items[e.key], e.status)
                self.update_groups()
                self.refresh_summary()
                self.apply_filter()
                if self.current_entry() is not None:
                    self.on_select()
        self.settings = None

    def test_providers(self):
        self.reload_providers_quiet()

        def work():
            for p in self.providers:
                ok, msg = p.test()
                line = f"{p.name}: {'OK' if ok else 'FAILED'} - {msg}"
                self.log("Test " + line)
                self.bus.test_text.emit("providers", line)
        self.bus.test_text.emit("providers", "Testing…")
        threading.Thread(target=work, daemon=True).start()

    def reload_providers_quiet(self):
        for p in self.providers:
            p.close()
        self.providers = build_providers(self.cfg, lambda m: None)

    def test_sync(self):
        self.bus.test_text.emit("sync", "Testing…")
        threading.Thread(target=lambda: self.bus.test_text.emit("sync", describe_sync(self.cfg)),
                         daemon=True).start()

    def on_test_text(self, which, text):
        if self.settings is None:
            return
        if which == "sync":
            self.settings.sync_label.setText(text)
            return
        lab = self.settings.test_label
        lab.setText(text if text == "Testing…" or lab.text() == "Testing…" else lab.text() + "\n" + text)

    # ----------------------------------------------------------- whisper status
    def refresh_whisper_chip(self):
        """Colour the header chip by which Whisper models are resident in memory."""
        loaded = loaded_models()
        color = COLORS["ok"] if loaded else COLORS["internal"]
        if len(loaded) == 1:
            name, device, compute = loaded[0]
            label = "Whisper loaded"
            tip = (f"Whisper model {name} is in memory ({device}, {compute}).\n"
                   "It stays loaded between videos so the next one starts faster.")
        elif loaded:
            label = f"{len(loaded)} Whisper models loaded"
            tip = ("These Whisper models are in memory:\n"
                   + "\n".join(f"  • {name} ({device}, {compute})" for name, device, compute in loaded)
                   + "\nThey stay loaded between videos so the next one starts faster.")
        else:
            label = "Whisper not loaded"
            tip = ("No Whisper model is in memory right now.\n"
                   "One is loaded automatically the moment a run needs it, which is why the first "
                   "video takes longer.")
        self.whisper_chip.setText(f"●  {label}")
        self.whisper_chip.setStyleSheet(
            f"QLabel#whisper_chip {{ background: {tint(color, 22)}; border: 1px solid {tint(color, 90)};"
            f" border-radius: 9px; padding: 4px 11px; color: {color}; font-weight: 600; }}")
        self.whisper_chip.setToolTip(tip)

    # ------------------------------------------------------------------ scanning
    def refresh_folder_switch(self):
        """Rebuild the header dropdown from the folders saved in Settings."""
        current = self.folder.text().strip()
        choices = self.cfg.folders()
        if current and current not in choices:      # a folder picked with Browse… is listed too
            choices.insert(0, current)
        self.folder_switch.blockSignals(True)
        self.folder_switch.clear()
        for f in choices:
            self.folder_switch.addItem(f)
        self.folder_switch.addItem("Browse for another folder…")
        self.folder_switch.setCurrentIndex(choices.index(current) if current in choices else 0)
        self.folder_switch.blockSignals(False)

    def _on_folder_switch(self, idx):
        """A remembered folder was chosen from the dropdown: make it the active one and scan it."""
        text = self.folder_switch.itemText(idx)
        if text == "Browse for another folder…":
            self.browse()
            self.refresh_folder_switch()            # also fixes the dropdown if the dialog was cancelled
            return
        if text and text != self.folder.text().strip():
            self.folder.setText(text)
            self.sync_cfg()
            self.scan()

    def browse(self):
        d = QFileDialog.getExistingDirectory(self, "Choose the folder to scan", self.folder.text() or "")
        if d:
            self.folder.setText(d)
            self.refresh_folder_switch()
            self.scan()

    def scan(self):
        if self.busy:
            return
        folder = Path(self.folder.text().strip())
        if not folder.is_dir():
            QMessageBox.warning(self, "Folder not found", f"Can't open:\n{folder}")
            return
        self.sync_cfg()
        self.refresh_folder_switch()
        self.scan_root = folder
        self.tree.clear()
        self.entries.clear()
        self.items.clear()
        self.groups.clear()
        self.clear_detail()
        try:
            vids = find_videos(folder, self.cfg.get("general", "recursive", True),
                               self.cfg.get("general", "removed_folder", "removed"))
        except OSError as e:
            QMessageBox.critical(self, "Scan failed", str(e))
            return
        self.busy, self.mode = True, "scan"
        self.ctl.reset()
        self.set_run_state(True)
        self.progress.setMaximum(max(len(vids), 1))
        self.progress.setValue(0)
        self.activity.setText(f"Scanning {len(vids)} video(s)…")
        cfg, checks = self.cfg, self.checks
        cache = ProbeCache(cfg.path.parent / "probe_cache.json")
        warned = []

        def warn(m):
            if not warned:
                warned.append(1)
                self.log(f"WARNING: internal-subtitle check unavailable - {m}")

        def work():
            scanned = 0
            stopped = False
            try:
                for i, p in enumerate(vids):
                    self.ctl.checkpoint()
                    try:
                        self.bus.scan_row.emit(engine.scan_entry(i, p, folder, cfg, checks, cache, warn))
                    except Exception as ex:  # noqa: BLE001
                        self.log(f"Could not scan {p.name}: {type(ex).__name__}: {ex}")
                    self.bus.scan_progress.emit(i + 1, len(vids))
                    scanned = i + 1
            except StopRequested:
                stopped = True
                self.log("Scan stopped.")
            finally:
                cache.save()
                state = "Stopped" if stopped else "Scan complete"
                self.bus.scan_done.emit(f"{state} - {scanned}/{len(vids)} video(s) scanned")
        threading.Thread(target=work, daemon=True).start()

    def on_scan_progress(self, n, total):
        self.progress.setValue(n)
        self._set_activity(f"Scanning… {n}/{total}")

    def on_scan_done(self, status):
        self.busy, self.mode = False, None
        self._active_key, self._active_status = None, ""
        self.restore_rows()
        self.set_run_state(False)
        self.progress.setValue(0)
        self.activity.setText(status)
        self.refresh_summary()
        self.tree.expandAll()
        self.update_groups()
        self.apply_filter()

    # ------------------------------------------------------------------ tree
    def group_item(self, parts):
        if not parts:
            return self.tree.invisibleRootItem()
        if parts in self.groups:
            return self.groups[parts]
        parent = self.group_item(parts[:-1])
        it = QTreeWidgetItem(parent, [parts[-1], ""])
        f = it.font(0)
        f.setBold(True)
        it.setFont(0, f)
        it.setData(0, Qt.UserRole, None)
        it.setFlags(it.flags() & ~Qt.ItemIsSelectable)
        it.setExpanded(True)
        self.groups[parts] = it
        return it

    def style_item(self, item, status):
        kind = status_kind(status)
        item.setText(1, f"{GLYPH[kind]}  {status}")
        item.setForeground(1, QBrush(QColor(COLORS[kind])))
        item.setToolTip(1, status)
        item.setData(1, Qt.UserRole, kind)

    def add_entry(self, e):
        self.entries[e.key] = e
        parent = self.group_item(tuple(e.rel.parts[:-1]))
        it = QTreeWidgetItem(parent, [engine.display_name(e), ""])
        it.setData(0, Qt.UserRole, e.key)
        it.setToolTip(0, str(e.path))
        self.style_item(it, e.status)
        self.items[e.key] = it

    def update_groups(self):
        def walk(item):
            ok = bad = miss = total = 0
            for i in range(item.childCount()):
                ch = item.child(i)
                if ch.data(0, Qt.UserRole) is None:
                    o, b, m, t = walk(ch)
                else:
                    kind = ch.data(1, Qt.UserRole)
                    o, b, m, t = (kind in ("ok", "internal"), kind in ("attention", "unchecked"),
                                  kind == "missing", 1)
                ok, bad, miss, total = ok + o, bad + b, miss + m, total + t
            if item is not self.tree.invisibleRootItem():
                bits = [f"{total} videos"]
                if ok:
                    bits.append(f"{ok} ok")
                if miss:
                    bits.append(f"{miss} missing")
                if bad:
                    bits.append(f"{bad} need attention")
                item.setText(1, " · ".join(bits))
                item.setForeground(1, QBrush(QColor("#6b7280")))
            return ok, bad, miss, total
        walk(self.tree.invisibleRootItem())

    def review_all_ads(self):
        if self.busy:
            QMessageBox.information(self, "Busy", "Wait for the current action to finish (or press Stop).")
            return
        groups = engine.ad_groups(self.entries.values())
        if not groups:
            QMessageBox.information(self, "Ads and links", "No ad or link lines were found in the subtitle files.")
            return
        from .qt_ads import AdReviewAllDialog
        dlg = AdReviewAllDialog(self, groups)
        if dlg.exec() != QDialog.Accepted:
            return
        if dlg.ignore:
            engine.ignore_matches(self.cfg, dlg.ignore)
            self.log("Will no longer flag: " + ", ".join(dlg.ignore))
        removed = files = 0
        if dlg.chosen:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                removed, files = engine.apply_ad_removal(dlg.chosen, self.cfg, self.checks, self.scan_root, self.log)
            except Exception as err:  # noqa: BLE001
                QMessageBox.warning(self, "Could not remove the lines", str(err))
            finally:
                QApplication.restoreOverrideCursor()
        for k in {e.key for e, _, _ in dlg.chosen}:
            self.on_entry_done(k)
        self.refresh_summary()
        self.activity.setText(f"Removed {removed} ad/link line(s) from {files} file(s); originals are in the removed folder")
        self.log(f"=== Ads/links: removed {removed} line(s) from {files} file(s) ===")

    def refresh_summary(self):
        n_ads = engine.ad_total(self.entries.values())
        self.ads_btn.setText(f"Ads / links ({n_ads})" if n_ads else "Ads / links")
        self.ads_btn.setEnabled(n_ads > 0 and not self.busy)
        kinds = [status_kind(e.status) for e in self.entries.values()]
        n = len(kinds)
        self.summary.setText(
            f"{n} videos  ·  {sum(k in ('ok', 'internal') for k in kinds)} ok  ·  "
            f"{kinds.count('missing')} missing  ·  "
            f"{sum(k in ('attention', 'unchecked') for k in kinds)} need attention")

    def set_filter(self, key):
        self.filter = key
        for k, b in self.chips.items():
            b.setChecked(k == key)
        self.apply_filter()

    def apply_filter(self, *_):
        text = self.search.text().strip().lower()

        def visible(item):
            if item.data(0, Qt.UserRole) is None:
                show = False
                for i in range(item.childCount()):
                    show |= visible(item.child(i))
                item.setHidden(not show)
                return show
            kind = item.data(1, Qt.UserRole)
            ok = (self.filter == "all"
                  or (self.filter == "attention" and kind in ("attention", "unchecked", "missing"))
                  or (self.filter == "missing" and kind == "missing")
                  or (self.filter == "ok" and kind in ("ok", "internal")))
            if ok and text:
                ok = text in item.text(0).lower() or text in item.toolTip(0).lower()
            item.setHidden(not ok)
            return ok
        for i in range(self.tree.topLevelItemCount()):
            visible(self.tree.topLevelItem(i))

    # ------------------------------------------------------------------ detail panel
    def clear_detail(self):
        self.d_title.setText("Select a video")
        self.d_file.setText("")
        self.d_meta.setText("")
        self.files_tbl.setRowCount(0)
        self.fill_cands(engine.Entry('', Path(), Path(), None))
        self.set_detail_buttons()

    def on_select(self):
        e = self.current_entry()
        if e is None:
            self.clear_detail()
            return
        self.d_title.setText(engine.display_name(e) if e.media.kind == "movie" else
                             f"{e.media.title} · {engine.display_name(e)}")
        self.d_file.setText(e.path.name)
        meta = []
        if e.probe:
            if e.probe.duration:
                meta.append(f"{e.probe.duration / 60:.0f} min")
            if e.probe.audio:
                meta.append("audio: " + ", ".join(a.lang or "und" for a in e.probe.audio))
            meta.append("internal subs: " + (describe_tracks(e.probe.subs) if e.probe.subs else "none"))
        meta.append(f"status: {e.status}")
        self.d_meta.setText("  ·  ".join(meta))
        self.fill_files(e)
        self.fill_cands(e)
        self.set_detail_buttons()

    def fill_files(self, e):
        by_path = {r.path: r for r in e.check_results}
        self.files_tbl.setRowCount(len(e.externals))
        stem = e.path.stem
        for row, ex in enumerate(e.externals):
            r = by_path.get(ex.path)
            if ex.generated:
                res, det, kind = "Generated", "made by Whisper from the audio; replaced when a real subtitle is found", "unchecked"
            elif ex.forced:
                res, det, kind = "forced", "forced-only track, ignored", "internal"
            elif r is None:
                res, det, kind = "not checked", "", "unchecked"
            else:
                res = {"ok": "OK", "out_of_sync": "Out of sync", "bad": "Bad", "unchecked": "Unchecked"}[r.status]
                kind = {"ok": "ok", "out_of_sync": "attention", "bad": "attention", "unchecked": "unchecked"}[r.status]
                det = r.detail
                if r.ratio is not None:
                    det += f"   (match {r.ratio:.2f}, {r.n_cues} lines)" if r.n_cues else f"   (match {r.ratio:.2f})"
            if ex.path in e.ads:
                det += f"   ⚠ {len(e.ads[ex.path])} ad/link line(s)"
            vals = [ex.path.name[len(stem):] or ex.path.name, ex.lang or "?", f"{GLYPH[kind]}  {res}", det]
            for col, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setToolTip(v)
                if col == 2:
                    it.setForeground(QBrush(QColor(COLORS[kind])))
                self.files_tbl.setItem(row, col, it)

    def fill_cands(self, e):
        cands = e.cands or []
        if not cands:
            self.cand_tbl.clearSpans()
            self.cand_tbl.setRowCount(1)
            self.cand_tbl.setSpan(0, 0, 1, 5)
            it = QTableWidgetItem("No results yet - press Search to look for this video")
            it.setFlags(Qt.NoItemFlags)
            it.setTextAlignment(Qt.AlignCenter)
            it.setForeground(QBrush(QColor("#8b93a1")))
            self.cand_tbl.setItem(0, 0, it)
            return
        self.cand_tbl.clearSpans()
        self.cand_tbl.setRowCount(len(cands))
        for row, c in enumerate(cands):
            for col, v in enumerate([c.provider, str(c.fit), "✔" if c.hi else "", c.name, c.author]):
                it = QTableWidgetItem(v)
                it.setToolTip(v)
                self.cand_tbl.setItem(row, col, it)
        if cands:
            self.cand_tbl.selectRow(0)

    def set_detail_buttons(self):
        on = (self.current_entry() is not None) and not self.busy
        for b in (self.b_search, self.b_imp, self.b_gen, self.b_runone, self.b_chk):
            b.setEnabled(on)
        cur = self.current_entry()
        self.b_ads.setEnabled(on and bool(cur and cur.ads))
        has = on and bool(cur and cur.cands)
        self.b_dl.setEnabled(has)
        self.b_page.setEnabled(has)

    def picked_cand(self):
        e = self.current_entry()
        rows = self.cand_tbl.selectionModel().selectedRows() if e and e.cands else []
        return (e, e.cands[rows[0].row()]) if rows else (e, None)

    # ------------------------------------------------------------------ manual actions
    def do_search(self):
        e = self.current_entry()
        if e is None or self.busy:
            return
        self.activity.setText("Searching…")
        ctl = RunControl()

        def work():
            try:
                cands = engine.search_entry(e, self.providers, self.cfg, ctl, self.log)
                self.bus.cands.emit(e.key, cands)
            except Exception as ex:  # noqa: BLE001
                self.log(f"Search failed: {ex}")
                self.bus.cands.emit(e.key, [])
        threading.Thread(target=work, daemon=True).start()

    def on_cands(self, key, cands):
        self.activity.setText(f"{len(cands)} candidate(s)" if cands else "Nothing found")
        e = self.current_entry()
        if e is not None and e.key == key:
            self.fill_cands(e)
            self.set_detail_buttons()

    def do_open_page(self):
        _, c = self.picked_cand()
        if c and c.page:
            QDesktopServices.openUrl(QUrl(c.page))
        elif c:
            QMessageBox.information(self, "No page", "This result has no page link.")

    def do_download(self):
        e, c = self.picked_cand()
        if e is None or c is None or self.busy:
            return
        self.run_manual(e, c, engine.primary_lang(e, self.cfg), False)

    def do_import(self):
        e = self.current_entry()
        if e is None or self.busy:
            return
        dl = Path.home() / "Downloads"
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose the downloaded subtitle (zip or srt)", str(dl) if dl.is_dir() else "",
            "Subtitle or zip (*.zip *.srt *.ass *.ssa *.vtt);;All files (*)")
        if path:
            self.run_manual(e, Path(path).read_bytes(), engine.primary_lang(e, self.cfg), False)

    def run_manual(self, e, what, lang, force):
        self.busy, self.mode = True, "manual"
        self.set_run_state(True, can_stop=True)
        self.ctl.reset()
        self.progress.setMaximum(0)             # busy indicator
        self.activity.setText("Downloading, syncing and checking…")

        def work():
            try:
                with self.ctl.defer_pause():
                    res = engine.manual_entry(e, self.providers, self.cfg, self.ctl, self.log,
                                              lambda s: self.bus.stage.emit(e.key, s), what, lang,
                                              self.checks, self.scan_root, force)
                self.manual_raw = res.raw
            except StopRequested:
                self.log("Stopped.")
                res = None
            except Exception as ex:  # noqa: BLE001
                self.log(f"Download failed: {ex}")
                res = None
            finally:
                unload_transcribers()
            self.bus.manual_done.emit(e.key, res, lang, force)
        threading.Thread(target=work, daemon=True).start()

    def on_manual_done(self, key, res, lang, forced):
        self.busy, self.mode = False, None
        self.set_run_state(False)
        self.progress.setMaximum(1)
        self.progress.setValue(0)
        e = self.entries.get(key)
        if e is not None and key in self.items:
            self.style_item(self.items[key], e.status)          # undo 'Syncing…' whatever happened
        if res is None or e is None:
            self.activity.setText("Idle")
            return
        if res.status == "Rejected" and not forced:
            ans = QMessageBox.question(
                self, "Subtitle failed the checks",
                f"This subtitle did not pass:\n\n{res.detail}\n\n"
                "Save it anyway? It will be marked as unchecked.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            self.activity.setText("Idle")
            if ans == QMessageBox.Yes:
                self.run_manual(e, self.manual_raw, lang, True)
            return
        self.on_entry_done(key)
        self.activity.setText(res.status if res.status != "Rejected" else "Rejected")

    # ------------------------------------------------------------------ generate with Whisper
    def do_generate(self):
        e = self.current_entry()
        if e is None or self.busy:
            return
        lang = engine.primary_lang(e, self.cfg)
        model = self.cfg.get("transcribe", "whisper_model", "medium")
        dur = e.probe.duration if e.probe and e.probe.duration else 0
        dev = str(self.cfg.get("verify", "device", "auto")).lower()
        mins = estimate_minutes(dur, model, "cpu" if dev == "cpu" else "cuda") if dur else None
        have_real = any(x.lang == lang and not x.generated and not x.forced for x in e.externals)
        text = (f"Generate a [{lang}] subtitle for\n{e.path.name}\nfrom its audio with Whisper '{model}'?\n\n"
                + (f"Estimated time: about {mins:.0f} min (rough guess; GPU).\n" if mins else "")
                + "The GPU is busy meanwhile; Stop cancels.\n\n"
                f"Saved as ...{lang}.whisper.srt. It is a machine transcription: perfectly in sync, but names "
                "may be misspelled and there are no sound-effect cues. It is replaced automatically when a real "
                "subtitle is found.")
        if have_real:
            text += f"\n\nNote: this video already has a real [{lang}] subtitle."
        if QMessageBox.question(self, "Generate with Whisper", text) != QMessageBox.Yes:
            return
        self.busy, self.mode = True, "generate"
        self.ctl.reset()
        self.set_run_state(True, can_stop=True)
        self.progress.setMaximum(0)
        self.activity.setText("Generating subtitle…")

        def work():
            res, err = None, ""
            try:
                with self.ctl.defer_pause():
                    res = engine.transcribe_entry(e, self.cfg, self.ctl, self.log,
                                                  lambda s: self.bus.stage.emit(e.key, s), lang,
                                                  self.checks, self.scan_root)
            except StopRequested:
                self.log("Stopped.")
            except Exception as ex:  # noqa: BLE001
                self.log(f"Generating failed: {type(ex).__name__}: {ex}")
                err = str(ex)
            finally:
                unload_transcribers()
            self.bus.gen_done.emit(e.key, res, err)
        threading.Thread(target=work, daemon=True).start()

    def on_gen_done(self, key, res, err):
        self.busy, self.mode = False, None
        self.set_run_state(False)
        self.progress.setMaximum(1)
        self.progress.setValue(0)
        e = self.entries.get(key)
        if e is not None and key in self.items:
            self.style_item(self.items[key], e.status)          # never leave 'Transcribing 40%…' behind
        if res is None:
            self.activity.setText("Idle" if not err else f"Generating failed: {err[:80]}")
            if err:
                QMessageBox.warning(self, "Generating failed", err)
            return
        self.on_entry_done(key)
        self.activity.setText(res.status)

    # ------------------------------------------------------------------ run / pause / stop
    def set_run_state(self, running, can_stop=True):
        self.refresh_whisper_chip()                   # runs start/stop are when models get loaded or freed
        self.run_btn.setEnabled(not running)
        self.scan_btn.setEnabled(not running)
        self.pause_btn.setEnabled(running and self.mode in ("run", "replace", "check", "generate", "scan"))
        if self.ctl.paused:
            self.pause_btn.setText("⏯  Continue")
        elif self.ctl.pause_requested:
            self.pause_btn.setText("⏳  Pausing…")
        else:
            self.pause_btn.setText("⏸  Pause")
        self.pause_btn.setEnabled(self.pause_btn.isEnabled() and not self.ctl.stopped)
        self.stop_btn.setEnabled(running and can_stop)
        self.ads_btn.setEnabled(not running and engine.ad_total(getattr(self, "entries", {}).values()) > 0)
        self.set_detail_buttons()

    def toggle_pause(self):
        if self.ctl.pause_requested:
            self.ctl.resume()
            self.set_run_state(True)
            self._set_activity("Continuing…")
        else:
            self.ctl.pause()
            self.set_run_state(True)
            self._set_activity("Pausing after the current step…")

    def stop(self):
        self.ctl.stop()
        self.set_run_state(True)
        self.activity.setText("Stopping after the current step…")

    def _set_activity(self, text):
        if self.ctl.stopped:
            text = "Stopping after the current step…"
        elif self.ctl.pause_requested:
            text = "Paused" if self.ctl.paused else "Pausing after the current step…"
        self.activity.setText(text)

    def on_control_message(self, message):
        if message == "Paused":
            if self._active_key in self.items:
                self.style_item(self.items[self._active_key], "Paused")
            self._set_activity("Paused")
            self.set_run_state(True)
        else:
            if self._active_key in self.items and self._active_status:
                self.style_item(self.items[self._active_key], self._active_status)
            self._set_activity("Continuing…")
            self.set_run_state(True)

    def start_run(self, mode, keys=None, force=False):
        """mode: run (check + fix + fetch) | replace (resolve marked) | check (re-check existing files only).
        keys = only these videos (the selection); force = run even if the video looks finished."""
        if self.busy:
            return
        cfg = self.cfg
        pool = {k: self.entries[k] for k in keys if k in self.entries} if keys is not None else self.entries
        if mode == "run":
            todo = [k for k, e in pool.items() if force or engine.needs_run(e, cfg)]
            need_providers = any(self.entries[k].missing or force for k in todo)
        elif mode == "check":
            todo = [k for k, e in pool.items() if any(not x.forced and not x.generated for x in e.externals)]
            need_providers = False
        elif mode == "generate":
            todo = list(pool)
            need_providers = False
        else:
            todo = [k for k, e in pool.items() if e.problems()]
            need_providers = any(r.status == "bad" for k in todo for r in self.entries[k].problems())
        if need_providers and not any(p.enabled for p in self.providers):
            QMessageBox.warning(self, "No providers", "No usable providers. Open Settings and add a key or login.")
            return
        if not todo:
            QMessageBox.information(self, "Nothing to do", "No videos are waiting for this action.")
            return
        if mode == "generate":
            model = cfg.get("transcribe", "whisper_model", "medium")
            mins = sum(estimate_minutes(self.entries[k].probe.duration, model, "cpu" if str(
                cfg.get("verify", "device", "auto")).lower() == "cpu" else "cuda")
                for k in todo if self.entries[k].probe and self.entries[k].probe.duration)
            have = sum(1 for k in todo if any(not x.generated and not x.forced and x.lang == engine.primary_lang(
                self.entries[k], cfg) for x in self.entries[k].externals))
            text = (f"Generate a subtitle from the audio with Whisper '{model}' for {len(todo)} video(s)?\n\n"
                    + (f"Roughly {mins:.0f} min in total on the GPU (less where a transcript was already made).\n"
                       if mins else "")
                    + "Stop cancels. Saved as ...whisper.srt next to each video and replaced automatically "
                      "when a real subtitle is found."
                    + (f"\n\nNote: {have} of them already have a real subtitle." if have else ""))
            if QMessageBox.question(self, "Generate with Whisper", text) != QMessageBox.Yes:
                return
        if mode == "replace" and keys is None and QMessageBox.question(
                self, "Resolve marked subtitles",
                f"{len(todo)} video(s) have bad or out-of-sync subtitles.\n\nOut-of-sync ones are re-timed, "
                "bad ones are moved to the removed folder and replaced by a verified download. "
                "Nothing is deleted. Continue?") != QMessageBox.Yes:
            return
        self.sync_cfg()
        self.busy, self.mode = True, mode
        self.ctl.reset()
        self.set_run_state(True)
        total = len(todo)
        self.progress.setMaximum(total)
        self.progress.setValue(0)
        delay = float(cfg.get("general", "request_delay", 0.6))
        root = self.scan_root
        title = {"run": "Check + fetch", "check": "Check existing", "replace": "Resolve marked",
                 "generate": "Generate with Whisper"}[mode]
        self.log(f"=== {title}: {total} video(s) ===")

        def work():
            done = 0
            stopped = False
            try:
                for n, key in enumerate(todo, 1):
                    self.ctl.checkpoint(before_pause=unload_transcribers)
                    e = self.entries[key]
                    self.bus.run_progress.emit(n - 1, total, key, engine.display_name(e))
                    with self.ctl.defer_pause():
                        try:
                            engine.run_entry(e, mode, self.providers, cfg, self.ctl, self.log,
                                             lambda s, k=key: self.bus.stage.emit(k, s), self.rejects,
                                             self.checks, root)
                        except StopRequested:
                            raise
                        except Exception as ex:  # noqa: BLE001
                            self.log(f"ERROR on {engine.display_name(e)}: {type(ex).__name__}: {ex}")
                            e.status = f"Error: {ex}"[:90]
                        done = n
                        self.bus.entry_done.emit(key)
                        self.bus.run_progress.emit(n, total, "", engine.display_name(e))
                        self.ctl.sleep(delay)
            except StopRequested:
                stopped = True
                self.log("Stopped by user.")
            finally:
                state = "Stopped" if stopped else "Finished"
                unload_transcribers()
                self.bus.run_done.emit(f"{state} - {done}/{total} processed")
        threading.Thread(target=work, daemon=True).start()

    def on_run_progress(self, n, total, key, label):
        self.progress.setValue(n)
        self._set_activity(f"{n}/{total}  ·  {label}")
        self._active_key = key or None
        self._active_status = label + "…" if key else ""

    def on_stage(self, key, text):
        it = self.items.get(key)
        e = self.entries.get(key)
        status = text if text.endswith("…") else text + "…"
        self._active_key, self._active_status = key, status
        if it is not None:
            if not self.ctl.pause_requested and not self.ctl.stopped:
                self.style_item(it, status)
            if e is not None and self.busy:
                self._set_activity(f"{engine.display_name(e)}  ·  {text}")

    def on_entry_done(self, key):
        e, it = self.entries.get(key), self.items.get(key)
        if e is None or it is None:
            return
        self.style_item(it, e.status)
        self.update_groups()
        self.refresh_summary()
        self.apply_filter()
        cur = self.current_entry()
        if cur is not None and cur.key == key:
            self.on_select()

    def on_run_done(self, text):
        self.busy, self.mode = False, None
        self._active_key, self._active_status = None, ""
        self.restore_rows()
        self.update_groups()
        self.apply_filter()
        self.set_run_state(False)
        self.activity.setText(text)
        self.log(f"=== {text} ===")
        self.refresh_summary()

    # ------------------------------------------------------------------ window
    def closeEvent(self, ev):
        self.ctl.stop()
        self.sync_cfg()
        self.cfg.save()
        for p in self.providers:
            p.close()
        ev.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(build_style())
    w = MainWindow()
    w.show()
    sys.exit(app.exec())