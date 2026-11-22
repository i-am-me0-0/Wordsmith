# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportCallIssue=false, reportArgumentType=false
# (PySide6 short enum names such as Qt.UserRole work at runtime; the editor stubs only know the long forms)
"""Review dialog for advertising / link lines found in a subtitle file."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QHBoxLayout, QHeaderView, QLabel,
                               QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)


def _clock(t):
    t = max(0, int(t))
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}"


class AdReviewDialog(QDialog):
    """Every flagged line is ticked; untick the ones to keep. After exec(): .remove = cue indices to
    remove, .ignore = match strings the user does not want flagged any more."""

    def __init__(self, parent, file_name, hits):
        super().__init__(parent)
        self.setWindowTitle("Ads and links")
        self.resize(960, 520)
        self.hits = hits
        self.remove, self.ignore = [], []
        v = QVBoxLayout(self)
        intro = QLabel(f"<b>{file_name}</b><br>Tick the lines to remove. Untick any you want to keep "
                       "(for example a site that is really named in the dialogue). The original file is moved "
                       "to the removed folder first; nothing is deleted.")
        intro.setWordWrap(True)
        v.addWidget(intro)
        self.tbl = QTableWidget(len(hits), 4)
        self.tbl.setHorizontalHeaderLabels(["Remove", "Time", "Matched", "Line"])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        hd = self.tbl.horizontalHeader()
        hd.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hd.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hd.setSectionResizeMode(2, QHeaderView.Interactive)
        hd.setStretchLastSection(True)
        self.tbl.setColumnWidth(2, 190)
        for row, h in enumerate(hits):
            box = QTableWidgetItem()
            box.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            box.setCheckState(Qt.Checked)
            self.tbl.setItem(row, 0, box)
            for col, text in ((1, _clock(h.start)), (2, h.match), (3, h.text)):
                it = QTableWidgetItem(text)
                it.setToolTip(h.text if col == 3 else h.label)
                self.tbl.setItem(row, col, it)
        v.addWidget(self.tbl, 1)
        self.ignore_box = QCheckBox("Stop flagging the matches of the lines I leave unticked")
        v.addWidget(self.ignore_box)
        row = QHBoxLayout()
        b_all, b_none = QPushButton("Tick all"), QPushButton("Untick all")
        b_all.clicked.connect(lambda: self._set_all(Qt.Checked))
        b_none.clicked.connect(lambda: self._set_all(Qt.Unchecked))
        row.addWidget(b_all)
        row.addWidget(b_none)
        row.addStretch(1)
        b_cancel = QPushButton("Cancel")
        b_cancel.clicked.connect(self.reject)
        self.b_ok = QPushButton("Remove ticked lines")
        self.b_ok.setDefault(True)
        self.b_ok.clicked.connect(self._accept)
        row.addWidget(b_cancel)
        row.addWidget(self.b_ok)
        v.addLayout(row)

    def _set_all(self, state):
        for r in range(self.tbl.rowCount()):
            self.tbl.item(r, 0).setCheckState(state)

    def _accept(self):
        ticked = [r for r in range(self.tbl.rowCount()) if self.tbl.item(r, 0).checkState() == Qt.Checked]
        self.remove = [self.hits[r].index for r in ticked]
        if self.ignore_box.isChecked():
            kept = [self.hits[r].match for r in range(self.tbl.rowCount()) if r not in set(ticked)]
            self.ignore = sorted(set(kept))
        self.accept()


class AdReviewAllDialog(QDialog):
    """Every ad/link line of every video in one list, grouped by what matched. Tick a group to remove
    all its lines everywhere, or open it and untick single lines. After exec(): .chosen = [(entry, path,
    hit)] to remove, .ignore = matches to stop flagging."""

    def __init__(self, parent, groups):
        super().__init__(parent)
        from PySide6.QtWidgets import QTreeWidget, QTreeWidgetItem
        self.setWindowTitle("Ads and links - all videos")
        self.resize(1040, 600)
        self.groups = groups
        self.chosen, self.ignore = [], []
        self._rows = []                              # (group index, child item, entry, path, hit)
        v = QVBoxLayout(self)
        lines = sum(len(g["items"]) for g in groups)
        files = len({(e.key, p) for g in groups for e, p, _ in g["items"]})
        intro = QLabel(f"<b>{lines} line(s) in {files} subtitle file(s)</b>, grouped by what matched. "
                       "Untick a group to keep all its lines, or open it to untick single lines. "
                       "Originals are moved to the removed folder; nothing is deleted.")
        intro.setWordWrap(True)
        v.addWidget(intro)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Matched / line", "Lines", "Files", "Example / video"])
        self.tree.setUniformRowHeights(True)
        self.tree.header().setStretchLastSection(True)
        self.tree.setColumnWidth(0, 300)
        self.tree.setColumnWidth(1, 60)
        self.tree.setColumnWidth(2, 60)
        self._tops = []
        for gi, g in enumerate(groups):
            top = QTreeWidgetItem(self.tree, [g["match"], str(len(g["items"])),
                                              str(len({(e.key, p) for e, p, _ in g["items"]})),
                                              g["items"][0][2].text])
            top.setFlags(top.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsAutoTristate)
            top.setToolTip(3, g["items"][0][2].text)
            for e, path, h in g["items"]:
                ch = QTreeWidgetItem(top, [f"{_clock(h.start)}   {h.text}", "", "", e.path.stem])
                ch.setFlags((ch.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsAutoTristate)
                ch.setCheckState(0, Qt.Checked)
                ch.setToolTip(0, f"{path.name}\n{h.text}")
                self._rows.append((gi, ch, e, path, h))
            top.setCheckState(0, Qt.Checked)
            self._tops.append(top)
        v.addWidget(self.tree, 1)
        self.ignore_box = QCheckBox("Stop flagging the matches I left completely unticked")
        v.addWidget(self.ignore_box)
        row = QHBoxLayout()
        b_all, b_none = QPushButton("Tick all"), QPushButton("Untick all")
        b_all.clicked.connect(lambda: self._set_all(Qt.Checked))
        b_none.clicked.connect(lambda: self._set_all(Qt.Unchecked))
        row.addWidget(b_all)
        row.addWidget(b_none)
        row.addStretch(1)
        b_cancel = QPushButton("Cancel")
        b_cancel.clicked.connect(self.reject)
        self.b_ok = QPushButton("Remove ticked lines")
        self.b_ok.setDefault(True)
        self.b_ok.clicked.connect(self._accept)
        row.addWidget(b_cancel)
        row.addWidget(self.b_ok)
        v.addLayout(row)

    def _set_all(self, state):
        for top in self._tops:
            top.setCheckState(0, state)

    def _accept(self):
        self.chosen = [(e, path, h) for _, ch, e, path, h in self._rows if ch.checkState(0) == Qt.Checked]
        if self.ignore_box.isChecked():
            self.ignore = sorted(g["match"] for g, top in zip(self.groups, self._tops)
                                 if top.checkState(0) == Qt.Unchecked)
        self.accept()