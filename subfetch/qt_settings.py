# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportCallIssue=false, reportArgumentType=false
# (PySide6 short enum names such as Qt.UserRole work at runtime; the editor stubs only know the long forms)
from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtGui import QDoubleValidator, QIntValidator
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QFrame,
                               QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QSizePolicy,
                               QTabWidget, QVBoxLayout, QWidget)

# (section, key, label, kind, extra, help)
GENERAL = [
    ("general", "folders", "Switcher folders", "folders", None,
     "Up to two folders the dropdown at the top of the window can switch between. Leave the second blank "
     "if you only work in one. You can always browse for a folder that is not on this list."),
    ("general", "languages", "Languages", "list", None, "2-letter codes, comma separated (en, nl). Only these are fetched."),
    ("general", "recursive", "Include subfolders", "bool", None, ""),
    ("general", "prefer_hi", "Prefer hearing-impaired (SDH)", "bool", None, ""),
    ("general", "max_candidates_per_video", "Candidates to test per video", "int", (1, 40), "Duplicates and failed downloads don't count."),
    ("general", "removed_folder", "Folder for removed subtitles", "text", None, "Created inside the folder you scan. Files are moved there, never deleted."),
]
EXISTING = [
    ("internal", "policy", "Internal subtitle tracks", "combo", ["any", "target", "never"],
     "any = skip the video if the mkv has any subtitle track. target = only a track in a wanted language; "
     "an untagged track counts as the first wanted language. never = ignore tracks."),
    ("internal", "ignore_forced", "Forced-only tracks don't count", "bool", None, "Signs/songs-only tracks are not real subtitles."),
    ("external", "check_existing", "Check existing loose subtitles", "bool", None, "Sanity, sync and verification for every .srt next to a video."),
    ("external", "trust_generated", "Trust Whisper-generated subtitles", "bool", None,
     "Treat an existing generated subtitle as satisfying its language, so Run leaves it alone instead of searching and generating again."),
    ("external", "auto_resolve", "Fix problems automatically", "bool", None, "Re-time out-of-sync subtitles, move bad ones to the removed folder, fetch replacements."),
    ("external", "keep_best_only", "Keep only the best subtitle per language", "bool", None, "Best match score, then smallest offset, then most lines. The rest go to the removed folder."),
    ("external", "untagged", "Untagged files (Movie.srt) count as", "combo", ["target", "ignore"], ""),
    ("external", "max_offset_ok", "Out-of-sync tolerance (seconds)", "float", (0.0, 30.0, 0.1), "A correct subtitle shifted more than this is re-timed in place (original goes to the removed folder). 0.25 is about the smallest shift you can notice."),
    ("anchors", "min_coverage", "Rescue: minimum words found", "float", (0.1, 0.9, 0.05), "Line-by-line alignment is only used if at least this share of the subtitle's words is heard in the audio, in order. Lower = more lenient, but may accept the wrong subtitle."),
    ("anchors", "on_text_mismatch", "Rescue subtitles that fail the text check", "bool", None, "A subtitle that syncs but whose words do not match (a different cut) is re-timed line by line instead of rejected."),
    ("sync", "local_resync", "Re-time subtitles part by part", "bool", None, "After syncing, check about 12 parts of the video separately against the speech and re-time the parts that differ (slow drift, a joined file). Only used when it matches the speech better."),
    ("sync", "local_trigger", "Part-by-part trigger (seconds)", "float", (0.1, 5.0, 0.05), "At least two parts must be off by this much before anything is changed."),
    ("anchors", "enabled", "Rescue misaligned subtitles from the audio", "bool", None, "If ffsubsync cannot align a subtitle, align it line by line to a Whisper transcript of the video (different cut, commercial breaks, big offsets). The transcript takes a few minutes the first time, then is saved. English / text-check languages only."),
]
PROVIDERS = [
    ("providers", "enabled", "Enabled providers", "list", None, "subdl, subliminal"),
    ("subdl", "api_key", "SubDL API key", "password", None, ""),
    ("opensubtitles", "username", "OpenSubtitles.com username", "text", None, "Used through subliminal."),
    ("opensubtitles", "password", "OpenSubtitles.com password", "password", None, "Stored in plain text in the config file."),
    ("opensubtitles", "api_key", "OpenSubtitles.com API key", "password", None, "Optional."),
    ("subliminal", "providers", "Subliminal sources", "list", None, "podnapisi, gestdown, tvsubtitles ..."),
    ("subliminal", "extra", "Extra keyless subliminal sources", "list", None,
     "Added to the list above. bsplayer needs no account. Names this subliminal version doesn't have are skipped."),
    ("providers", "auto_free", "Also use free sources without an account", "bool", None,
     "osorg = the OpenSubtitles legacy API (hash / IMDb / title search, no login or key). Anonymous use is rate-limited."),
]
GENERATE = [
    ("transcribe", "auto", "Generate when nothing is found online (\"Not found\")", "bool", None,
     "During a Run: if no provider has any subtitle for a video, transcribe its audio with Whisper (a few minutes per video). It is replaced automatically if a real one turns up later."),
    ("transcribe", "auto_failed", "Generate when every candidate failed or was rejected", "bool", None,
     "During a Run: subtitles were found but none was usable (wrong cut, bad sync, failed checks). The transcript is reused if it was already made for the rescue, so this is then nearly instant."),
    ("transcribe", "whisper_model", "Whisper model for generating", "combo", ["tiny", "base", "small", "medium", "large-v3"],
     "medium is the best balance on a GTX 1660 Ti (about 6-8x faster than real time). large-v3 is more accurate but roughly 2x real time."),
    ("transcribe", "beam_size", "Beam size", "int", (1, 10),
     "Higher = slightly better text, slower. 5 is the usual default."),
    ("transcribe", "max_line_chars", "Characters per subtitle line", "int", (20, 80), "Cues are at most two lines."),
    ("transcribe", "head_pass", "Re-listen to the opening", "bool", None, "A second pass over the first 2.5 minutes without the speech detector, to recover a first sentence that was lost under music."),
    ("transcribe", "lead_in", "Show lines early (seconds)", "float", (0.0, 1.0, 0.05), "Whisper's word timing lags the real onset a little. 0.25 s early reads naturally."),
    ("transcribe", "unload_after", "Unload after each transcript", "bool", None,
     "Free GPU memory after each video instead of reusing the loaded model. Whisper is always unloaded on pause, stop, or run completion."),
]
SYNC = [
    ("sync", "enabled", "Sync with ffsubsync", "bool", None, ""),
    ("sync", "deep_check", "Deep check: compare every line with the speech", "bool", None, "Slow: needs a Whisper transcript of each video (3-5 min the first time, then saved). Catches subtitles that are in sync at the start but late further on, which one global shift cannot fix. Off = only used as a rescue."),
    ("sync", "deep_tolerance", "Deep check tolerance (seconds)", "float", (0.2, 5.0, 0.1), "Re-time line by line when lines are further off than this after the plain sync."),
    ("sync", "command", "ffsubsync command", "text", None, "Empty = auto-detect. Or the path to ffs.exe."),
    ("sync", "reject_offset_over", "Reject if the shift exceeds (seconds)", "float", (1.0, 300.0, 1.0), "A larger shift usually means a different cut."),
    ("sync", "weak_ratio", "Weak match score below", "float", (0.0, 1.0, 0.01), "Below this the verification must pass; the score alone never rejects."),
    ("verify", "enabled", "Verify subtitles", "bool", None, "25% / 85% checks: text (Whisper) or timing (speech detection)."),
    ("verify", "text_match_languages", "Text check for languages", "list", None, "Used when subtitle language = audio language. Others get the timing check."),
    ("verify", "whisper_model", "Whisper model", "combo", ["tiny", "base", "small", "medium", "large-v3"], "small is a good balance on a GTX 1660 Ti."),
    ("verify", "device", "Whisper device", "combo", ["auto", "cuda", "cpu"], ""),
    ("verify", "min_ratio", "Text match required", "float", (0.1, 1.0, 0.05), ""),
    ("verify", "timing_min_z", "Timing check threshold", "float", (0.0, 20.0, 0.5), "Median z-score over the whole video."),
]
ADS = [
    ("adscan", "enabled", "Look for ads and links in subtitle files", "bool", None, "Flags lines with web addresses or site names (YTS, pahe, .com ...). Cheap and read-only; removal is a separate step you confirm per line."),
    ("adscan", "internal", "Also look inside the video's own subtitle tracks", "bool", None, "Slower (extracts each track). Report only: embedded tracks cannot be edited here."),
    ("adscan", "blacklist", "Never flag these", "list", None, "Comma separated, e.g. wgbh.org, booking.com. Captioning credits and sites named in real dialogue."),
]
TABS = [("General", GENERAL), ("Existing subtitles", EXISTING), ("Providers", PROVIDERS),
        ("Sync and verify", SYNC), ("Ads and links", ADS), ("Generate (Whisper)", GENERATE)]


class DecimalValidator(QDoubleValidator):
    """Accepts both 0.4 and 0,4. The stock validator follows the system locale (Dutch: ',' is the
    decimal mark and '.' a thousands separator), which turned a typed '0.4' into '4'."""

    def __init__(self, lo, hi, decimals, parent=None):
        super().__init__(lo, hi, decimals, parent)
        self.setLocale(QLocale.c())
        self.setNotation(QDoubleValidator.StandardNotation)

    def validate(self, text, pos):
        return super().validate(text.replace(",", "."), pos)

    def fixup(self, text):
        return text.replace(",", ".")


class SettingsDialog(QDialog):
    test_providers = Signal()
    test_sync = Signal()

    def __init__(self, cfg, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self.setWindowTitle("Settings")
        self.setMinimumWidth(720)
        self.resize(760, 640)
        self.widgets = {}
        lay = QVBoxLayout(self)
        tabs = QTabWidget()
        lay.addWidget(tabs)
        for name, spec in TABS:
            page = QWidget()
            form = QFormLayout(page)
            form.setContentsMargins(18, 16, 18, 16)
            form.setVerticalSpacing(10)
            form.setLabelAlignment(Qt.AlignRight | Qt.AlignTop)
            form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
            for section, key, label, kind, extra, hint in spec:
                w = self._make(kind, extra, section, key)
                self.widgets[(section, key)] = (kind, w)
                box = QVBoxLayout()
                box.setSpacing(2)
                if kind in ("int", "float"):
                    row_ = QHBoxLayout()
                    row_.addWidget(w)
                    row_.addStretch(1)
                    box.addLayout(row_)
                else:
                    if kind in ("bool", "combo"):          # full width so the hint text below can too
                        w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
                    box.addWidget(w)
                if hint:
                    h = QLabel(hint)
                    h.setObjectName("muted")
                    h.setWordWrap(True)
                    box.addWidget(h)
                if kind == "bool":
                    w.setText(label)
                    form.addRow("", box)
                else:
                    form.addRow(label, box)
            if name == "Providers":
                row = QHBoxLayout()
                b = QPushButton("Test providers")
                b.clicked.connect(lambda: (self.apply_to_cfg(), self.test_providers.emit()))
                self.test_label = QLabel("")
                self.test_label.setObjectName("muted")
                self.test_label.setWordWrap(True)
                row.addWidget(b)
                row.addWidget(self.test_label, 1)
                form.addRow("", row)
            if name.startswith("Sync"):
                row = QHBoxLayout()
                b = QPushButton("Test sync tool")
                b.clicked.connect(lambda: (self.apply_to_cfg(), self.test_sync.emit()))
                self.sync_label = QLabel("")
                self.sync_label.setObjectName("muted")
                self.sync_label.setWordWrap(True)
                row.addWidget(b)
                row.addWidget(self.sync_label, 1)
                form.addRow("", row)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            scroll.setWidget(page)
            tabs.addTab(scroll, name)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setObjectName("primary")
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _make(self, kind, extra, section, key):
        val = self.cfg.data.get(section, {}).get(key)
        if kind == "bool":
            w = QCheckBox()
            w.setChecked(bool(val))
        elif kind in ("int", "float"):
            w = QLineEdit(f"{val:g}" if isinstance(val, (int, float)) else str(val or ""))
            w.setValidator(QIntValidator(int(extra[0]), int(extra[1]), w) if kind == "int"
                           else DecimalValidator(float(extra[0]), float(extra[1]), 3, w))
            w.setMaximumWidth(140)
        elif kind == "combo":
            w = QComboBox()
            w.addItems(extra)
            w.setCurrentText(str(val))
        elif kind == "list":
            w = QLineEdit(", ".join(val) if isinstance(val, (list, tuple)) else str(val or ""))
        elif kind == "folders":
            # two stacked line edits: the remembered folders the header dropdown can switch between
            w = QWidget()
            w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
            box = QVBoxLayout(w)
            box.setSpacing(6)
            items = [str(x) for x in (val or [])] if isinstance(val, (list, tuple)) else [str(val or "")]
            for n, tip in enumerate(("First folder", "Second folder (optional)")):
                line = QLineEdit(items[n] if n < len(items) else "")
                line.setPlaceholderText(tip)
                box.addWidget(line)
        else:
            w = QLineEdit(str(val or ""))
            if kind == "password":
                w.setEchoMode(QLineEdit.Password)
        return w

    def apply_to_cfg(self):
        for (section, key), (kind, w) in self.widgets.items():
            if kind == "bool":
                v = w.isChecked()
            elif kind in ("int", "float"):
                try:
                    v = int(float(w.text().replace(",", "."))) if kind == "int" else float(w.text().replace(",", "."))
                except ValueError:
                    continue                      # keep the previous value if the field is empty/invalid
            elif kind == "combo":
                v = w.currentText()
            elif kind == "list":
                v = [x.strip().lower() if key == "languages" else x.strip()
                     for x in w.text().replace(";", ",").split(",") if x.strip()]
            elif kind == "folders":
                v = [x.text().strip() for x in w.findChildren(QLineEdit) if x.text().strip()][:2]
            else:
                v = w.text().strip()
            self.cfg.set(section, key, v)

    def _save(self):
        self.apply_to_cfg()
        self.cfg.save()
        self.accept()