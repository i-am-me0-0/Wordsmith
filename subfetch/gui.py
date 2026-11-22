import os
import queue
import threading
import webbrowser
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

from .cache import CheckCache, RejectCache
from .config import Config
from .control import RunControl
from .errors import ProviderDisabled, StopRequested, SubfetchError
from .files import find_videos, save_subtitle_bytes
from .parsing import parse_media
from .policy import decide
from .probe import ProbeCache
from .status import is_problem, summarize_checks
from .subs import list_external
from .models import CheckResult
from .pipeline import process_replace, process_video
from .providers import build_providers
from .search import search_all
from .sync import describe_sync

RETRY_STATES = ("Missing", "Not found", "Error", "Failed")


def retryable(status):
    return status.startswith(RETRY_STATES)


class App:
    def __init__(self, root):
        self.root = root
        root.title("Wordsmith")
        root.geometry("1250x760")
        self.cfg = Config.load()
        g = lambda k, d=None: self.cfg.get("general", k, d)  # noqa: E731

        self.q = queue.Queue()
        self.videos = {}            # iid -> {"media", "status", "cands"}
        self.busy = False
        self.ctl = RunControl()
        self.providers = []
        self.rejects = None
        self.checks = None
        self.scan_root = None

        self.folder = tk.StringVar(value=g("folder", ""))
        self.language = tk.StringVar(value=", ".join(self.cfg.languages()))
        self.prefer_hi = tk.BooleanVar(value=g("prefer_hi", False))
        self.recursive = tk.BooleanVar(value=g("recursive", True))
        self.show_all = tk.BooleanVar(value=g("show_all", False))
        self.overwrite = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="Pick a folder and press Scan.")

        self._build()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(100, self.poll)
        self.reload_providers()
        if Path(self.folder.get()).is_dir():
            self.scan()

    # ---- layout -----------------------------------------------------------
    def _build(self):
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Folder:").grid(row=0, column=0, sticky="w")
        ttk.Entry(top, textvariable=self.folder).grid(row=0, column=1, sticky="we", padx=4)
        ttk.Button(top, text="Browse…", command=self.browse).grid(row=0, column=2, padx=2)
        ttk.Button(top, text="Scan", command=self.scan).grid(row=0, column=3, padx=2)
        ttk.Label(top, text="Languages:").grid(row=0, column=4, padx=(12, 0))
        ttk.Entry(top, textvariable=self.language, width=8).grid(row=0, column=5, padx=2)
        ttk.Button(top, text="Open config", command=self.open_config).grid(row=0, column=6, padx=(12, 2))
        ttk.Button(top, text="Reload config", command=self.reload_providers).grid(row=0, column=7, padx=2)
        ttk.Button(top, text="Test providers", command=self.test_providers).grid(row=0, column=8, padx=2)
        top.columnconfigure(1, weight=1)

        opts = ttk.Frame(self.root, padding=(8, 0))
        opts.pack(fill="x")
        ttk.Checkbutton(opts, text="Prefer hearing-impaired (SDH)", variable=self.prefer_hi,
                        command=self.rerank).pack(side="left")
        ttk.Checkbutton(opts, text="Include subfolders", variable=self.recursive).pack(side="left", padx=12)
        ttk.Checkbutton(opts, text="Show videos that already have subtitles",
                        variable=self.show_all).pack(side="left")
        ttk.Checkbutton(opts, text="Overwrite existing subtitle (manual download)",
                        variable=self.overwrite).pack(side="left", padx=12)

        run = ttk.Frame(self.root, padding=(8, 8, 8, 0))
        run.pack(fill="x")
        self.auto_btn = ttk.Button(run, text="▶ Run: check + fetch", command=lambda: self.start_run("run"))
        self.auto_btn.pack(side="left")
        self.replace_btn = ttk.Button(run, text="♻ Resolve marked", command=lambda: self.start_run("replace"))
        self.replace_btn.pack(side="left", padx=(6, 0))
        self.pause_btn = ttk.Button(run, text="⏸ Pause", command=self.pause, state="disabled")
        self.pause_btn.pack(side="left", padx=(6, 0))
        self.resume_btn = ttk.Button(run, text="⏯ Continue", command=self.resume, state="disabled")
        self.resume_btn.pack(side="left", padx=(6, 0))
        self.stop_btn = ttk.Button(run, text="⏹ Stop", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=(6, 12))
        self.progress = ttk.Progressbar(run, mode="determinate")
        self.progress.pack(side="left", fill="x", expand=True)
        self.progress_label = ttk.Label(run, text="0/0", width=10, anchor="e")
        self.progress_label.pack(side="left", padx=(6, 0))

        panes = ttk.PanedWindow(self.root, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=8, pady=8)

        left = ttk.Frame(panes)
        self.files = ttk.Treeview(left, columns=("status",), selectmode="browse")
        self.files.heading("#0", text="Video")
        self.files.heading("status", text="Status")
        self.files.column("#0", width=420)
        self.files.column("status", width=300, anchor="w")
        fs = ttk.Scrollbar(left, command=self.files.yview)
        self.files.configure(yscrollcommand=fs.set)
        self.files.pack(side="left", fill="both", expand=True)
        fs.pack(side="right", fill="y")
        self.files.bind("<<TreeviewSelect>>", self.on_select_file)
        panes.add(left, weight=1)

        right = ttk.Frame(panes)
        self.cands = ttk.Treeview(right, columns=("prov", "hi", "fit", "name", "author"),
                                  show="headings", selectmode="browse")
        for col, text, width in (("prov", "Source", 80), ("hi", "SDH", 40), ("fit", "Fit", 40),
                                 ("name", "Release name", 300), ("author", "Author", 90)):
            self.cands.heading(col, text=text)
            self.cands.column(col, width=width, anchor="center" if col in ("hi", "fit") else "w")
        cs = ttk.Scrollbar(right, command=self.cands.yview)
        self.cands.configure(yscrollcommand=cs.set)
        self.cands.pack(side="left", fill="both", expand=True)
        cs.pack(side="right", fill="y")
        self.cands.bind("<Double-1>", lambda e: self.download_selected())
        panes.add(right, weight=1)

        bottom = ttk.Frame(self.root, padding=(8, 0, 8, 4))
        bottom.pack(fill="x")
        ttk.Button(bottom, text="Download selected subtitle", command=self.download_selected).pack(side="left")
        ttk.Button(bottom, text="Open page in browser", command=self.open_page).pack(side="left", padx=6)
        ttk.Button(bottom, text="Import zip/srt…", command=self.import_file).pack(side="left")
        ttk.Button(bottom, text="Open removed folder", command=self.open_removed).pack(side="left")
        ttk.Button(bottom, text="Forget rejected/checks", command=self.forget_rejected).pack(side="left", padx=6)
        ttk.Label(bottom, textvariable=self.status).pack(side="left", padx=16)

        self.log_box = scrolledtext.ScrolledText(self.root, height=9, state="disabled",
                                                 font=("Consolas", 9))
        self.log_box.pack(fill="x", padx=8, pady=(0, 8))

    # ---- plumbing ---------------------------------------------------------
    def ui(self, fn, *args):
        self.q.put((lambda r, e: fn(*args), None, None))

    def run_bg(self, fn, on_done):
        def target():
            try:
                res, err = fn(), None
            except Exception as e:  # noqa: BLE001
                res, err = None, e
            self.q.put((on_done, res, err))
        threading.Thread(target=target, daemon=True).start()

    def poll(self):
        try:
            while True:
                cb, res, err = self.q.get_nowait()
                cb(res, err)
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def log(self, msg):
        self.ui(self._append_log, msg)

    def _append_log(self, msg):
        try:
            import time
            with open(self.cfg.path.parent / "subfetch.log", "a", encoding="utf-8") as f:
                f.write(time.strftime("%H:%M:%S ") + msg + "\n")
        except OSError:
            pass
        self.log_box.configure(state="normal")
        self.log_box.insert("end", msg + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def langs(self):
        """Target languages from the box ('en, nl') as 2-letter codes."""
        c = Config({"general": {"languages": self.language.get()}}, self.cfg.path)
        return c.languages()

    def primary_lang(self, info):
        return (info.get("missing") or self.langs())[0]

    def sync_cfg(self):
        c = self.cfg
        c.set("general", "folder", self.folder.get())
        c.set("general", "languages", self.langs())
        c.set("general", "prefer_hi", self.prefer_hi.get())
        c.set("general", "recursive", self.recursive.get())
        c.set("general", "show_all", self.show_all.get())

    def on_close(self):
        self.ctl.stop()
        self.sync_cfg()
        self.cfg.save()
        for p in self.providers:
            p.close()
        self.root.destroy()

    # ---- config / providers -----------------------------------------------
    def open_config(self):
        self.sync_cfg()
        self.cfg.save()
        try:
            os.startfile(self.cfg.path)          # Windows
        except AttributeError:
            webbrowser.open(self.cfg.path.as_uri())

    def reload_providers(self):
        for p in self.providers:
            p.close()
        self.cfg = Config.load(self.cfg.path)
        self.providers = build_providers(self.cfg, self.log)
        self.rejects = RejectCache(self.cfg.path.parent / "rejected.json")
        self.checks = CheckCache(self.cfg.path.parent / "checks.json")
        names = ", ".join(p.name for p in self.providers) or "none"
        self.log(f"Providers: {names}  (config: {self.cfg.path})")
        if self.cfg.get("sync", "enabled", True):
            self.run_bg(lambda: describe_sync(self.cfg),
                        lambda res, err: self.log(res if res else f"Sync check failed: {err}"))
        else:
            self.log("Sync: disabled in config.")

    def open_removed(self):
        root = self.scan_root or Path(self.folder.get())
        d = root / self.cfg.get("general", "removed_folder", "removed")
        if not d.is_dir():
            messagebox.showinfo("Nothing removed yet", f"{d} does not exist yet.")
            return
        try:
            os.startfile(d)
        except AttributeError:
            webbrowser.open(d.as_uri())

    def forget_rejected(self):
        if self.busy:
            return
        self.rejects.clear()
        self.checks.clear()
        self.log("Cleared the rejected-candidate list and all cached subtitle checks.")

    def test_providers(self):
        if self.busy:
            return
        def work():
            return [(p.name, *p.test()) for p in self.providers]
        def done(res, err):
            if err:
                self.log(f"Test failed: {err}")
                return
            for name, ok, msg in res:
                self.log(f"Test {name}: {'OK' if ok else 'FAILED'} - {msg}")
        self.log("Testing providers…")
        self.run_bg(work, done)

    # ---- scanning ---------------------------------------------------------
    def browse(self):
        d = filedialog.askdirectory(initialdir=self.folder.get() or None)
        if d:
            self.folder.set(d)
            self.scan()

    def scan(self):
        if self.busy:
            return
        folder = self.folder.get().strip()
        if not Path(folder).is_dir():
            messagebox.showerror("Folder not found", f"Can't open:\n{folder}")
            return
        self.sync_cfg()
        self.scan_root = Path(folder)
        self.files.delete(*self.files.get_children())
        self.cands.delete(*self.cands.get_children())
        self.videos.clear()
        try:
            vids = find_videos(folder, self.recursive.get(),
                               self.cfg.get("general", "removed_folder", "removed"))
        except OSError as e:
            messagebox.showerror("Scan failed", str(e))
            return
        self.busy = True
        self.ctl.reset()
        self.set_run_buttons(True)
        self.auto_btn.configure(state="disabled")
        self.replace_btn.configure(state="disabled")
        total, show_all, cfg = len(vids), self.show_all.get(), self.cfg
        self.progress.configure(maximum=max(total, 1), value=0)
        self.progress_label.configure(text=f"0/{total}")
        self.status.set(f"Scanning {total} video(s)…")
        cache = ProbeCache(cfg.path.parent / "probe_cache.json")
        ffprobe = cfg.get("tools", "ffprobe", "ffprobe")
        need_probe = str(cfg.get("internal", "policy", "any")).lower() != "never"
        check_on = bool(cfg.get("external", "check_existing", True))
        checks = self.checks

        def worker():
            warned = False
            try:
                for i, p in enumerate(vids):
                    self.ctl.checkpoint()
                    pinfo = None
                    if need_probe:
                        try:
                            pinfo = cache.get(p, ffprobe)
                        except SubfetchError as e:
                            if not warned:
                                self.log(f"WARNING: internal-subtitle check unavailable - {e}")
                                warned = True
                    ext = list_external(p)
                    dec = decide(pinfo, ext, cfg)
                    to_check, cached = [], []
                    if check_on:
                        for ex in dec.check:
                            hit = checks.get(ex.path)
                            if hit:
                                cached.append(CheckResult(ex.path, ex.lang, hit["status"],
                                                          hit.get("detail", ""), hit.get("offset")))
                            else:
                                to_check.append(ex)
                    self.ui(self.add_row, i, folder, p, pinfo, ext, dec, show_all, to_check, cached)
                    self.ui(self.set_progress, i + 1, total)
            except StopRequested:
                self.log("Scan stopped.")
            cache.save()
            self.ui(self.scan_finished)

        threading.Thread(target=worker, daemon=True).start()

    def add_row(self, i, folder, p, pinfo, ext, dec, show_all, to_check, cached):
        if dec.action == "skip_internal":
            status = dec.reason
        elif dec.action == "fetch":
            status = "Missing"
        else:
            summary = summarize_checks(cached)
            if is_problem(summary):
                status = summary
            elif to_check:
                status = "Unchecked"
            else:
                status = "Has subtitle"
        needs_attention = status in ("Missing", "Unchecked") or is_problem(status)
        if not needs_attention and not show_all:
            return
        try:
            shown = str(p.relative_to(folder))
        except ValueError:
            shown = p.name
        iid = str(i)
        self.videos[iid] = {"media": parse_media(p), "status": status, "cands": None,
                            "probe": pinfo, "externals": ext, "missing": list(dec.missing),
                            "to_check": to_check, "check_results": list(cached)}
        self.files.insert("", "end", iid=iid, text=shown, values=(status,))
        self.refresh_children(iid)

    def scan_finished(self):
        self.busy = False
        self.set_run_buttons(False)
        v = self.videos.values()
        missing = sum(1 for x in v if x["status"] == "Missing")
        unchecked = sum(1 for x in v if x["to_check"])
        marked = sum(1 for x in v if self.problems(x))
        self.status.set(f"{len(self.videos)} listed: {missing} missing ({', '.join(self.langs())}), "
                        f"{unchecked} with unchecked subtitles, {marked} marked bad/out of sync.")

    def sub_status(self, r, ex, info):
        if ex.forced:
            return "·  forced track (not checked)"
        if r is None:
            return "…  not checked yet" if ex in info["to_check"] else "·  not checked"
        if r.status == "ok":
            return f"✔  OK - {r.detail}" if r.detail else "✔  OK"
        if r.status == "out_of_sync":
            return f"⚠  Out of sync ({r.detail})"
        if r.status == "bad":
            return f"✖  BAD - {r.detail}"
        return f"·  not checkable: {r.detail}"

    def refresh_children(self, iid):
        """One child row per subtitle file, each with its own check result."""
        if iid not in self.videos:
            return
        info = self.videos[iid]
        self.files.delete(*self.files.get_children(iid))
        stem = info["media"].path.stem
        by_path = {r.path: r for r in info["check_results"]}
        for k, ex in enumerate(info["externals"]):
            self.files.insert(iid, "end", iid=f"{iid}/{k}", text="      ↳ " + ex.path.name[len(stem):],
                              values=(self.sub_status(by_path.get(ex.path), ex, info),))
        if len(info["externals"]) > 1 or self.problems(info):
            self.files.item(iid, open=True)

    def refresh_info(self, info):
        """Re-read the subtitle files on disk and merge with known / cached check results."""
        media = info["media"]
        info["externals"] = list_external(media.path)
        known = {r.path: r for r in info["check_results"]}
        results, to_check = [], []
        check_on = bool(self.cfg.get("external", "check_existing", True))
        for ex in info["externals"]:
            if ex.forced:
                continue
            r = known.get(ex.path)
            if r is None:
                hit = self.checks.get(ex.path)
                if hit:
                    r = CheckResult(ex.path, ex.lang, hit["status"], hit.get("detail", ""), hit.get("offset"))
            if r is not None:
                results.append(r)
            elif check_on:
                to_check.append(ex)
        info["check_results"], info["to_check"] = results, to_check

    def set_status(self, iid, text):
        if iid in self.videos:
            self.videos[iid]["status"] = text
            self.files.set(iid, "status", text)

    # ---- candidates -------------------------------------------------------
    def selected_video(self):
        sel = self.files.selection()
        return sel[0].split("/")[0] if sel else None

    def show_cands(self, iid):
        self.cands.delete(*self.cands.get_children())
        cands = self.videos[iid]["cands"] or []
        for idx, c in enumerate(cands):
            self.cands.insert("", "end", iid=str(idx),
                              values=(c.provider, "✔" if c.hi else "", c.fit, c.name, c.author))
        if cands:
            self.cands.selection_set("0")
            self.cands.focus("0")

    def on_select_file(self, _event=None):
        iid = self.selected_video()
        if iid is None:
            return
        info = self.videos[iid]
        self.cands.delete(*self.cands.get_children())
        if info["cands"] is not None:
            self.show_cands(iid)
            return
        if self.busy:
            return
        self.set_status(iid, "Searching…")
        media, lang, hi = info["media"], self.primary_lang(info), self.prefer_hi.get()
        ctl = RunControl()

        def done(res, err):
            if err:
                self.set_status(iid, "Error")
                self.log(f"{media.label}: {err}")
                return
            info["cands"] = res
            self.set_status(iid, f"{len(res)} found" if res else "Not found")
            if self.selected_video() == iid:
                self.show_cands(iid)

        self.run_bg(lambda: search_all(self.providers, media, lang, hi, ctl, self.log), done)

    def rerank(self):
        from .ranking import score_candidate
        for info in self.videos.values():
            if info["cands"]:
                for c in info["cands"]:
                    score_candidate(info["media"], c, self.prefer_hi.get())
                info["cands"].sort(key=lambda c: c.score, reverse=True)
        iid = self.selected_video()
        if iid and self.videos[iid]["cands"]:
            self.show_cands(iid)

    # ---- manual actions ---------------------------------------------------
    def _picked(self):
        iid, csel = self.selected_video(), self.cands.selection()
        if iid is None or not csel:
            messagebox.showinfo("Nothing selected", "Pick a video and a subtitle first.")
            return None
        return iid, self.videos[iid]["cands"][int(csel[0])]

    def download_selected(self):
        picked = self._picked()
        if not picked:
            return
        iid, cand = picked
        media, lang = self.videos[iid]["media"], self.primary_lang(self.videos[iid])
        target = media.path.with_name(f"{media.path.stem}.{lang}.srt")
        if target.exists() and not self.overwrite.get():
            if not messagebox.askyesno("Overwrite?", f"{target.name} already exists. Replace it?"):
                return
        provider = next((p for p in self.providers if p.name == cand.provider), None)
        if provider is None:
            return
        self.set_status(iid, "Downloading…")

        def work():
            return save_subtitle_bytes(provider.download(cand, media), media.path, lang, media,
                                       self.scan_root, self.cfg.get("general", "removed_folder", "removed"))

        def done(res, err):
            if err:
                self.set_status(iid, "Error")
                messagebox.showerror("Download failed", str(err))
            else:
                self.set_status(iid, "Done (SDH)" if cand.hi else "Done")
                self.log(f"[{media.label}] saved {res.name}")

        self.run_bg(work, done)

    def open_page(self):
        picked = self._picked()
        if not picked:
            return
        if picked[1].page:
            webbrowser.open(picked[1].page)
        else:
            messagebox.showinfo("No page link", "This result has no page link.")

    def import_file(self):
        iid = self.selected_video()
        if iid is None:
            messagebox.showinfo("Nothing selected", "Pick a video first.")
            return
        media = self.videos[iid]["media"]
        dl = Path.home() / "Downloads"
        path = filedialog.askopenfilename(
            title="Choose the downloaded subtitle (zip or srt)",
            initialdir=str(dl) if dl.is_dir() else None,
            filetypes=[("Subtitle or zip", "*.zip *.srt *.ass *.ssa *.sub *.vtt"), ("All files", "*.*")])
        if not path:
            return
        try:
            out = save_subtitle_bytes(Path(path).read_bytes(), media.path,
                                      self.primary_lang(self.videos[iid]), media,
                                      self.scan_root, self.cfg.get("general", "removed_folder", "removed"))
        except (OSError, SubfetchError) as e:
            messagebox.showerror("Import failed", str(e))
            return
        self.set_status(iid, "Done (imported)")
        self.log(f"[{media.label}] imported {out.name}")

    # ---- auto run (pause / continue / stop) -------------------------------
    def set_run_buttons(self, running, paused=False):
        self.auto_btn.configure(state="disabled" if running else "normal")
        self.replace_btn.configure(state="disabled" if running else "normal")
        self.pause_btn.configure(state="normal" if running and not paused else "disabled")
        self.resume_btn.configure(state="normal" if running and paused else "disabled")
        self.stop_btn.configure(state="normal" if running else "disabled")

    def pause(self):
        self.ctl.pause()
        self.set_run_buttons(True, paused=True)
        self.status.set("Pausing after the current step…")

    def resume(self):
        self.ctl.resume()
        self.set_run_buttons(True, paused=False)
        self.status.set("Running…")

    def stop(self):
        self.ctl.stop()
        self.status.set("Stopping after the current step…")

    def problems(self, info):
        return [r for r in info.get("check_results", []) if r.status in ("bad", "out_of_sync")]

    def start_run(self, mode):
        """mode 'run': check unchecked subtitles + fetch missing.  'replace': fix/replace marked ones."""
        if self.busy:
            return
        if mode == "run":
            todo = [i for i, v in self.videos.items()
                    if (retryable(v["status"]) and v["missing"]) or v["to_check"]]
            need_providers = any(self.videos[i]["missing"] for i in todo)
        else:
            todo = [i for i, v in self.videos.items() if self.problems(v)]
            need_providers = any(r.status == "bad" for i in todo for r in self.problems(self.videos[i]))
        if need_providers and not any(p.enabled for p in self.providers):
            messagebox.showwarning("No providers", "No usable providers. Use 'Open config' to add a login or key.")
            return
        if not todo:
            messagebox.showinfo("Nothing to do", "No videos are waiting for this action.")
            return
        if mode == "replace" and not messagebox.askyesno(
                "Resolve marked subtitles",
                f"{len(todo)} video(s) have bad or out-of-sync subtitles.\n\n"
                "Out-of-sync ones are re-timed in place, bad ones are moved to the 'removed' folder "
                "and replaced by a verified download. Nothing is deleted. Continue?"):
            return
        self.sync_cfg()
        self.busy = True
        self.ctl.reset()
        self.set_run_buttons(True)
        total = len(todo)
        self.progress.configure(maximum=total, value=0)
        self.progress_label.configure(text=f"0/{total}")
        delay = float(self.cfg.get("general", "request_delay", 0.6))
        self.log(f"=== {'Check + fetch' if mode == 'run' else 'Resolve marked'}: {total} video(s) ===")

        def worker():
            done_n = ok = 0
            try:
                for n, iid in enumerate(todo, 1):
                    self.ctl.checkpoint(
                        on_pause=lambda: (self.log("Paused."), self.ui(self.status.set, "Paused.")),
                        on_resume=lambda: self.log("Continuing."))
                    info = self.videos[iid]
                    media = info["media"]
                    self.ui(self.status.set, f"{n}/{total}: {media.label}")
                    stage = lambda s, iid=iid: self.ui(self.set_status, iid, s)  # noqa: E731
                    root = self.scan_root
                    if mode == "run":
                        res = process_video(media, self.providers, self.cfg, self.ctl, self.log, stage,
                                            langs=info["missing"], probe=info["probe"],
                                            rejects=self.rejects, checks=self.checks,
                                            to_check=info["to_check"], externals=info["externals"],
                                            known=list(info["check_results"]), root=root)
                        info["check_results"] = [r for r in info["check_results"]
                                                 if r.path not in {c.path for c in res.checks}] + res.checks
                    else:
                        ext_by_path = {e.path: e for e in info["externals"]}
                        pairs = [(ext_by_path[r.path], r) for r in self.problems(info)
                                 if r.path in ext_by_path]
                        ok_langs = {r.lang for r in info["check_results"] if r.status == "ok"}
                        res = process_replace(media, self.providers, self.cfg, self.ctl, self.log, stage,
                                              info["probe"], self.rejects, self.checks, pairs, ok_langs,
                                              root)
                    handled = set(res.handled)
                    info["check_results"] = [r for r in info["check_results"] if r.path not in handled]
                    info["missing"] = [l for l in dict.fromkeys(info["missing"] + res.refetch)
                                       if l not in res.done_langs]
                    info["cands"] = res.candidates or info["cands"]
                    self.refresh_info(info)
                    summary = summarize_checks(info["check_results"])
                    parts = [p for p in (res.fetch_status, ("Resolved: " + res.note) if res.note else "") if p]
                    if is_problem(summary) or (summary.startswith("Unchecked") and not parts):
                        parts.append(summary)
                    final = " | ".join(parts) or summary or "Checked OK"
                    self.ui(self.set_status, iid, final)
                    self.ui(self.refresh_children, iid)
                    if final.startswith(("Done", "Checked OK", "Resolved")):
                        ok += 1
                    done_n += 1
                    self.ui(self.set_progress, done_n, total)
                    self.ctl.sleep(delay)
            except StopRequested:
                self.log("Stopped by user.")
            self.ui(self.auto_finished, ok)

        threading.Thread(target=worker, daemon=True).start()

    def set_progress(self, n, total):
        self.progress.configure(value=n)
        self.progress_label.configure(text=f"{n}/{total}")

    def auto_finished(self, ok):
        self.busy = False
        self.set_run_buttons(False)
        v = self.videos.values()
        left = sum(1 for x in v if retryable(x["status"]))
        marked = sum(1 for x in v if self.problems(x))
        self.status.set(f"Finished: {ok} ok, {left} still without a subtitle, {marked} marked bad/out of sync.")
        self.log(f"=== Finished: {ok} ok, {left} missing, {marked} marked ===")
        iid = self.selected_video()
        if iid and self.videos[iid]["cands"] is not None:
            self.show_cands(iid)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()
