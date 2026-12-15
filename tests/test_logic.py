"""Logic tests (no GPU, no network, no Qt):   python -m unittest discover -s tests -v
Whisper, ffsubsync and ffmpeg are replaced by small fakes; rapidfuzz falls back to difflib if missing."""
import copy
import difflib
import gzip
import json
import sys
import threading
import tempfile
import types
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import rapidfuzz  # noqa: F401
except ImportError:                                           # test-only stand-in
    fz = types.ModuleType("rapidfuzz")
    fz.fuzz = SimpleNamespace(
        ratio=lambda a, b: 100 * difflib.SequenceMatcher(None, a, b).ratio(),
        partial_ratio=lambda a, b: 100 * difflib.SequenceMatcher(None, a, b).ratio())
    sys.modules["rapidfuzz"] = fz

from subfetch import adscan, pipeline, textalign, transcribe, verify                       # noqa: E402
from subfetch.config import DEFAULTS, Config, VERSION                   # noqa: E402
from subfetch.control import RunControl                                 # noqa: E402
from subfetch.errors import ProviderDisabled                            # noqa: E402
from subfetch.files import generated_path                               # noqa: E402
from subfetch.models import MediaInfo                                   # noqa: E402
from subfetch.policy import decide                                      # noqa: E402
from subfetch.probe import parse_ffprobe                                 # noqa: E402
from subfetch.subparse import Cue, parse_cues, retime_map, write_srt     # noqa: E402
from subfetch.subs import list_external, parse_tags                     # noqa: E402
from subfetch.sync import SyncResult                                    # noqa: E402


def make_cfg(tmp, over=None):
    data = copy.deepcopy(DEFAULTS)
    for (sec, key), v in (over or {}).items():
        data[sec][key] = v
    return Config(data, Path(tmp) / "config.toml")


def make_srt(n=60, step=10.0, start=20.0, text="This is dialogue line number {i} in the episode"):
    cues = [(start + i * step, start + i * step + 3.0, text.format(i=i)) for i in range(n)]
    return write_srt(cues), cues


def make_wav(path, seconds=60):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000 * seconds)


def make_media(tmp, name="Show - S01E02 [x].mkv"):
    p = Path(tmp) / name
    p.write_bytes(b"x" * 10)
    return MediaInfo(path=p, kind="episode", title="Show", season=1, episode=2)


class Quiet:
    def __init__(self):
        self.lines = []

    def __call__(self, m):
        self.lines.append(m)


class RunControlTests(unittest.TestCase):
    def test_pause_waits_at_checkpoint_and_notifies(self):
        ctl = RunControl()
        paused, resumed, finished = (threading.Event() for _ in range(3))
        ctl.set_callbacks(paused.set, resumed.set)
        ctl.pause()

        def work():
            ctl.checkpoint()
            finished.set()

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        self.assertTrue(paused.wait(1))
        self.assertTrue(ctl.paused)
        self.assertFalse(finished.is_set())
        ctl.resume()
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertTrue(resumed.is_set())
        self.assertTrue(finished.is_set())

    def test_stop_releases_a_paused_worker(self):
        ctl = RunControl()
        paused = threading.Event()
        ctl.set_callbacks(paused.set)
        ctl.pause()
        result = []
        from subfetch.errors import StopRequested

        def work():
            try:
                ctl.checkpoint()
            except StopRequested:
                result.append("stopped")

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        self.assertTrue(paused.wait(1))
        ctl.stop()
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(result, ["stopped"])

    def test_pause_is_deferred_to_the_video_boundary(self):
        ctl = RunControl()
        ctl.pause()
        finished_video = threading.Event()
        with ctl.defer_pause():
            ctl.checkpoint()
            finished_video.set()
        self.assertTrue(finished_video.is_set())

        unloaded = threading.Event()
        paused = threading.Event()
        ctl.set_callbacks(paused.set)
        thread = threading.Thread(
            target=lambda: ctl.checkpoint(before_pause=unloaded.set), daemon=True)
        thread.start()
        self.assertTrue(unloaded.wait(1))
        self.assertTrue(paused.wait(1))
        ctl.resume()
        thread.join(1)
        self.assertFalse(thread.is_alive())


class CueBuildingTests(unittest.TestCase):
    def seg(self, start, text, dur=3.0, n=None):
        words = text.split()
        step = dur / len(words)
        return (start, start + dur, text,
                [(start + i * step, start + (i + 1) * step - 0.02, w) for i, w in enumerate(words)], 0.0, -0.3)

    def test_wrap(self):
        self.assertEqual(transcribe.wrap_lines("short line"), "short line")
        two = transcribe.wrap_lines("I told you a hundred times not to touch the controls on that panel")
        lines = two.split("\n")
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(len(x) <= 42 for x in lines), lines)

    def test_cues_respect_limits_and_order(self):
        segs = [self.seg(1, "Hello there. How are you doing today my friend?", 4),
                self.seg(30, "A very long sentence that keeps going and going without any pause at all so that "
                             "it must be split into several cues by the builder", 14)]
        cues = transcribe.build_cues(segs)
        self.assertGreaterEqual(len(cues), 3)
        for (a, b, t), nxt in zip(cues, cues[1:] + [None]):
            self.assertLess(a, b)
            self.assertLessEqual(b - a, 7.6)
            self.assertLessEqual(len(t.split("\n")), 2)
            if nxt:
                self.assertLessEqual(b, nxt[0] + 1e-6)

    def test_hallucinations_and_loops_dropped(self):
        segs = [self.seg(1, "Thanks for watching", 2), self.seg(5, "Real dialogue here friend", 3)]
        segs.append((9, 11, "x", [], 0.95, -1.5))                                   # silence
        segs += [self.seg(20 + i * 3, "Stuck on this line", 2.5) for i in range(6)]  # decoder loop
        texts = [c[2] for c in transcribe.build_cues(segs)]
        self.assertNotIn("Thanks for watching", texts)
        self.assertIn("Real dialogue here friend", texts)
        self.assertLessEqual(texts.count("Stuck on this line"), 2)

    def test_srt_roundtrip(self):
        cues = transcribe.build_cues([self.seg(1, "Hello there my friend", 3)])
        back = parse_cues(write_srt(cues), ".srt")
        self.assertEqual(back[0].text, "Hello there my friend")
        self.assertAlmostEqual(back[0].start, cues[0][0], places=2)


class GeneratedFileTests(unittest.TestCase):
    def test_tags(self):
        self.assertEqual(parse_tags("en.whisper"), ("en", False, False, True))
        self.assertEqual(parse_tags("en.forced"), ("en", True, False, False))
        self.assertEqual(parse_tags("en_autosybsync"), ("en", False, False, False))   # the user's own naming

    def test_listing_and_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = make_media(tmp)
            generated_path(m.path, "en").write_text("x")
            ext = list_external(m.path)
            self.assertEqual([(e.lang, e.generated) for e in ext], [("en", True)])
            dec = decide(None, ext, make_cfg(tmp, {("external", "trust_generated"): False}))
            self.assertEqual(dec.missing, ["en"])            # a generated subtitle never satisfies the language
            self.assertEqual(dec.check, [])                  # and is not 'checked'
            trusted = make_cfg(tmp, {("external", "trust_generated"): True})
            self.assertEqual(decide(None, ext, trusted).missing, [])
            self.assertTrue(make_cfg(tmp).get("external", "trust_generated"))

    def test_internal_untagged_track_counts_as_first_target(self):
        from subfetch.probe import ProbeInfo, SubTrack
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(tmp, {("general", "languages"): ["nl"],
                                 ("internal", "policy"): "target",
                                 ("external", "untagged"): "ignore"})
            probe = ProbeInfo(subs=[SubTrack(index=1, codec="subrip")])
            dec = decide(probe, [], cfg)
            self.assertEqual(dec.action, "skip_internal")
            self.assertEqual(dec.missing, [])

    def test_internal_track_in_other_language_does_not_satisfy_target(self):
        from subfetch.probe import ProbeInfo, SubTrack
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(tmp, {("general", "languages"): ["nl"],
                                 ("internal", "policy"): "target"})
            probe = ProbeInfo(subs=[SubTrack(index=1, codec="subrip", lang="en")])
            dec = decide(probe, [], cfg)
            self.assertEqual(dec.action, "fetch")
            self.assertEqual(dec.missing, ["nl"])


class ProbeMetadataTests(unittest.TestCase):
    def test_unicode_track_titles_and_null_metadata(self):
        info = parse_ffprobe({"streams": [
            {"codec_type": "subtitle", "codec_name": "subrip",
             "tags": {"title": "日本語 中文", "language": "jpn"}},
            {"codec_type": "audio", "codec_name": "aac", "tags": None, "disposition": None},
        ]})
        self.assertEqual(info.subs[0].title, "日本語 中文")
        self.assertEqual(info.subs[0].lang, "ja")
        self.assertEqual(info.audio[0].title, "")


class SyncStepTests(unittest.TestCase):
    """The S01E02 bug: anchors found, but the refine pass was negative and the whole thing was rejected."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = make_cfg(self.tmp.name)
        self.media = make_media(self.tmp.name)
        self.log = Quiet()
        self.job = pipeline.VideoJob(self.media, SimpleNamespace(duration=3000.0, audio=[]), self.cfg,
                                     RunControl(), self.log)
        self.addCleanup(self.job.close)
        self.job.wav = Path(self.tmp.name) / "a.wav"
        make_wav(self.job.wav, 5)
        self.content, self.cues_t = make_srt(80, 30.0)
        self.cues = parse_cues(self.content, ".srt")
        self.calls = []
        self.patches = {}

        def patch(name, fn):
            self.patches[name] = getattr(pipeline, name)
            setattr(pipeline, name, fn)
        patch("get_sync_command", lambda cfg: (["ffs"], "ok"))
        self.sync_results = []

        def fake_sync(cmd, ref, src, dst, cfg, ctl, span, max_offset=None, fix_framerate=None):
            self.calls.append((max_offset, fix_framerate))
            res = self.sync_results.pop(0)
            if res.ok:
                Path(dst).write_bytes(Path(src).read_bytes())
            return res
        patch("sync_subtitle", fake_sync)
        self.rescue = None
        patch("rescue_alignment", lambda *a, **k: self.rescue)
        self.addCleanup(lambda: [setattr(pipeline, k, v) for k, v in self.patches.items()])

    def run_step(self):
        return pipeline._sync_step(self.job, self.content, ".srt", self.cues, self.cfg, RunControl(),
                                   self.log, lambda s: None, "en")

    def rescue_obj(self):
        return verify.Rescue(self.content, "re-timed from speech: 70 of 80 lines matched", 0.8, 3)

    def test_rescue_replaces_a_rejected_sync(self):
        self.sync_results = [SyncResult(True, offset=-3.68, ratio=-0.02)]        # plain sync: negative
        self.rescue = self.rescue_obj()
        out = self.run_step()
        self.assertIsNone(out.reject)
        self.assertTrue(out.rescued)
        self.assertEqual(out.note, "re-timed from speech")
        self.assertTrue(pipeline._aligned(out))
        self.assertEqual(len(self.calls), 1)                   # no second ffsubsync pass

    def test_no_rescue_still_rejects_as_before(self):
        self.sync_results = [SyncResult(True, offset=-3.68, ratio=-0.02)]
        self.rescue = None
        out = self.run_step()
        self.assertIn("negative", out.reject)

    def test_existing_rescued_file_is_marked_out_of_sync_and_fixable(self):
        self.sync_results = [SyncResult(True, offset=-3.68, ratio=-0.02)]
        self.rescue = self.rescue_obj()
        self.patches["verify_candidate"] = pipeline.verify_candidate
        pipeline.verify_candidate = lambda *a, **k: verify.VerifyResult("pass", "text", "ok")
        self.addCleanup(lambda: setattr(pipeline, "verify_candidate", self.patches["verify_candidate"]))
        path = Path(self.tmp.name) / "Show - S01E02 [x].en_2.srt"
        path.write_bytes(self.content)
        from subfetch.subs import ExternalSub
        ex = ExternalSub(path, "en")
        cr = pipeline.check_existing(self.job, ex, self.cfg, RunControl(), self.log, lambda s: None)
        self.assertEqual(cr.status, "out_of_sync", cr.detail)
        self.assertIn("re-timed from speech", cr.detail)
        self.sync_results = [SyncResult(True, offset=-3.68, ratio=-0.02)]
        ok, detail, fixed = pipeline.fix_existing_sync(self.job, ex, self.cfg, RunControl(), self.log,
                                                       lambda s: None)
        self.assertTrue(ok, detail)
        self.assertEqual(fixed.status, "ok")
        self.assertTrue((Path(self.tmp.name) / "removed").is_dir())      # original kept in removed/

    def test_text_mismatch_after_a_good_sync_triggers_the_rescue(self):
        self.sync_results = [SyncResult(True, offset=0.1, ratio=0.4)]
        self.rescue = self.rescue_obj()
        seq = [verify.VerifyResult("fail", "text", "x", reason="text mismatch at 85% (best 0.47 < 0.70)"),
               verify.VerifyResult("pass", "text", "ok")]
        self.patches["verify_candidate"] = pipeline.verify_candidate
        pipeline.verify_candidate = lambda *a, **k: seq.pop(0)
        self.addCleanup(lambda: setattr(pipeline, "verify_candidate", self.patches["verify_candidate"]))
        so, vnote, vstatus, reject, _ = pipeline._judge(self.job, self.content, ".srt", "en", self.cfg,
                                                        RunControl(), self.log, lambda s: None)
        self.assertIsNone(reject, self.log.lines)
        self.assertTrue(so.rescued)
        self.assertEqual(vstatus, "pass")


class TextAlignTests(unittest.TestCase):
    """Line-by-line alignment against a synthetic transcript (the S01E02 situation: another edit)."""

    def setUp(self):
        import random
        rnd = random.Random(7)
        vocab = ("ship captain storm radio harbor cargo engine bridge anchor signal courage orders sailor deck "
                 "lieutenant admiral torpedo sonar contact bearing speed range yards flight carrier").split()
        self.lines = [" ".join(rnd.choice(vocab) for _ in range(7)) + f" number{i}" for i in range(120)]
        self.cues = [Cue(20 + i * 20.0, 23 + i * 20.0, t) for i, t in enumerate(self.lines)]

    def words(self, truth, skip=(), noise=0.0):
        import random
        rnd = random.Random(3)
        out = []
        for i, (c, t) in enumerate(zip(self.cues, self.lines)):
            if i in skip:
                continue
            h = truth(c.start)
            for j, w in enumerate(t.split()):
                if noise and rnd.random() < noise:
                    w = "zzz" + w
                out.append((h + j * 0.3, h + j * 0.3 + 0.25, w))
        return out

    def check(self, al, truth, skip=(), delta=0.5):
        for i, (c, t) in enumerate(zip(self.cues, al.times)):
            if i in skip:
                continue
            self.assertIsNotNone(t, i)
            self.assertAlmostEqual(t[0], truth(c.start) - 0.15, delta=delta, msg=f"cue {i}")

    def test_plain_offset(self):
        truth = lambda t: t - 31.0
        al = textalign.align_cues(self.cues, self.words(truth))
        self.assertGreater(al.coverage, 0.9)
        self.check(al, truth)

    def test_cut_and_extra_block(self):
        for truth in (lambda t: t - 4.5 if t < 1200 else t + 15.5,        # a 20 s break appears
                      lambda t: t - 4.5 if t < 1200 else t - 14.5):       # 10 s of the episode is cut
            al = textalign.align_cues(self.cues, self.words(truth))
            self.check(al, truth)
            self.assertEqual(al.cuts, 1)

    def test_lines_missing_from_the_audio_are_dropped_not_misplaced(self):
        truth = lambda t: t - 4.0 if t < 1200 else t - 100.0
        skip = set(range(50, 60))                         # a scene that is not in this video
        al = textalign.align_cues(self.cues, self.words(truth, skip=skip))
        self.check(al, truth, skip=skip)
        times = [t for t in al.times if t]
        self.assertEqual(times, sorted(times))            # still in order
        self.assertTrue(all(b[0] >= a[1] - 1e-6 for a, b in zip(times, times[1:])))

    def test_asr_noise(self):
        truth = lambda t: t + 12.0
        al = textalign.align_cues(self.cues, self.words(truth, noise=0.15))
        self.assertGreater(al.coverage, 0.4)
        self.check(al, truth, delta=1.0)

    def test_unrelated_text_has_low_coverage(self):
        other = [(0.0 + i * 0.3, 0.25 + i * 0.3, w) for i, w in enumerate(("pizza " * 500).split())]
        al = textalign.align_cues(self.cues, other)
        self.assertLess(al.coverage, 0.05)

    def test_sound_cues_and_speaker_labels_are_ignored(self):
        self.assertEqual(textalign.sub_tokens("[DOOR SLAMS]\nHARM: Sir, contact bearing 0-4-0 (whispers) \u266a la \u266a"),
                         ["sir", "contact", "bearing", "0", "4", "0"])


class RescueIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = make_cfg(self.tmp.name)
        self.media = make_media(self.tmp.name)
        self.log = Quiet()
        self.job = pipeline.VideoJob(self.media, SimpleNamespace(duration=3000.0, audio=[]), self.cfg,
                                     RunControl(), self.log)
        self.addCleanup(self.job.close)
        self.job.wav = Path(self.tmp.name) / "a.wav"
        make_wav(self.job.wav, 2)
        t = TextAlignTests("test_plain_offset")
        t.setUp()
        self.t = t
        self.content = write_srt([(c.start, c.end, c.text) for c in t.cues])
        self.cues = parse_cues(self.content, ".srt")
        self.calls = 0
        me = self
        self._gt = transcribe.get_transcriber

        class Fake:
            device = "cpu"

            def generate(self, audio, language, task="transcribe", progress=None, ctl=None, vad=None):
                me.calls += 1
                ws = me.t.words(lambda x: x - 31.0)
                if vad is False:
                    return [], None
                return [(w[0], w[1], w[2], [w], 0.0, -0.2) for w in ws], SimpleNamespace(duration=3000.0)

            def unload(self):
                pass
        transcribe.get_transcriber = lambda cfg, log, model=None: Fake()
        self._rc = transcribe.read_clip
        transcribe.read_clip = lambda *a: "clip"
        self.addCleanup(lambda: (setattr(transcribe, "get_transcriber", self._gt), setattr(transcribe, "read_clip", self._rc)))

    def rescue(self):
        return textalign.rescue_alignment(self.job, self.content, ".srt", self.cues, "en", self.cfg,
                                          RunControl(), self.log)

    def test_retimes_and_caches_the_transcript(self):
        r = self.rescue()
        self.assertIsNotNone(r, self.log.lines)
        out = parse_cues(r.content, ".srt")
        self.assertAlmostEqual(out[10].start, self.cues[10].start - 31.0 - 0.15, delta=0.5)
        first = self.calls
        self.job.__dict__["transcripts"].clear()           # a new run: only the disk cache remains
        self.assertIsNotNone(self.rescue())
        self.assertEqual(self.calls, first)                # no second transcription
        self.assertTrue(any((Path(self.tmp.name) / "transcripts").glob("*.json")))

    def test_inconclusive_language_detection_does_not_block_the_rescue(self):
        self.job.audio_lang = "?"                         # Whisper was unsure (music, noise): not 'foreign'
        self.assertIsNotNone(self.rescue())
        self.job.audio_lang = "ja"                        # a real different language: no text rescue
        self.assertIsNone(self.rescue())

    def test_wrong_language_or_disabled(self):
        self.cfg.data["anchors"]["enabled"] = False
        self.assertIsNone(self.rescue())

    def test_unrelated_subtitle_is_not_rescued(self):
        other = write_srt([(20 + i * 20.0, 23 + i * 20.0, f"completely unrelated pizza words {i} here today") for i in range(60)])
        r = textalign.rescue_alignment(self.job, other, ".srt", parse_cues(other, ".srt"), "en", self.cfg,
                                       RunControl(), self.log)
        self.assertIsNone(r)


class AdScanTests(unittest.TestCase):
    CUES = [(1.0, 3.0, "Downloaded from YTS.MX"), (4.0, 6.0, "I love Booking.com for hotels"),
            (7.0, 9.0, "Hello there, captain."), (10.0, 12.0, "Visit www.example-subs.net now"),
            (13.0, 15.0, "He said yes.No, wait."), (16.0, 18.0, "Closed captioning by wgbh.org"),
            (19.0, 21.0, "mail me at bob@gmail.com"), (22.0, 24.0, "Final line of dialogue")]

    def test_detection_matches_the_script_rules(self):
        cues = parse_cues(write_srt(self.CUES), ".srt")
        hits = adscan.scan_cues(cues, ["wgbh.org", "booking.com"])
        self.assertEqual([h.index for h in hits], [0, 3])
        self.assertEqual(adscan.scan_cues(cues, [])[1].match, "Booking.com")      # blacklist is case-insensitive

    def test_removal_keeps_every_other_line_untouched_and_the_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Show.en.srt"
            path.write_bytes(write_srt(self.CUES))
            n = adscan.remove_lines(path, [0, 3], Path(tmp), "removed")
            self.assertEqual(n, 2)
            out = parse_cues(path.read_bytes(), ".srt")
            self.assertEqual(len(out), len(self.CUES) - 2)
            self.assertEqual(out[0].text, "I love Booking.com for hotels")
            self.assertAlmostEqual(out[0].start, 4.0)                              # timing not touched
            self.assertTrue((Path(tmp) / "removed" / "Show.en.srt").exists())      # original kept

    def test_engine_status_and_remove(self):
        from subfetch import engine
        from subfetch.cache import CheckCache
        with tempfile.TemporaryDirectory() as tmp:
            m = make_media(tmp)
            sub = m.path.with_name(m.path.stem + ".en.srt")
            sub.write_bytes(write_srt(self.CUES))
            checks = CheckCache(Path(tmp) / "checks.json")
            checks.put(sub, "ok", "synced +0.0s", 0.0, 0.2, 8)
            cfg = make_cfg(tmp)
            e = engine.scan_entry(0, m.path, Path(tmp), cfg, checks, SimpleNamespace(get=lambda *a: None))
            self.assertIn("Ads/links", e.status)
            n = engine.remove_ad_lines(e, sub, [h.index for h in e.ads[sub]], cfg, checks, Path(tmp))
            self.assertEqual(n, len(e.ads.get(sub, [])) or n)
            self.assertNotIn("Ads/links", e.status)
            self.assertEqual(e.to_check, [])                                       # still counted as checked
            cfg.data["adscan"]["enabled"] = False
            self.assertEqual(engine.scan_entry(0, m.path, Path(tmp), cfg, checks,
                                               SimpleNamespace(get=lambda *a: None)).ads, {})


class AdGroupTests(unittest.TestCase):
    def test_same_link_in_many_files_is_one_group_and_removed_everywhere(self):
        from subfetch import engine
        from subfetch.cache import CheckCache
        with tempfile.TemporaryDirectory() as tmp:
            entries = []
            for n in (1, 2, 3):
                (Path(tmp) / f"S01E0{n}.mkv").write_bytes(b"x")
                m = make_media(tmp)
                m.path = Path(tmp) / f"S01E0{n}.mkv"
                sub = m.path.with_name(f"S01E0{n}.en.srt")
                cues = [(1.0, 2.0, "Watch Online Movies for FREE www.osdb.link/lm"), (3.0, 4.0, "Real dialogue here."),
                        (5.0, 6.0, "www.OpenSubtitles.org today" if n == 1 else "More real dialogue.")]
                sub.write_bytes(write_srt(cues))
                entries.append(engine.scan_entry(n, m.path, Path(tmp), make_cfg(tmp), CheckCache(Path(tmp) / "c.json"),
                                                 SimpleNamespace(get=lambda *a: None)))
            groups = engine.ad_groups(entries)
            self.assertEqual([len(g["items"]) for g in groups], [3, 1])             # osdb.link x3 together
            self.assertEqual(engine.ad_total(entries), 4)
            chosen = [it for it in groups[0]["items"]]                               # only the osdb group
            cfg = make_cfg(tmp)
            removed, files = engine.apply_ad_removal(chosen, cfg, None, Path(tmp))
            self.assertEqual((removed, files), (3, 3))
            left = parse_cues((Path(tmp) / "S01E01.en.srt").read_bytes(), ".srt")
            self.assertEqual([c.text for c in left], ["Real dialogue here.", "www.OpenSubtitles.org today"])
            self.assertEqual(engine.ad_total(entries), 1)                            # the other group stays


class DeepCheckTests(unittest.TestCase):
    def test_deep_check_retimes_a_late_subtitle_that_plain_sync_accepted(self):
        t = TextAlignTests("test_plain_offset")
        t.setUp()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(tmp, {("sync", "deep_check"): True})
            media = make_media(tmp)
            job = pipeline.VideoJob(media, SimpleNamespace(duration=3000.0, audio=[]), cfg, RunControl(), Quiet())
            job.wav = Path(tmp) / "a.wav"
            make_wav(job.wav, 2)
            # the transcript says the file is right for the first half and 6 s late afterwards
            truth = lambda x: x if x < 1200 else x - 6.0
            ws = t.words(truth)
            job.transcripts = {("medium", "en", "transcribe"): [(w[0], w[1], w[2], [w], 0.0, -0.2) for w in ws]}
            content = write_srt([(c.start, c.end, c.text) for c in t.cues])
            out = pipeline.SyncOutcome(content, "synced +0.0s")
            deep = pipeline._deep_step(job, out, ".srt", "en", cfg, RunControl(), Quiet(), lambda s: None)
            self.assertIsNotNone(deep)
            self.assertTrue(deep.rescued)
            res = parse_cues(deep.content, ".srt")
            self.assertAlmostEqual(res[100].start, truth(t.cues[100].start) - 0.15, delta=0.5)
            # a subtitle that is already right is left alone
            ws = t.words(lambda x: x)
            job.transcripts = {("medium", "en", "transcribe"): [(w[0], w[1], w[2], [w], 0.0, -0.2) for w in ws]}
            self.assertIsNone(pipeline._deep_step(job, out, ".srt", "en", cfg, RunControl(), Quiet(), lambda s: None))
            job.close()


class HeadPassTests(unittest.TestCase):
    def test_a_longer_start_of_the_same_sentence_replaces_the_late_one(self):
        main = [(24.96, 29.4, "4 0 speed 20 knots range 6000 yards", [], 0.0, -0.3)]
        head = [(23.74, 29.4, "Surface contact bearing 0 4 0 speed 20 knots range 6000 yards", [], 0.0, -0.3)]
        segs, n = transcribe.add_missed_speech(main, head, 150)
        self.assertEqual(n, 1)
        self.assertEqual(len(segs), 1)
        self.assertAlmostEqual(segs[0][0], 23.74)


class FakeTranscriber:
    """Stands in for faster-whisper: a 'heard' transcript of the cues of a fake episode."""
    device = "cuda"

    def __init__(self, segs, lang="en"):
        self.segs, self.lang, self.unloaded = segs, lang, False

    def transcribe(self, audio, language):
        return "hello", SimpleNamespace(language=self.lang, language_probability=0.95)

    head = None

    def generate(self, audio, language, task="transcribe", progress=None, ctl=None, vad=None):
        if vad is False:                                   # the opening pass without the speech detector
            return (self.head or []), SimpleNamespace(duration=150.0)
        self.args = (language, task)
        for i, s in enumerate(self.segs):
            ctl.checkpoint()
            progress((i + 1) / len(self.segs))
        return self.segs, SimpleNamespace(duration=100.0)

    def unload(self):
        self.unloaded = True


def fake_segments(n=40):
    out = []
    for i in range(n):
        t = 5 + i * 4.0
        words = f"this is spoken sentence number {i} in the show".split()
        out.append((t, t + 3.0, " ".join(words),
                    [(t + j * 0.3, t + j * 0.3 + 0.28, w) for j, w in enumerate(words)], 0.01, -0.2))
    return out


class GenerateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = make_cfg(self.tmp.name)
        self.media = make_media(self.tmp.name)
        self.log = Quiet()
        self.job = pipeline.VideoJob(self.media, SimpleNamespace(duration=200.0, audio=[]), self.cfg,
                                     RunControl(), self.log)
        self.addCleanup(self.job.close)
        self.job.wav = Path(self.tmp.name) / "a.wav"
        make_wav(self.job.wav, 120)
        self.fake = FakeTranscriber(fake_segments())
        self._orig = transcribe.get_transcriber
        transcribe.get_transcriber = lambda cfg, log, model=None: self.fake
        self.addCleanup(lambda: setattr(transcribe, "get_transcriber", self._orig))

    def test_generate_writes_whisper_srt(self):
        g = transcribe.generate_subtitle(self.job, "en", self.cfg, RunControl(), self.log, lambda s: None)
        self.assertEqual(g.path, generated_path(self.media.path, "en"))
        cues = parse_cues(g.path.read_bytes(), ".srt")
        self.assertGreaterEqual(len(cues), 40)
        self.assertFalse(self.fake.unloaded)                      # the cached model is reused by default
        self.assertEqual(self.fake.args, ("en", "transcribe"))

    def test_unload_after_each_transcript_can_be_enabled(self):
        self.cfg.set("transcribe", "unload_after", True)
        transcribe.generate_subtitle(self.job, "en", self.cfg, RunControl(), self.log, lambda s: None)
        self.assertTrue(self.fake.unloaded)

    def test_foreign_audio_is_translated_for_english(self):
        self.fake.lang = "ja"
        g = transcribe.generate_subtitle(self.job, "en", self.cfg, RunControl(), self.log, lambda s: None)
        self.assertEqual(self.fake.args, ("ja", "translate"))
        self.assertEqual(g.lang, "en")
        self.assertIn("translated", g.note)

    def test_whisper_does_not_save_a_wrong_language_fallback(self):
        from subfetch.errors import SubfetchError
        self.fake.lang = "en"
        with self.assertRaisesRegex(SubfetchError, "but not into \\[nl\\]"):
            transcribe.generate_subtitle(self.job, "nl", self.cfg, RunControl(), self.log, lambda s: None)
        self.assertFalse(generated_path(self.media.path, "en").exists())

    def test_stop_discards_everything(self):
        ctl = RunControl()
        ctl.stop()
        from subfetch.errors import StopRequested
        with self.assertRaises(StopRequested):
            transcribe.generate_subtitle(self.job, "en", self.cfg, ctl, self.log, lambda s: None)
        self.assertFalse(generated_path(self.media.path, "en").exists())
        self.assertTrue(self.fake.unloaded)                       # GPU memory is freed even on Stop

    def test_too_little_speech_is_an_error(self):
        self.fake.segs = fake_segments(3)
        from subfetch.errors import SubfetchError
        with self.assertRaises(SubfetchError):
            transcribe.generate_subtitle(self.job, "en", self.cfg, RunControl(), self.log, lambda s: None)

    def test_process_video_fallback_and_replacement(self):
        cfg = make_cfg(self.tmp.name, {("transcribe", "auto"): True})
        orig_extract = pipeline.extract_audio
        pipeline.extract_audio = lambda *a, **k: self.job.wav
        self.addCleanup(lambda: setattr(pipeline, "extract_audio", orig_extract))
        res = pipeline.process_video(self.media, [], cfg, RunControl(), self.log, probe=None, langs=["en"],
                                     root=Path(self.tmp.name))
        self.assertTrue(generated_path(self.media.path, "en").exists(), self.log.lines)
        self.assertTrue(res.status.startswith("Generated"), res.status)
        self.assertEqual(res.done_langs, [])                      # still 'missing' a real subtitle
        # a real subtitle arrives later: the generated one is retired to removed/
        moved = transcribe.retire_generated(self.media.path, "en", Path(self.tmp.name), "removed", self.log)
        self.assertEqual(len(moved), 1)
        self.assertFalse(generated_path(self.media.path, "en").exists())
        self.assertTrue(list((Path(self.tmp.name) / "removed").glob("*.whisper.srt")))

    def test_auto_can_be_disabled(self):
        cfg = make_cfg(self.tmp.name, {("transcribe", "auto"): False})
        orig_extract = pipeline.extract_audio
        pipeline.extract_audio = lambda *a, **k: self.job.wav
        self.addCleanup(lambda: setattr(pipeline, "extract_audio", orig_extract))
        pipeline.process_video(self.media, [], cfg, RunControl(), self.log, probe=None, langs=["en"],
                               root=Path(self.tmp.name))
        self.assertFalse(generated_path(self.media.path, "en").exists())

    def test_fallback_generation_failure_is_in_result_status(self):
        from subfetch.errors import SubfetchError
        orig = pipeline.generate_subtitle
        pipeline.generate_subtitle = lambda *a, **k: (_ for _ in ()).throw(
            SubfetchError("Whisper found too little speech (3 lines)"))
        self.addCleanup(lambda: setattr(pipeline, "generate_subtitle", orig))
        res = pipeline.process_video(self.media, [], self.cfg, RunControl(), self.log, probe=None,
                                     langs=["en"], root=Path(self.tmp.name))
        self.assertIn("Whisper found too little speech", res.status)


class ProviderTests(unittest.TestCase):
    def test_osorg_search_and_download(self):
        from subfetch.providers import opensubtitles_org as osorg
        item = {"IDSubtitleFile": "1", "SubFormat": "srt", "SubLanguageID": "eng", "SeriesSeason": "1",
                "SeriesEpisode": "2", "MovieReleaseName": "Show.S01E02.720p", "SubHearingImpaired": "0",
                "MatchedBy": "moviehash", "SubDownloadLink": "https://dl.example/1.gz", "SubtitlesLink": "p",
                "UserNickName": "bob"}
        wrong_ep = dict(item, IDSubtitleFile="2", SeriesEpisode="5", SubDownloadLink="https://dl.example/2.gz")
        non_srt = dict(item, IDSubtitleFile="3", SubFormat="sub", SubDownloadLink="https://dl.example/3.gz")
        urls = []

        def fake_get(url, timeout=30, retries=3, headers=None):
            urls.append(url)
            if url.endswith(".gz"):
                return gzip.compress(b"1\n00:00:01,000 --> 00:00:02,000\nhi\n")
            return json.dumps([item, wrong_ep, non_srt]).encode()
        orig = osorg.http_get
        osorg.http_get = fake_get
        try:
            with tempfile.TemporaryDirectory() as tmp:
                m = make_media(tmp)
                m.path.write_bytes(b"x" * 300000)
                m.series_imdb_id, m.imdb_id = "tt0112178", "tt0613353"
                p = osorg.OpenSubtitlesOrgProvider(make_cfg(tmp))
                cands = p.search(m, "en")
                self.assertEqual(len(cands), 1)                    # wrong episode and non-srt dropped
                self.assertTrue(cands[0].hash_match)
                self.assertTrue(any("moviehash-" in u and "sublanguageid-eng" in u for u in urls))
                self.assertTrue(any("imdbid-613353" in u for u in urls))
                self.assertTrue(any("episode-2/imdbid-112178/season-1" in u for u in urls))
                self.assertIn(b"hi", p.download(cands[0], m))
                self.assertEqual(p.search(m, "xx"), [])            # unsupported language: no request
        finally:
            osorg.http_get = orig

    def test_osorg_quota_disables(self):
        from subfetch.errors import QuotaError
        from subfetch.providers import opensubtitles_org as osorg
        orig = osorg.http_get

        def boom(*a, **k):
            raise QuotaError("429")
        osorg.http_get = boom
        try:
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ProviderDisabled):
                    osorg.OpenSubtitlesOrgProvider(make_cfg(tmp)).search(make_media(tmp), "en")
        finally:
            osorg.http_get = orig

    def test_auto_free_provider_added(self):
        from subfetch.providers import build_providers
        with tempfile.TemporaryDirectory() as tmp:
            names = [p.name for p in build_providers(make_cfg(tmp), lambda m: None)]
            self.assertIn("osorg", names)
            off = [p.name for p in build_providers(make_cfg(tmp, {("providers", "auto_free"): False}),
                                                   lambda m: None)]
            self.assertNotIn("osorg", off)


class TranscribeQualityTests(unittest.TestCase):
    def seg(self, start, text, dur=2.5, lp=-0.3, ns=0.01):
        words = text.split()
        step = dur / len(words)
        return (start, start + dur, text,
                [(start + i * step, start + (i + 1) * step - 0.02, w) for i, w in enumerate(words)], ns, lp)

    def test_lead_in_shows_lines_early_but_never_overlaps(self):
        segs = [self.seg(10.0, "First line of dialogue here.", 2.0), self.seg(12.1, "Second follows right away", 2.0)]
        plain = transcribe.build_cues(segs)
        early = transcribe.build_cues(segs, lead_in=0.25)
        self.assertAlmostEqual(early[0][0], plain[0][0] - 0.25, places=2)
        self.assertLess(early[0][1], early[1][0])
        self.assertGreaterEqual(early[0][1] - early[0][0], 0.4)
        self.assertGreaterEqual(transcribe.build_cues([self.seg(0.1, "At the very start", 2)], lead_in=0.25)[0][0], 0)

    def test_missed_opening_sentence_is_recovered(self):
        main = [self.seg(20.0, "The main pass starts here late", 3)]
        head = [self.seg(4.0, "Admiral we have a problem sir", 3),            # lost by the first pass
                self.seg(20.2, "The main pass starts here late", 3),         # same as main: not added twice
                self.seg(8.0, "Probably hallucinated music words", 2, lp=-1.4),
                self.seg(12.0, "Subtitles by the Amara.org community", 2),
                self.seg(160.0, "Outside the opening window entirely", 2)]
        out, added = transcribe.add_missed_speech(main, head, 150.0)
        self.assertEqual(added, 1)
        self.assertEqual([s[2] for s in out], ["Admiral we have a problem sir", "The main pass starts here late"])

    def test_generate_adds_the_opening(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = make_cfg(tmp.name)
        media = make_media(tmp.name)
        job = pipeline.VideoJob(media, SimpleNamespace(duration=200.0, audio=[]), cfg, RunControl(), Quiet())
        self.addCleanup(job.close)
        job.wav = Path(tmp.name) / "a.wav"
        make_wav(job.wav, 160)
        fake = FakeTranscriber(fake_segments())
        fake.head = [self.seg(0.5, "Welcome back to the show everybody", 3)]
        orig = transcribe.get_transcriber
        transcribe.get_transcriber = lambda c, l, model=None: fake
        self.addCleanup(lambda: setattr(transcribe, "get_transcriber", orig))
        g = transcribe.generate_subtitle(job, "en", cfg, RunControl(), Quiet(), lambda s: None)
        first = parse_cues(g.path.read_bytes(), ".srt")[0]
        self.assertEqual(first.text, "Welcome back to the show everybody")


class LocalSyncTests(unittest.TestCase):
    """Part-by-part re-timing against a synthetic speech mask (no audio needed)."""

    TOTAL = 3000.0

    def setUp(self):
        import random

        import numpy as np
        self.np = np
        rnd = random.Random(3)
        t, self.speech = 5.0, []
        while t < self.TOTAL - 10:
            d = rnd.uniform(1.5, 4.0)
            self.speech.append((t, t + d))
            t += d + rnd.uniform(0.6, 5.0)
        self.mask = np.zeros(int(self.TOTAL / 0.03) + 10, dtype=bool)
        for a, b in self.speech:
            self.mask[int(a / 0.03):int(b / 0.03)] = True
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = make_cfg(self.tmp.name)

    def cues_with(self, shift):
        return [Cue(a + shift(a), b + shift(b), f"line {i} spoken here") for i, (a, b) in enumerate(self.speech)]

    def run_local(self, cues):
        from subfetch import localsync
        data = write_srt([(c.start, c.end, c.text) for c in cues])
        return localsync.local_resync(self.mask, data, ".srt", parse_cues(data, ".srt"), self.TOTAL, self.cfg)

    def test_consistent_subtitle_is_left_alone(self):
        self.assertIsNone(self.run_local(self.cues_with(lambda t: 0.0)))
        self.assertIsNone(self.run_local(self.cues_with(lambda t: 0.1)))          # small constant error: not a 'parts' issue

    def test_drift_between_parts_is_corrected(self):
        drift = lambda t: 0.0 if t < 900 else min((t - 900) * 0.0008, 0.9)         # 0 -> +0.9 s late by the end
        fix = self.run_local(self.cues_with(drift))
        self.assertIsNotNone(fix)
        out = parse_cues(fix.content, ".srt")
        errs = [abs(o.start - a) for o, (a, _) in zip(out, self.speech)]
        self.assertLess(self.np.mean(errs), 0.15)
        self.assertLess(max(errs), 0.5)
        self.assertIn("part by part", fix.detail)

    def test_a_joined_file_with_a_step_is_corrected(self):
        step = lambda t: 0.0 if t < 1500 else -0.7
        fix = self.run_local(self.cues_with(step))
        self.assertIsNotNone(fix)
        out = parse_cues(fix.content, ".srt")
        errs = [abs(o.start - a) for o, (a, _) in zip(out, self.speech)]
        self.assertLess(self.np.mean(errs), 0.2)

    def test_unrelated_subtitle_is_never_touched(self):
        import random
        rnd = random.Random(99)
        cues = [Cue(t, t + 2.5, f"other {i} words here") for i, t in
                enumerate(sorted(rnd.uniform(5, self.TOTAL - 10) for _ in range(600)))]
        self.assertIsNone(self.run_local(cues))


class EntryTests(unittest.TestCase):
    def test_refresh_decision_uses_all_languages_after_settings_change(self):
        from subfetch import engine
        from subfetch.probe import ProbeInfo, SubTrack
        with tempfile.TemporaryDirectory() as tmp:
            media = make_media(tmp)
            generated_path(media.path, "en").write_text("English fallback")
            cfg = make_cfg(tmp)
            probe = ProbeInfo(subs=[SubTrack(index=1, codec="subrip", lang="en")])
            entry = engine.scan_entry(
                0, media.path, Path(tmp), cfg, None,
                SimpleNamespace(get=lambda *a: probe))
            self.assertEqual(entry.missing, [])

            cfg.set("general", "languages", ["nl", "fr"])
            cfg.set("internal", "policy", "target")
            engine.refresh_decision(entry, cfg, None)

            self.assertEqual(entry.missing, ["nl", "fr"])
            self.assertEqual(entry.action, "fetch")

    def test_remove_external_moves_never_deletes_and_updates_status(self):
        from subfetch import engine
        from subfetch.cache import CheckCache
        with tempfile.TemporaryDirectory() as tmp:
            m = make_media(tmp)
            sub = m.path.with_name(m.path.stem + ".en.srt")
            sub.write_text("x")
            cfg = make_cfg(tmp)
            checks = CheckCache(Path(tmp) / "checks.json")
            checks.put(sub, "ok", "fine", 0.0, 0.1, 5)
            entry = engine.scan_entry(0, m.path, Path(tmp), cfg, checks, SimpleNamespace(get=lambda *a: None))
            self.assertEqual(entry.missing, [])
            ex = entry.externals[0]
            dest = engine.remove_external(entry, ex, cfg, checks, Path(tmp))
            self.assertFalse(sub.exists())
            self.assertTrue(dest.exists())                          # moved to removed/, not deleted
            self.assertEqual(dest.parent.name, "removed")
            self.assertEqual(entry.missing, ["en"])
            self.assertEqual(entry.status, "Missing")
            self.assertIsNone(checks.get(sub))

    def test_generated_subtitle_can_be_removed_too(self):
        from subfetch import engine
        with tempfile.TemporaryDirectory() as tmp:
            m = make_media(tmp)
            gp = generated_path(m.path, "en")
            gp.write_text("x")
            cfg = make_cfg(tmp, {("external", "trust_generated"): False})
            entry = engine.scan_entry(0, m.path, Path(tmp), cfg, SimpleNamespace(get=lambda *a: None),
                                      SimpleNamespace(get=lambda *a: None))
            self.assertTrue(entry.status.startswith("Generated"))
            engine.remove_external(entry, entry.externals[0], cfg, None, Path(tmp))
            self.assertEqual(entry.status, "Missing")

    def test_stale_ok_result_from_a_looser_tolerance_is_rechecked(self):
        from subfetch import engine
        from subfetch.cache import CheckCache
        with tempfile.TemporaryDirectory() as tmp:
            m = make_media(tmp)
            sub = m.path.with_name(m.path.stem + ".en.srt")
            sub.write_text("x")
            checks = CheckCache(Path(tmp) / "checks.json")
            checks.put(sub, "ok", "synced -1.2s", -1.21, 0.15, 800)           # what the old 1.5 s tolerance let through
            entry = engine.scan_entry(0, m.path, Path(tmp), make_cfg(tmp), checks,
                                      SimpleNamespace(get=lambda *a: None))
            self.assertEqual(len(entry.to_check), 1)                           # ... is checked again now
            checks.put(sub, "ok", "synced -0.1s", -0.1, 0.15, 800)
            entry = engine.scan_entry(0, m.path, Path(tmp), make_cfg(tmp), checks,
                                      SimpleNamespace(get=lambda *a: None))
            self.assertEqual(len(entry.to_check), 0)

    def test_check_mode_rechecks_cached_files_and_changes_nothing(self):
        from subfetch import engine
        from subfetch.cache import CheckCache
        with tempfile.TemporaryDirectory() as tmp:
            m = make_media(tmp)
            sub = m.path.with_name(m.path.stem + ".en.srt")
            sub.write_text("x")
            checks = CheckCache(Path(tmp) / "checks.json")
            checks.put(sub, "ok", "synced -0.1s", -0.1, 0.15, 800)               # cached as fine
            cfg = make_cfg(tmp)
            entry = engine.scan_entry(0, m.path, Path(tmp), cfg, checks, SimpleNamespace(get=lambda *a: None))
            self.assertEqual(entry.to_check, [])
            seen = []
            orig = pipeline.check_existing
            pipeline.check_existing = lambda job, ex, *a, **k: (seen.append(ex.path) or
                                                                pipeline.CheckResult(ex.path, "en", "out_of_sync", "+3.0s", 3.0, 0.2, 5))
            try:
                status = engine.run_entry(entry, "check", [], cfg, RunControl(), Quiet(), lambda s: None, None,
                                          checks, Path(tmp))
            finally:
                pipeline.check_existing = orig
            self.assertEqual(seen, [sub])                                           # cache ignored
            self.assertTrue(sub.exists())                                           # nothing moved or fetched
            self.assertIn("out of sync", status.lower())

    def test_old_config_values_are_migrated(self):
        from subfetch.config import dumps
        with tempfile.TemporaryDirectory() as tmp:
            old = copy.deepcopy(DEFAULTS)
            old["general"].pop("config_version", None)
            old["external"]["max_offset_ok"] = 1.5
            p = Path(tmp) / "config.toml"
            p.write_text(dumps(old), encoding="utf-8")
            cfg = Config.load(p)
            self.assertEqual(cfg.get("external", "max_offset_ok"), 0.25)
            old["external"]["max_offset_ok"] = 0.8                              # a value the user chose is kept
            old["general"].pop("config_version", None)
            p.write_text(dumps(old), encoding="utf-8")
            self.assertEqual(Config.load(p).get("external", "max_offset_ok"), 0.8)

    def test_generated_trust_default_migrates_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "config.toml"
            p.write_text("[general]\nconfig_version = 3\n[external]\ntrust_generated = false\n",
                         encoding="utf-8")
            cfg = Config.load(p)
            self.assertTrue(cfg.get("external", "trust_generated"))

    def test_whisper_is_kept_loaded_by_default_and_migrated(self):
        self.assertFalse(make_cfg(".").get("transcribe", "unload_after"))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "config.toml"
            p.write_text("[general]\nconfig_version = 4\n[transcribe]\nunload_after = true\n",
                         encoding="utf-8")
            cfg = Config.load(p)
            self.assertFalse(cfg.get("transcribe", "unload_after"))

    def test_folder_list_round_trips_and_is_capped_at_two(self):
        from subfetch.config import dumps
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "config.toml"
            p.write_text(dumps({"general": {"folder": r"D:\Movies",
                                           "folders": [r"D:\Movies", "  ", r"D:\Series", r"D:\Movies", r"E:\Other"],
                                           "config_version": VERSION}}), encoding="utf-8")
            cfg = Config.load(p)
            self.assertEqual(cfg.folders(), [r"D:\Movies", r"D:\Series"])   # trimmed, de-duplicated, max two

    def test_old_config_remembers_the_folder_in_use(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "config.toml"
            p.write_text("[general]\nconfig_version = 5\nfolder = \"C:\\\\Videos\"\n", encoding="utf-8")
            cfg = Config.load(p)
            self.assertEqual(cfg.folders(), [r"C:\Videos"])                  # the active folder is remembered
            self.assertEqual(cfg.get("general", "config_version"), VERSION)
            self.assertEqual(Config.load(p).folders(), [r"C:\Videos"])       # the saved list is normalized

    def test_legacy_json_import_seeds_the_folder_list(self):
        import json
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "old.json"
            old.write_text(json.dumps({"api_key": "k", "folder": r"D:\TV"}), encoding="utf-8")
            with mock.patch("subfetch.config.LEGACY_JSON", old):
                cfg = Config.load(Path(tmp) / "nope" / "config.toml")
            self.assertEqual(cfg.folders(), [r"D:\TV"])                       # first switcher slot
            self.assertEqual(cfg.get("general", "folder"), r"D:\TV")


    def test_existing_folder_list_survives_migration(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "config.toml"
            p.write_text("[general]\nconfig_version = 5\nfolder = \"C:\\\\Videos\"\n"
                         "folders = [\"D:\\\\Movies\", \"D:\\\\Series\", \"D:\\\\Other\"]\n", encoding="utf-8")
            cfg = Config.load(p)
            self.assertEqual(cfg.folders(), [r"D:\Movies", r"D:\Series"])    # user's list is kept (capped at two)
            self.assertEqual(cfg.get("general", "folder"), r"C:\Videos")     # ... and the active folder unchanged


class SyncStepLocalTests(unittest.TestCase):
    def test_local_fix_marks_an_existing_file_out_of_sync(self):
        # an otherwise fine subtitle (ffsubsync offset ~0) whose parts disagree is reported and fixable
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = make_cfg(tmp.name)
        media = make_media(tmp.name)
        log = Quiet()
        job = pipeline.VideoJob(media, SimpleNamespace(duration=3000.0, audio=[]), cfg, RunControl(), log)
        self.addCleanup(job.close)
        job.wav = Path(tmp.name) / "a.wav"
        make_wav(job.wav, 2)
        content, _ = make_srt(80, 30.0)
        saved = {n: getattr(pipeline, n) for n in ("get_sync_command", "sync_subtitle", "local_resync", "verify_candidate")}
        self.addCleanup(lambda: [setattr(pipeline, k, v) for k, v in saved.items()])
        pipeline.get_sync_command = lambda cfg: (["ffs"], "ok")
        pipeline.sync_subtitle = lambda cmd, ref, src, dst, *a, **k: (Path(dst).write_bytes(Path(src).read_bytes()),
                                                                      SyncResult(True, offset=0.05, ratio=0.2))[1]
        from subfetch import localsync
        pipeline.local_resync = lambda *a, **k: localsync.LocalFix(content, "timing differed between parts (-0.4..+0.6s over 9 parts) - re-timed part by part", 0.6, 9)
        pipeline.verify_candidate = lambda *a, **k: verify.VerifyResult("pass", "text", "ok")
        job.mask = object()                                   # pretend the speech mask exists
        path = Path(tmp.name) / "Show - S01E02 [x].en.srt"
        path.write_bytes(content)
        from subfetch.subs import ExternalSub
        cr = pipeline.check_existing(job, ExternalSub(path, "en"), cfg, RunControl(), log, lambda s: None)
        self.assertEqual(cr.status, "out_of_sync")
        self.assertIn("part by part", cr.detail)


class FakeModelTests(unittest.TestCase):
    """Transcriber.generate against a fake faster_whisper (old-version kwargs, CUDA failure, Stop)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = make_cfg(self.tmp.name, {("verify", "device"): "cuda"})
        me = self
        me.calls, me.fail_cuda, me.old_version = [], False, False

        class Word:
            def __init__(s, st, en, w):
                s.start, s.end, s.word = st, en, w

        class Seg:
            def __init__(s, i):
                s.start, s.end, s.text = i * 3.0, i * 3.0 + 2.5, f" line {i} "
                s.words = [Word(s.start, s.end, f" line"), Word(s.start, s.end, f"{i}")]
                s.no_speech_prob, s.avg_logprob = 0.0, -0.2

        class Model:
            def __init__(s, name, device, compute_type):
                s.device = device
                me.calls.append(("init", device))

            def transcribe(s, audio, **kw):
                if me.old_version and "hallucination_silence_threshold" in kw:
                    raise TypeError("unexpected keyword argument")
                if me.fail_cuda and s.device == "cuda":
                    def boom():
                        raise RuntimeError("CUDA out of memory")
                        yield
                    return boom(), SimpleNamespace(duration=30.0)
                me.calls.append(("transcribe", s.device, kw.get("task"), kw.get("language")))
                return (Seg(i) for i in range(10)), SimpleNamespace(duration=30.0)

        mod = types.ModuleType("faster_whisper")
        mod.WhisperModel = Model
        self._old = sys.modules.get("faster_whisper")
        sys.modules["faster_whisper"] = mod
        self.addCleanup(lambda: sys.modules.__setitem__("faster_whisper", self._old) if self._old
                        else sys.modules.pop("faster_whisper", None))
        self.tr = verify.Transcriber(self.cfg, Quiet(), "medium")

    def test_generate_streams_progress(self):
        seen = []
        segs, info = self.tr.generate("x.wav", "en", "transcribe", seen.append, RunControl())
        self.assertEqual(len(segs), 10)
        self.assertEqual(segs[0][2], "line 0")
        self.assertEqual(segs[0][3][0][2], "line")
        self.assertGreater(seen[-1], 0.95)

    def test_old_faster_whisper_without_hallucination_option(self):
        self.old_version = True
        segs, _ = self.tr.generate("x.wav", "en", "transcribe", None, RunControl())
        self.assertEqual(len(segs), 10)

    def test_cuda_failure_falls_back_to_cpu(self):
        self.fail_cuda = True
        segs, _ = self.tr.generate("x.wav", "en", "transcribe", None, RunControl())
        self.assertEqual(len(segs), 10)
        self.assertEqual(self.tr.device, "cpu")

    def test_stop_is_not_swallowed_as_a_cuda_error(self):
        from subfetch.errors import StopRequested
        ctl = RunControl()
        ctl.stop()
        with self.assertRaises(StopRequested):
            self.tr.generate("x.wav", "en", "transcribe", None, ctl)
        self.assertEqual(self.tr.device, "cuda")            # did NOT switch to CPU


class LoadedModelsTests(unittest.TestCase):
    """verify.loaded_models() feeds the header's Whisper status chip."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = make_cfg(self.tmp.name, {("verify", "device"): "cuda"})
        self._cache = verify._transcribers
        verify._transcribers = {}
        self.addCleanup(lambda: setattr(verify, "_transcribers", self._cache))

        class Model:
            def __init__(s, name, device, compute_type):
                s.device = device

            def transcribe(s, audio, **kw):
                return iter(()), SimpleNamespace(duration=30.0)

        mod = types.ModuleType("faster_whisper")
        mod.WhisperModel = Model
        self._old = sys.modules.get("faster_whisper")
        sys.modules["faster_whisper"] = mod
        self.addCleanup(lambda: sys.modules.__setitem__("faster_whisper", self._old) if self._old
                        else sys.modules.pop("faster_whisper", None))

    def test_reports_nothing_until_a_model_is_loaded(self):
        self.assertEqual(verify.loaded_models(), [])
        verify.get_transcriber(self.cfg, Quiet(), "medium")          # built but never loaded
        self.assertEqual(verify.loaded_models(), [])

    def test_reports_name_device_and_compute_once_loaded(self):
        tr = verify.get_transcriber(self.cfg, Quiet(), "medium")
        tr.generate("x.wav", "en", progress=None, ctl=RunControl())
        self.assertEqual(verify.loaded_models(), [("medium", "cuda", "int8_float16")])
        tr.unload()
        self.assertEqual(verify.loaded_models(), [])

    def test_unload_transcribers_clears_every_cached_model(self):
        big = verify.get_transcriber(self.cfg, Quiet(), "large-v3")  # generation uses a bigger model
        small = verify.get_transcriber(self.cfg, Quiet(), "small")
        for tr in (big, small):
            tr.generate("x.wav", "en", progress=None, ctl=RunControl())
        self.assertEqual(sorted(m[0] for m in verify.loaded_models()), ["large-v3", "small"])
        verify.unload_transcribers()
        self.assertEqual(verify.loaded_models(), [])


if __name__ == "__main__":
    unittest.main()
