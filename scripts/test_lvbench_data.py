"""Offline tests for the LVBench downloader. Run with python scripts/test_lvbench_data.py."""

import contextlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import lvbench_data as lv


class DownloadTest(unittest.TestCase):
    def setUp(self):
        data = tempfile.TemporaryDirectory()
        self.addCleanup(data.cleanup)
        self.root = Path(data.name)
        self.dest = self.root / "local"
        self.specs = json.loads(
            Path(lv.__file__).with_name("lvbench_archives.json").read_text()
        )
        self.media = self.root / "datasets" / lv.MEDIA
        self.media.mkdir(parents=True)
        # Exercise all 103 paths with tiny local archives, including a ZIP64 member.
        for item in self.specs:
            archive = self.media / item["name"]
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
                for name in item["files"]:
                    with z.open(name, "w", force_zip64=True) as f:
                        f.write(name.encode())
                    info = z.getinfo(name)
                    item["files"][name] = [info.file_size, f"{info.CRC:08x}"]
            item.update(size=archive.stat().st_size, sha256=lv.sha256(archive))

    def prepare(self, check=False):
        with patch.object(lv, "annotations"), contextlib.redirect_stdout(io.StringIO()):
            lv.prepare(self.dest, self.specs, self.root.as_uri(), check)

    def test_partial_resume_and_offline_recheck(self):
        name = self.specs[0]["name"]
        part = self.dest / ".lvbench-cache" / (name + ".part")
        part.parent.mkdir(parents=True)
        part.write_bytes((self.media / name).read_bytes()[:15])
        self.prepare()
        self.assertFalse(part.exists())
        self.assertEqual(len(list((self.dest / "videos").glob("*.mp4"))), 103)
        with patch.object(lv, "fetch", side_effect=AssertionError):
            self.prepare()
            self.prepare(check=True)
        target = self.dest / "videos" / next(iter(self.specs[0]["files"]))
        target.write_bytes(b"x" * target.stat().st_size)
        with self.assertRaisesRegex(ValueError, "differs"):
            self.prepare()
        self.assertTrue(target.read_bytes().startswith(b"x"))
        target.unlink()
        with self.assertRaisesRegex(ValueError, "Missing videos"):
            self.prepare(check=True)
        self.prepare()
        self.assertEqual(target.read_text(), target.name)

    def test_bad_sha_never_publishes(self):
        self.specs[0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.prepare()
        self.assertFalse(list((self.dest / "videos").iterdir()))

    def test_bad_member_crc(self):
        item = self.specs[0]
        item["files"][next(iter(item["files"]))][1] = "00000000"
        with self.assertRaisesRegex(ValueError, "ZIP metadata"):
            self.prepare()

    def test_annotation_rules(self):
        q = {"answer": "A", "question": "What?", "question_type": ["event"]}
        intervals = [
            "00:00-01:00",
            "00:00-01:01",
            "01:29-01:30",
            "00:04-00:04",
            "None-None",
            "01:28-01:29",
        ]
        record = {
            "key": "a",
            "video_info": {"duration_minutes": 3},
            "qa": [dict(q, uid=i, time_reference=t) for i, t in enumerate(intervals)],
        }
        raw = json.dumps(record).encode()
        self.assertEqual([r["uid"] for r in lv.select_rows(raw)], ["0", "5"])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            lv.subset(raw)
        expected = lv.hashlib.sha256(raw).hexdigest()
        with (
            patch.object(lv, "META_SHA", expected),
            self.assertRaisesRegex(ValueError, "Selected IDs"),
        ):
            lv.subset(raw)


if __name__ == "__main__":
    unittest.main()
