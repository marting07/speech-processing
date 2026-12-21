"""B1 conformance and negative cases. Mutate temporary copies, never the shared package."""
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.corpus_exchange import load_package, check_isolation, parse, lines
from experiments.corpus_fixture import export
from experiments.corpus_scoring import read_outputs, score
from scripts.corpus_exchange_b1 import contract, verify, PACKAGE
from speech_processing.recognition.sequence_metrics import align


def write_rows(path, rows):
    data = "".join(json.dumps(row) + "\n" for row in rows).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


class ExchangeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root = self.tmp / "valid"
        self.assertEqual(export(self.root), PACKAGE)
        self.batch = load_package(self.root/"package", PACKAGE)
        self.fixture = self.root/"fixture"

    def tearDown(self):
        self.assertEqual(verify(self.root)["scores"]["samples"], 328000)

    def mutate(self, table, edit):
        tmp = Path(self.enterContext(TemporaryDirectory())).resolve()
        pkg = copytree(self.root/"package", tmp/"altered")
        descriptor = pkg/"package.json"
        data = json.loads(descriptor.read_bytes())
        if table == "package":
            edit(data)
        else:
            path = pkg/(table+".jsonl")
            rows = lines(path.read_bytes())
            edit(rows)
            data[table+"_sha256"] = write_rows(path, rows)
        return pkg, write_rows(descriptor, [data])

    def test_reproducible_and_exclusive(self):
        other = self.tmp/"second"
        self.assertEqual(export(other), PACKAGE)
        files = [p for p in self.root.rglob("*") if p.is_file()]
        self.assertEqual(len(files), 14)
        for p in files:
            self.assertEqual(p.read_bytes(), (other/p.relative_to(self.root)).read_bytes())
        with self.assertRaises(FileExistsError):
            export(self.root)
        with self.assertRaises(ValueError):
            load_package(self.root/"package", "0"*64)
        with self.assertRaises(ValueError):
            load_package(self.root/"package", PACKAGE, role="test")

    def test_contract_and_output_pins(self):
        with patch("scripts.corpus_exchange_b1.subprocess.check_output", return_value=b"changed"):
            with self.assertRaisesRegex(ValueError, "revision"):
                contract()
        other = copytree(self.root, self.tmp/"output-changed")
        path = other/"fixture/hypotheses.jsonl"
        write_rows(path, reversed(lines(path.read_bytes())))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify(other)

    def test_reference_isolation_and_order_independence(self):
        seen = []
        def factory():
            received = []
            seen.append(received)
            def acoustic_only(samples):
                self.assertFalse(samples.flags.writeable)
                self.assertEqual(samples.dtype.str, "<i2")
                received.append(samples.tobytes())
                return ""
            return acoustic_only
        hypotheses = self.batch.decode(factory)
        self.assertEqual(len(seen), 8)
        self.assertEqual([s[0] for s in seen], list(self.batch.pcm.values()))
        self.assertEqual(set(hypotheses.values()), {""})
        shuffled = load_package(*self.mutate("references", lambda rows: rows.reverse()))
        self.assertEqual(shuffled.references, self.batch.references)
        self.assertEqual(shuffled.pcm, self.batch.pcm)

    def test_fixed_scores_and_tie_break(self):
        report = verify(self.root)["scores"]
        self.assertEqual((report["wer"], report["exact_rate"]), (.5, 1/6))
        self.assertEqual("".join(e.op for e in align("12", "21")), "ICD")
        self.assertEqual([report["controls"][name]["per_minute"]
                          for name in ("silence", "noise", "combined")], [12, 0, 8])
        self.assertIsNone(report["rtf"])
        self.assertEqual(report["first_partial_ms"]["n"], 0)

    def test_time_units_not_latency_as_rtf(self):
        fixture = copytree(self.fixture, self.tmp/"timed")
        profile = parse((fixture/"profile.json").read_bytes())
        profile.update(engine="mock", streaming=True, block_samples=320,
                       model_sha256="a"*64, config_sha256="b"*64)
        write_rows(fixture/"profile.json", [profile])
        path = fixture/"hypotheses.jsonl"
        rows = lines(path.read_bytes())
        for i, row in enumerate(rows):
            row.update(first_partial_ms=i*10 if i<4 else None, finalize_ms=i+1, compute_ms=205)
        write_rows(path, rows)
        results = score(self.batch, read_outputs(fixture, self.batch))
        self.assertEqual(results["first_partial_ms"], dict(n=4, median=15, p95=30))
        self.assertEqual(results["finalize_ms"], dict(n=8, median=4.5, p95=8))
        self.assertAlmostEqual(results["rtf"], .08)

    def test_no_real_permissions_or_fake_seal(self):
        for field, value in (("protocol", "pilot"), ("protocol", "personal"),
                             ("authorization_id", "fake"), ("seal_sha256", "0"*64),
                             ("seal_version", "studio-split-v1"), ("schema", "v2"),
                             ("excluded", False), ("recordings", 7), ("role", "train"),
                             ("created_utc", "not-utc"), ("unexpected", "field")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                load_package(*self.mutate("package", lambda d: d.update({field: value})))

    def test_reject_missing_extra_duplicated_or_invalid_reference(self):
        edits = [lambda rows: rows.pop(), lambda rows: rows.append(rows[0]),
                 lambda rows: rows[1].update(digits=6), lambda rows: rows[1].update(digits="6"),
                 lambda rows: rows[1].update(verified=1), lambda rows: rows[0].update(pause="no"),
                 lambda rows: rows[-1].update(digits="0"), lambda rows: rows[-1].pop("speed"),
                 lambda rows: rows[1].update(requested_speed="normal"),
                 lambda rows: rows[1].update(literal="cero eh seis")]
        for i, edit in enumerate(edits):
            with self.subTest(i=i), self.assertRaises(ValueError):
                load_package(*self.mutate("references", edit))

    def test_reject_unsafe_paths_and_role_mismatch_even_with_new_pin(self):
        for name in ("../else.wav", "/tmp/file.wav", "audio/../a01.wav",
                     "audio/%61.wav", "audio\\a01.wav", "audio/a02.wav"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                load_package(*self.mutate("manifest", lambda rows: rows[0].update(wav=name)))
        for key, value in (("role", "test"), ("origin", "studio"), ("channels", True),
                           ("sample_rate_hz", 8000), ("samples", 1), ("pcm_sha256", "f"*64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                load_package(*self.mutate("manifest", lambda rows: rows[0].update({key: value})))

    def test_symlinks_metadata_and_audio(self):
        for i, name in enumerate(("manifest.jsonl", "audio", "audio/a01.wav")):
            package = copytree(self.root/"package", self.tmp/f"linked{i}")
            path = package/name
            target = self.tmp/f"outside{i}"
            path.rename(target)
            path.symlink_to(target, target_is_directory=target.is_dir())
            with self.subTest(name=name), self.assertRaises(ValueError):
                load_package(package, PACKAGE)

    def test_reject_corruption_and_extra_wav_samples(self):
        package = copytree(self.root/"package", self.tmp/"corrupt")
        audio = package/"audio/a01.wav"
        audio.write_bytes(audio.read_bytes()+b"\0\0")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_package(package, PACKAGE)
        path = package/"manifest.jsonl"
        rows = lines(path.read_bytes())
        rows[0]["wav_sha256"] = sha256(audio.read_bytes()).hexdigest()
        descriptor = parse((package/"package.json").read_bytes())
        descriptor["manifest_sha256"] = write_rows(path, rows)
        pin = write_rows(package/"package.json", [descriptor])
        with self.assertRaisesRegex(ValueError, "length"):
            load_package(package, pin)

    def test_cross_role_overlap(self):
        package = copytree(self.root/"package", self.tmp/"overlap")
        meta = parse((package/"package.json").read_bytes())
        meta.update(package_id="other", role="train")
        for name in ("manifest", "references"):
            path = package/(name+".jsonl")
            rows = lines(path.read_bytes())
            for row in rows:
                row.update(package_id="other")
                row["recording_id"] = "b" + row["recording_id"]
                if name == "manifest":
                    row.update(role="train")
                    new_name = "audio/" + row["recording_id"] + ".wav"
                    (package/row["wav"]).rename(package/new_name)
                    row["wav"] = new_name
            meta[name+"_sha256"] = write_rows(path, rows)
        second = load_package(package, write_rows(package/"package.json", [meta]), role="train")
        with self.assertRaisesRegex(ValueError, "overlap"):
            check_isolation(self.batch, second)

    def test_strict_json_and_outputs(self):
        for raw in (b'{"a":1,"a":2}\n', b'{}\n\n', b'{}', b'{}\r\n', b'\xef\xbb\xbf{}\n',
                    b'{"t":NaN}\n', b'{"t":1e999}\n', b'{"t":Infinity}\n'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                lines(raw)
        fixture = copytree(self.fixture, self.tmp/"bad-outputs")
        for edit in (lambda rows: rows.pop(), lambda rows: rows[0].update(status="no_path"),
                     lambda rows: rows[0].update(compute_ms=1),
                     lambda rows: rows[0].update(execution_id="other")):
            rows = lines((self.fixture/"hypotheses.jsonl").read_bytes())
            edit(rows)
            write_rows(fixture/"hypotheses.jsonl", rows)
            with self.assertRaises(ValueError):
                read_outputs(fixture, self.batch)
