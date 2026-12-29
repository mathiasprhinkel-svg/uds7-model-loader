"""Kleine synthetische GGUF-Paare, keine Modellinferenz."""
import json
import io
from contextlib import redirect_stdout
import tempfile
import unittest
from pathlib import Path

import numpy as np
from uds7modell_klein import gguf_schreiben
from uds7modell import cli, konverter
from uds7modell.quellen import GgufQuelle, QuellFehler, GGUF_METADATEN


class Zusatz(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.weight = (np.ones((4, 4), dtype=np.float32), 0)
        self.fields = dict(embedding_length=4, expert_count=2, expert_used_count=1, expert_feed_forward_length=8)
        self.base = self.gguf('base', 'blk.39.attn_norm.weight', ('a', 'b'), block_count=40)
        self.extra = self.gguf('mtp', 'blk.40.nextn.eh_proj.weight', None, block_count=41, nextn_predict_layers=1)

    def gguf(self, stem, name, tokens, **fields):
        md = {'qwen4exp.' + k: v for k, v in {**self.fields, **fields}.items()}
        return gguf_schreiben(self.root / (stem + '.gguf'), {name: self.weight}, arch='qwen4exp',
                              tokens=tokens, metadaten=md)

    def test_strict(self):
        with self.assertRaisesRegex(QuellFehler, 'Tokenizer'):
            GgufQuelle(self.extra)
        source = GgufQuelle(self.extra, mtp_basis=self.base)
        try:
            self.assertNotIn('tokenizer.ggml.tokens', json.loads(source.begleit[GGUF_METADATEN])['metadaten'])
            self.assertEqual(list(source.tensoren), ['blk.40.nextn.eh_proj.weight'])
        finally:
            source.close()

    def test_reject(self):
        for name, tokens, changes in [('blk.39.nextn.eh_proj.weight', None, {}),
                                      ('blk.40.attn_norm.weight', None, {}),
                                      ('blk.40.nextn.eh_proj.weight', ('b', 'a'), {}),
                                      ('blk.40.nextn.eh_proj.weight', None, {'block_count': 42}),
                                      ('blk.40.nextn.eh_proj.weight', None, {'embedding_length': 5})]:
            with self.subTest(name=name, changes=changes, tokens=tokens):
                extra = self.gguf('bad', name, tokens, **{'block_count': 41, 'nextn_predict_layers': 1, **changes})
                with self.assertRaises(QuellFehler):
                    GgufQuelle(extra, mtp_basis=self.base)

    def test_roundtrip(self):
        out = self.root / 'out'
        result = konverter.konvertieren(self.extra, out, lizenz='MIT', mtp_basis=self.base, faeden=1, quantisiert=True)
        self.assertTrue((out / 'modell.uds7').is_file())
        self.assertEqual('PASS', result['urteil'])
        self.assertTrue(result['rundreise']['bitgleich'])
        self.assertTrue(result['rundreise']['gegen_quelle'])
        self.assertEqual(1, result['rundreise']['tensoren'])
        self.assertTrue(result['pruefakten'])

    def test_cli(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = cli.main(['konvertieren', str(self.extra), str(self.root / 'cli'),
                             '--mtp-basis', str(self.base), '--quantisiert', '--lizenz', 'MIT', '--faeden', '1'])
        self.assertEqual(0, code, output.getvalue())
        self.assertTrue((self.root / 'cli' / 'belege.uds7').is_file())


if __name__ == '__main__':
    unittest.main()
