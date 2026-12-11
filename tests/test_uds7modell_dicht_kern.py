"""Tests der dichten Schichten auf dem Quant-Kern: Gewichte in float16 oder bfloat16, Eingabe und Summe in float32, ohne
Umwandlungskopie der Gewichte (Bibliothek udisco_karte ab UDiSCo 1.42.4, `udisco_quant_karte_matvec_eins`).

Ohne Karte: native Umwandlung F16/BF16 bitgleich zu numpy bzw. zur Bitverschiebung (alle 65536 Muster), Nachbildung gegen float64
und exakt auf Einheitsvektoren. Mit Karte (sonst übersprungen): Karte bitgleich zur Nachbildung, Ausrichtung geprüft, `DichtRechner`
gleich der float32-Rechnung derselben Gewichte (belegt gleich: andere Summenfolge als cuBLAS) und Rückfall auf torch in den Fällen,
die der Kern nicht rechnet; im Probemodell `dicht_rechnen='kern'` gleich dem torch-Weg, wiederholbar, falsche Werte abgelehnt."""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch
import uds7modell_klein as K
from test_uds7modell_gguf import probe  # noqa: F401  (Fixture des Probemodells)
from uds7modell import konverter, lader, nativ, quanten, quellen
from uds7modell.fehler import Uds7ModellFehler

torch.set_num_threads(1)


def _dicht_da() -> str | None:
    try:
        lib = nativ.quant_bibliothek()
    except nativ.NativFehler as f:
        return str(f)
    if not hasattr(lib, "udisco_quant_karte_matvec_eins") or int(lib.udisco_quant_typ(1, None, None)) != 0:
        return "Kartenbibliothek vor UDiSCo 1.42.4 (ohne dichte Typen)"
    return None


GRUND = _dicht_da()
mit_kern = pytest.mark.skipif(GRUND is not None, reason=f"dichter Quant-Kern fehlt: {GRUND}")
mit_karte = pytest.mark.skipif(GRUND is not None or not torch.cuda.is_available() or bool(os.environ.get("ZENITH_TEST_OHNE_KARTE")),
                               reason="dichter Quant-Kern oder CUDA-Karte fehlt oder Karte gesperrt (ZENITH_TEST_OHNE_KARTE)")


def _bits(typ: str, werte: np.ndarray) -> np.ndarray:
    """float32-Werte als Rohbytes des dichten Typs (F16 gerundet, BF16 abgeschnitten)."""
    if typ == "F16":
        return werte.astype(np.float16).view(np.uint8)
    return (werte.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)


def _float32(typ: str, roh: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(roh).view(np.uint16)
    return u.view(np.float16).astype(np.float32) if typ == "F16" else (u.astype(np.uint32) << 16).view(np.float32)


# --- ohne Karte -------------------------------------------------------------------------------------------------------------------


@mit_kern
@pytest.mark.parametrize("typ", ["F16", "BF16"])
def test_umwandlung_aller_muster_bitgleich(typ: str) -> None:
    roh = np.arange(65536, dtype=np.uint16).view(np.uint8)
    a = nativ.quant_entpacken(typ, roh, 65536)
    assert np.array_equal(a.view(np.uint32), _float32(typ, roh).view(np.uint32))


@mit_kern
@pytest.mark.parametrize("typ,zeilen,spalten", [("F16", 37, 2048), ("BF16", 64, 520), ("F16", 5, 8)])
def test_nachbildung_gegen_float64_und_exakt_auf_einheitsvektoren(typ: str, zeilen: int, spalten: int) -> None:
    rng = np.random.default_rng(zeilen)
    roh = _bits(typ, rng.standard_normal((zeilen, spalten)).astype(np.float32) * 0.05)
    w = _float32(typ, roh).reshape(zeilen, spalten)
    for q in (1, 3, 8):
        x = rng.standard_normal((q, spalten)).astype(np.float32)
        y = nativ.quant_nachbildung(typ, roh, zeilen, spalten, x)
        ref = x.astype(np.float64) @ w.astype(np.float64).T
        assert y.shape == (q, zeilen) and float(np.abs(y - ref).max() / np.abs(ref).max()) < 1e-5
    wahl = rng.choice(spalten, size=min(8, spalten), replace=False)
    e = np.zeros((len(wahl), spalten), dtype=np.float32)
    e[np.arange(len(wahl)), wahl] = 1.0
    assert np.array_equal(nativ.quant_nachbildung(typ, roh, zeilen, spalten, e), w[:, wahl].T)


# --- mit Karte --------------------------------------------------------------------------------------------------------------------


@mit_karte
@pytest.mark.parametrize("typ,zeilen,spalten", [("F16", 2048, 4096), ("BF16", 8192, 2048), ("F16", 3, 64), ("BF16", 130, 520)])
def test_karte_bitgleich_zur_nachbildung(typ: str, zeilen: int, spalten: int) -> None:
    k = nativ.QuantKarte(0)
    try:
        assert k.dicht
        rng = np.random.default_rng(spalten)
        roh = _bits(typ, rng.standard_normal((zeilen, spalten)).astype(np.float32) * 0.05)
        wk = torch.from_numpy(roh.copy()).cuda(0)
        strom = torch.cuda.current_stream(0).cuda_stream
        for q in (1, 3, 8):
            x = rng.standard_normal((q, spalten)).astype(np.float32)
            xk = torch.from_numpy(x).cuda(0)
            yk = torch.full((q, zeilen), float("nan"), device="cuda:0")
            k.matvec_eins(strom, typ, zeilen, spalten, wk.data_ptr(), xk.data_ptr(), yk.data_ptr(), q)
            torch.cuda.synchronize(0)
            n = nativ.quant_nachbildung(typ, roh, zeilen, spalten, x)
            assert np.array_equal(yk.cpu().numpy().view(np.uint32), n.view(np.uint32)), f"{typ} q {q}: Karte nicht bitgleich"
        # Ausrichtung: x zu 16 Bytes, dichte Gewichte zu 16 Bytes; beides auch im Tabellenweg
        xk = torch.zeros(8 * spalten + 4, device="cuda:0")
        yk = torch.zeros(8 * zeilen, device="cuda:0")
        with pytest.raises(nativ.NativFehler, match="lehnt ab"):
            k.matvec_eins(strom, typ, zeilen, spalten, wk.data_ptr(), xk.data_ptr() + 4, yk.data_ptr(), 1)
        with pytest.raises(nativ.NativFehler, match="lehnt ab"):
            k.matvec_eins(strom, typ, zeilen, spalten, wk.data_ptr() + 2, xk.data_ptr(), yk.data_ptr(), 1)
        with pytest.raises(nativ.NativFehler, match="lehnt ab"):
            k.matvec(strom, typ, zeilen, spalten, [wk.data_ptr()], [xk.data_ptr() + 4], [yk.data_ptr()], [1])
        with pytest.raises(nativ.NativFehler, match="lehnt ab"):
            k.matvec_eins(strom, typ, zeilen, spalten, wk.data_ptr(), xk.data_ptr(), yk.data_ptr(), 9)
    finally:
        k.close()


@mit_karte
def test_dichtrechner_belegt_gleich_und_rueckfall() -> None:
    k = nativ.QuantKarte(0)
    try:
        d = lader.DichtRechner(k)
        g = torch.Generator(device="cpu").manual_seed(3)
        for dt in (torch.float16, torch.bfloat16):
            w = (torch.randn((1000, 2048), generator=g) * 0.05).to(dt).cuda(0)
            for form in ((1, 2048), (1, 5, 2048), (8, 2048)):
                x = torch.randn(form, generator=g).cuda(0)
                y = d(x, w)
                ref = torch.nn.functional.linear(x, w.float())
                assert y is not None and y.shape == ref.shape and y.dtype == torch.float32
                assert float((y - ref).abs().max() / ref.abs().max()) < 1e-5
                assert torch.equal(y, d(x, w)), "nicht wiederholbar"
        w = (torch.randn((64, 2048), generator=g) * 0.05).half().cuda(0)
        vor = dict(d.zaehler)
        assert d(torch.randn((9, 2048)).cuda(0), w) is None                     # Prefill: mehr als acht Zeilen
        assert d(torch.randn((1, 2048)).cuda(0).half(), w) is None              # Eingabe nicht float32
        assert d(torch.randn((1, 2048)).cuda(0), w.float()) is None             # Gewichte float32: nichts umzuwandeln
        assert d(torch.randn((1, 2048)), w.cpu()) is None                       # nicht auf der Karte
        assert d(torch.randn((1, 2048)).cuda(0), w.t().contiguous().t()) is None  # nicht zusammenhängend
        assert d(torch.randn((1, 12)).cuda(0), w[:, :12].contiguous()) is None   # Spalten kein Vielfaches von 8
        assert d.zaehler["torch"] == vor["torch"] + 6 and d.zaehler["kern"] == vor["kern"]
    finally:
        k.close()


def test_tempo_wert_abgelehnt(tmp_path) -> None:
    with pytest.raises(Uds7ModellFehler, match="dicht_rechnen"):
        lader.laden(tmp_path, tempo={"dicht_rechnen": "schnell"})


@pytest.fixture(scope="module")
def q8_uds7(probe: dict) -> dict:  # noqa: F811
    ziel = probe["basis"] / "probe-q8-uds7-dicht"
    beleg = konverter.konvertieren(probe["gguf"], ziel, faeden=1, quantisiert=True, begleit_aus=probe["hf"])
    assert beleg["urteil"] == "PASS"
    return {**probe, "uds7": ziel}


@mit_karte
def test_dicht_rechnen_im_probemodell(q8_uds7: dict) -> None:
    ids = [5, 77, 200, 3, 41, 9, 120, 64]
    with pytest.raises(Uds7ModellFehler, match="CUDA-Karte"):
        lader.laden(q8_uds7["uds7"], tempo={"dicht_rechnen": "kern"})
    aus = {}
    # torch32: torch-Weg mit float32-Entpackung der Experten (die dichten Gewichte bleiben float16 wie geladen) -- Vergleich für
    # "beide", denn der Experten-Kern rechnet mit den exakten Werten der Blöcke
    for name, tempo in (("torch", {}), ("torch32", {}), ("dicht", {"dicht_rechnen": "kern"}),
                        ("beide", {"dicht_rechnen": "kern", "experten_rechnen": "kern"})):
        g = lader.laden(q8_uds7["uds7"], geraet="cuda:0", tempo={"lese_faeden": 1, **tempo})
        if name == "torch32":
            g.netz.g.entpackt = torch.float32
        try:
            with torch.no_grad():
                a = g.netz.vorwaerts(ids, alle=True).float().cpu()           # acht Stellen: Kern (q 8)
                z = g.netz.neuer_zustand()
                schritte = [g.netz.vorwaerts([i], z).float().cpu() for i in ids]   # Schritt für Schritt (q 1)
                a2 = g.netz.vorwaerts(ids, alle=True).float().cpu()
            d = getattr(g.netz.g, "dicht_linear", None)
            if name.startswith("torch"):
                assert d is None
            else:
                assert d.zaehler["kern"] > 0 and g.tempo["quant_kern"]["dicht"] == "kern"
                assert torch.equal(a, a2), "nicht wiederholbar"
            aus[name] = (a, torch.cat(schritte))
        finally:
            g.close()
    for name, gegen in (("dicht", "torch"), ("beide", "torch32")):
        a, s = aus[name]
        t, ts = aus[gegen]
        for x, ref in ((a, t), (s, ts)):
            rel = float((x - ref).abs().max() / ref.abs().max())
            assert rel < 1e-5 and torch.equal(x.argmax(-1), ref.argmax(-1)), f"{name}: weicht von {gegen} ab ({rel:.2e})"


@mit_karte
def test_logits_vergleich_mit_beiden_kernen(q8_uds7: dict) -> None:
    from uds7modell import benchmark

    ids = [5, 77, 200, 3, 41, 9, 120, 64, 7, 18, 250]
    lg = benchmark.logits_vergleich(q8_uds7["uds7"], q8_uds7["gguf"], ids, geraet="cuda:0", experten_rechnen="kern", dicht_rechnen="kern")
    assert lg["dicht_rechnen"] == "kern" and lg["bitgleich"] and lg["schrittweise"]["bitgleich"], lg
    for schl in ("gegen_float32", "schrittweise_gegen_float32"):
        assert lg[schl]["rel_max"] < 1e-5 and lg[schl]["argmax_gleich"], (schl, lg[schl])


# --- dichte Gewichte als GGUF-Blöcke ---------------------------------------------------------------------------------


def _gg(probe: dict, bloecke: bool) -> lader.GgufGewichte:  # noqa: F811
    g = lader.GgufGewichte(quellen.GgufQuelle(probe["gguf"], quantisiert=True), geraet="cpu", entpackt=torch.float32)
    if bloecke:
        g.bloecke_typen = {"Q8_0"}
    return g


def test_bloecke_gleich_den_entpackten_werten(probe: dict) -> None:  # noqa: F811
    """Jeder abgebildete Tensor: als Blöcke (Umordnung auf Blockebene) entpackt bitgleich zum bisherigen Weg (entpacken, dann
    umrechnen) in float32; was nicht als Block geht (F32, v_spalten mit dv 8 < 32 Werte je Block), kommt unverändert wie bisher."""
    alt, neu = _gg(probe, False), _gg(probe, True)
    try:
        for name in sorted(alt.abbildung):
            a, b = alt.tensor(name), neu.tensor(name)
            if isinstance(b, lader.Blockgewicht):
                assert b.typ == "Q8_0" and tuple(b.shape) == tuple(a.shape) and b.nbytes == quanten.bytes_fuer("Q8_0", a.numel())
                assert neu.als_bloecke[name] == b.nbytes and torch.equal(b.to(torch.float32), a), name
                assert torch.equal(b.to(torch.float16), a.half()), name
            else:
                assert name not in neu.als_bloecke and torch.equal(b, a), name
        blk = set(neu.als_bloecke)
        p = "model.language_model."
        for soll in ("embed_tokens.weight", "layers.0.linear_attn.in_proj_qkv.weight", "layers.0.linear_attn.in_proj_z.weight",
                     "layers.0.mlp.shared_expert.down_proj.weight", "layers.3.self_attn.q_proj.weight", "layers.3.self_attn.o_proj.weight"):
            assert p + soll in blk, soll
        assert "lm_head.weight" in blk
        assert p + "layers.0.linear_attn.out_proj.weight" not in blk          # v_spalten: dv 8 teilt einen Q8_0-Block
        assert not any(n.endswith(("norm.weight", "mlp.gate.weight", "A_log", "dt_bias", "conv1d.weight")) for n in blk)
        emb_a, emb_b = alt.tensor(p + "embed_tokens.weight"), neu.tensor(p + "embed_tokens.weight")
        idx = torch.tensor([5, 0, 77, 5, int(emb_a.shape[0]) - 1])
        z = emb_b.zeilen_entpacken(idx)
        assert z.dtype == torch.float32 and torch.equal(z, torch.nn.functional.embedding(idx, emb_a))
        assert torch.equal(emb_b[3:11].to(torch.float32), emb_a[3:11]) and emb_b.to("cpu") is emb_b
    finally:
        alt.quelle.close()
        neu.quelle.close()


def test_bloecke_umordnung_v_spalten_und_ablehnungen() -> None:
    """v_spalten auf Blöcken (dv 32 = ein Q8_0-Block je Kopf) gleich der Umrechnung der Werte; Schritte, die Werte oder Form ändern,
    und Köpfe, die einen Block teilen, liefern None; Blockgewicht prüft die Form."""
    from uds7modell.bauarten import qwen35moe as Q

    tc = {"text_config": {"linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 16,
                          "linear_value_head_dim": 32}}
    rng = np.random.default_rng(11)
    w = rng.standard_normal((6, 4 * 32)).astype(np.float32)
    roh = torch.from_numpy(K.q8_0(w)).reshape(6, -1)
    werte = quanten.entpacken_torch("Q8_0", roh, (6, 128))
    b = Q.gguf_umrechnen_bloecke("v_spalten", roh, 32, 34, tc)
    assert b is not None and b.is_contiguous() and not torch.equal(b, roh)
    assert torch.equal(quanten.entpacken_torch("Q8_0", b, (6, 128)), Q.gguf_umrechnen("v_spalten", werte, tc))
    zeilen = torch.from_numpy(K.q8_0(rng.standard_normal((4 * 32, 64)).astype(np.float32))).reshape(128, -1)
    for schritt in ("v_zeilen", "v_koepfe"):
        b = Q.gguf_umrechnen_bloecke(schritt, zeilen, 32, 34, tc)
        assert torch.equal(quanten.entpacken_torch("Q8_0", b, (128, 64)),
                           Q.gguf_umrechnen(schritt, quanten.entpacken_torch("Q8_0", zeilen, (128, 64)), tc))
    for schritt in ("minus_eins", "zeile", "kanal", "log_minus", "v_spalten minus_eins"):
        assert Q.gguf_umrechnen_bloecke(schritt, roh, 32, 34, tc) is None, schritt
    tc8 = {"text_config": {**tc["text_config"], "linear_value_head_dim": 8}}
    assert Q.gguf_umrechnen_bloecke("v_spalten", roh, 32, 34, tc8) is None
    assert Q.gguf_umrechnen_bloecke("v_spalten", roh.reshape(-1), 32, 34, tc) is None
    with pytest.raises(Uds7ModellFehler, match="passen nicht"):
        lader.Blockgewicht("Q8_0", roh, (6, 96))
    with pytest.raises(Uds7ModellFehler, match="Zeilenbereiche"):
        lader.Blockgewicht("Q8_0", roh, (6, 128))[::2]


def test_bloecke_netz_auf_dem_rechner_bitgleich(probe: dict) -> None:  # noqa: F811
    """Das Netz mit dichten Blöcken auf dem Rechner (ohne Kern: jeder Aufruf entpackt float32) bitgleich zum bisherigen Weg mit
    float32-Entpackung: alle Stellen und schrittweise."""
    from uds7modell import bauarten

    ids = [5, 77, 200, 3, 41, 9]
    aus = []
    for bloecke in (False, True):
        g = _gg(probe, bloecke)
        try:
            netz = bauarten.holen(g.quelle.familie).Modell(g, geraet="cpu")
            assert isinstance(netz.emb, lader.Blockgewicht) == bloecke
            with torch.no_grad():
                a = netz.vorwaerts(ids, alle=True)
                z = netz.neuer_zustand()
                s = torch.cat([netz.vorwaerts([i], z) for i in ids])
            aus.append((a, s))
        finally:
            g.quelle.close()
    assert torch.equal(aus[0][0], aus[1][0]) and torch.equal(aus[0][1], aus[1][1])


def test_tempo_dicht_als_abgelehnt(tmp_path) -> None:
    with pytest.raises(Uds7ModellFehler, match="dicht_als"):
        lader.laden(tmp_path, tempo={"dicht_als": "halb"})


@mit_karte
def test_dichtrechner_auf_bloecken_bitgleich_zur_nachbildung() -> None:
    """Q8_0-Blöcke auf der Karte: DichtRechner (Starts zu acht Zeilen) bitgleich zur Nachbildung je Achtergruppe; Rückfall bei zu
    vielen Zeilen, auf dem Rechner und bei einem Typ, den die Bibliothek nicht rechnet."""
    k = nativ.QuantKarte(0)
    try:
        d = lader.DichtRechner(k)
        rng = np.random.default_rng(5)
        zeilen, spalten = 300, 2048
        w_np = K.q8_0((rng.standard_normal((zeilen, spalten)) * 0.05).astype(np.float32))
        w = lader.Blockgewicht("Q8_0", torch.from_numpy(w_np).reshape(zeilen, -1).cuda(0), (zeilen, spalten))
        for q in (1, 8, 20, 64):
            x = rng.standard_normal((q, spalten)).astype(np.float32)
            y = d(torch.from_numpy(x).cuda(0), w)
            assert y is not None and tuple(y.shape) == (q, zeilen)
            ref = np.concatenate([nativ.quant_nachbildung("Q8_0", w_np, zeilen, spalten, x[a:a + 8]) for a in range(0, q, 8)])
            assert np.array_equal(y.cpu().numpy(), ref.reshape(q, zeilen)), q
        vor = dict(d.zaehler)
        assert d(torch.randn((65, spalten)).cuda(0), w) is None                 # mehr als BLOCK_STARTS_MAX Starts
        assert d(torch.randn((1, spalten)), w.to("cpu")) is None                 # nicht auf der Karte
        k._typen["Q8_0"] = False                                                 # Bibliothek ohne den Typ
        assert d(torch.randn((1, spalten)).cuda(0), w) is None
        k._typen.pop("Q8_0")
        assert d.zaehler["bloecke_rueckfall"] == vor["bloecke_rueckfall"] + 3 and d.zaehler["bloecke"] == vor["bloecke"]
    finally:
        k.close()


@mit_karte
def test_dicht_als_bloecke_im_probemodell(q8_uds7: dict) -> None:
    """Probemodell mit dichten Blöcken auf der Karte: Kern auf den Blöcken gleich der float32-Rechnung derselben Werte (belegt
    gleich), wiederholbar, mit Experten-Kern und MoE-Bündel (geteilter Experte als Q8_0-Blöcke im Bündel); falsche Wahl abgelehnt."""
    ids = [5, 77, 200, 3, 41, 9, 120, 64]
    with pytest.raises(Uds7ModellFehler, match="dicht_als bloecke"):
        lader.laden(q8_uds7["uds7"], geraet="cuda:0", tempo={"dicht_als": "bloecke"})
    for exp in ("torch", "kern", "buendel"):
        g = lader.laden(q8_uds7["uds7"], geraet="cuda:0",
                        tempo={"lese_faeden": 1, "dicht_rechnen": "kern", "dicht_als": "bloecke", "experten_rechnen": exp})
        try:
            g.netz.g.entpackt = torch.float32       # Experten über torch mit denselben float32-Werten wie die Gegenprobe (sonst float16)
            st = g.tempo["dicht_bloecke"]
            assert st["typen"] == sorted(st["typen"]) and "Q8_0" in st["typen"] and st["tensoren"] > 0 and st["bytes"] > 0
            assert isinstance(g.netz.emb, lader.Blockgewicht) and isinstance(g.netz.schichten[0]["geteilt"][0], lader.Blockgewicht)
            with torch.no_grad():
                a = g.netz.vorwaerts(ids, alle=True).float().cpu()
                z = g.netz.neuer_zustand()
                s = torch.cat([g.netz.vorwaerts([i], z).float().cpu() for i in ids])
                assert torch.equal(a, g.netz.vorwaerts(ids, alle=True).float().cpu()), "nicht wiederholbar"
                d = g.netz.g.dicht_linear
                assert d.zaehler["bloecke"] > 0, d.zaehler
                if exp == "buendel":
                    assert g.netz.g.kern_zaehler["buendel"] > 0, g.netz.g.kern_zaehler
                # Gegenprobe: dieselben Blöcke entpackt float32 (Rückfall), Experten torch mit float32-Entpackung
                g.netz.dicht_setzen(None)
                g.netz.g.quant_karte, g.netz.g.buendel, g.netz.g.entpackt = None, False, torch.float32
                c = g.netz.vorwaerts(ids, alle=True).float().cpu()
                z = g.netz.neuer_zustand()
                cs = torch.cat([g.netz.vorwaerts([i], z).float().cpu() for i in ids])
            for x, ref in ((a, c), (s, cs)):
                rel = float((x - ref).abs().max() / ref.abs().max())
                assert rel < 1e-5 and torch.equal(x.argmax(-1), ref.argmax(-1)), f"{exp}: {rel:.2e}"
        finally:
            g.close()


@mit_karte
def test_logits_vergleich_mit_dichten_bloecken(q8_uds7: dict) -> None:
    from uds7modell import benchmark

    ids = [5, 77, 200, 3, 41, 9, 120, 64, 7, 18, 250]
    lg = benchmark.logits_vergleich(q8_uds7["uds7"], q8_uds7["gguf"], ids, geraet="cuda:0", experten_rechnen="buendel",
                                    dicht_rechnen="kern", dicht_als="bloecke")
    assert lg["dicht_als"] == "bloecke" and lg["bitgleich"] and lg["schrittweise"]["bitgleich"], lg
    for schl in ("gegen_float32", "schrittweise_gegen_float32"):
        assert lg[schl]["rel_max"] < 1e-5 and lg[schl]["argmax_gleich"], (schl, lg[schl])
