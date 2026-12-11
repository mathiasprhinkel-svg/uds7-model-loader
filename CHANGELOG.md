# Änderungen

## 0.1.0 – Vorschau (erste Veröffentlichung)

- Konverter BF16 (safetensors-Ordner, GGUF) und quantisierte GGUF → UDS7 gchunk mit dem Profil Lesezeit, bitgleiche Rundreise,
  SHA-256 je Tensor, native Prüfakte je Archiv.
- Ablageformat `uds7modell/1` (Manifest, Tensorarchive, Expertenarchive je Schicht, Begleitdateien der Quelle samt Lizenztext).
- Lader mit Pager (RAM- und Kartengrenze), Bauart Qwen3.5/3.6-MoE, Chat-Vorlage und Tokenizer der Quelle.
- Rechenweg ggml: Host `uds7_ggml` (Fassung 13) und Patchsatz für llama.cpp b13146 (Stellen 1–10 und Graph-Schlüssel), Bauanleitung
  für Windows und Linux.
- Befehlszeile `uds7modell` (bibliothek, konvertieren, info, pruefen, antworten, benchmark, speicher, ggml-kopf), Benchmark mit
  Ollama-Vergleich.
- UDS7 ausschließlich über die native Bibliothek des UDiSCo-Werkzeugs (ab 1.29.0; Exportnamen `udisco_*` und die älteren
  `zenith_*` bis 1.42.x werden beide gefunden).

Die Fassung entspricht dem Entwicklungsstand des Moduls im Ursprungsprojekt vom 11.12.2026 (dort als 0.9.0 geführt); die
Nummerierung des Repositorys beginnt neu bei 0.1.0.
