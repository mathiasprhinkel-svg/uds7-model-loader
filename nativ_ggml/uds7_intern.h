// Fassung 19 (Medienmodelle): interne Schnittstelle zwischen dem Host uds7_ggml.cpp und den
// eigenen Rechengraphen der Bild- und Audiomodelle (uds7_medien.cpp). Nicht exportiert; beide Dateien bauen dieselbe Bibliothek.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

// Funktion aus llama/ggml/ggml-base des mit u7g_oeffnen geöffneten Ordners (nullptr: nicht geöffnet oder fehlt)
void * u7g_intern_sym(const char * name);
// Leser über die UDiSCo-Bibliothek (ein Leser je Faden, höchstens ein Archiv offen); frei schließt alle Griffe
void * u7g_intern_leser_neu();
void u7g_intern_leser_frei(void * leser);
// Mitglied ganz nach ziel lesen (SHA-256 je Chunk und des Mitglieds in der Bibliothek); 0 = gut, sonst Grund
int u7g_intern_lesen(void * leser, const std::string & archiv, const std::string & mitglied, uint8_t * ziel, size_t n, std::string & grund);
// Fehlertext für u7g_fehler
void u7g_intern_fehler(const std::string & text);
