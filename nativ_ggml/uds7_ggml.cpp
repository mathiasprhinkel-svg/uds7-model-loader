// nativer Host, der ein UDS7-Modell mit GGUF-Blöcken über ggml/llama.cpp
// rechnet. Das UDS7-Modell bleibt die Ablage; die GGUF-Blöcke kommen bitgleich aus den UDS7-Archiven über die native
// UDiSCo-Bibliothek (udisco_uds7.dll / libudisco_uds7.so) direkt in die ggml-Puffer -- ohne GGUF-Datei auf der Platte
// (llama_model_init_from_user mit dem typgetreuen GGUF-Kopf aus gguf_init_from_buffer und einem Rückruf je Tensor).
//
// llama.cpp und ggml (MIT, github.com/ggml-org/llama.cpp) bleiben extern: dieser Host bindet llama/ggml/ggml-base zur Laufzeit
// (LoadLibrary/dlopen, Funktionszeiger) aus einem Ordner, den der Aufrufer nennt; beim Bau braucht er nur die Kopfdateien
// derselben Fassung (CMake-Variable LLAMA_CPP_QUELLE). Keine fest einkompilierten Pfade: alle Orte kommen vom Aufrufer.
//
// C-Schnittstelle (Rückgabe < 0 = Fehler, Text über u7g_fehler):
//   u7g_oeffnen(llama_ordner, udisco_bibliothek)                       einmal je Prozess
//   u7g_modell_laden(kopf, kopf_bytes, plan, n_cpu_moe, haupt_karte, faeden) -> Modell-Handle
//   u7g_kontext(modell, n_ctx, n_batch, faeden, flash, kv_typ)          -> Kontext-Handle (kv_typ: ggml_type von K und V, <0 = F16)
//   u7g_prefill(kontext, ids, n) / u7g_schritt(kontext, id)             -> gieriges nächstes Token (argmax), Logits über u7g_logits
//   u7g_moe_cache_setzen(mib, reserve_mib) / u7g_moe_cache_zaehler(kontext, aus[9])   Expertencache der Karte (ab Fassung 10)
//   Fassung 11 (C2): Schalter Bit 5 -- Experten aus dem Datei-Abbild des Archivs, an Ort und Stelle gepinnt; u7g_abbild_gepinnt(modell)
//   Fassung 12 (C2b): Schalter Bit 6 -- Ringweg: Experten aus dem Datei-Abbild (nicht gepinnt), Fehlgriffe über den Leser des
//   Expertencaches (llama-Patchstelle 8, llama_model_add_user_mapping); Bit 7 Direct I/O statt gepuffert; u7g_ring(modell, aus[3])
//   Fassung 13 (C2c): u7g_leser_zaehler(kontext, aus[11]) -- Zähler des Lesers und der Host-Suche (llama-Patchstelle 9)
//   Fassung 14 (C1-Gemeinkosten): u7g_zeit_setzen(modus, grenzen) vor dem Kontext -- Zeitmessung je Rechenschritt über cb_eval
//   Fassung 15 (BF16 aus safetensors): Planzeile U -- Tensor aus einer BF16-Quelle, beim Laden nativ umgeformt (BF16 -> F32, +1,
//     -exp, Umordnung der V-Köpfe nach Zeilen oder Spalten wie convert_hf_to_gguf); u7g_umformen(...) für die Gegenprobe
//   (0 aus = Vorgabe, kein Rückruf; 1 je Knoten; 2 nur an Grenzknoten, Namensanfänge durch Komma); u7g_zeit_lesen/_leeren/_rueckrufe
//   Fassung 16 (Teilarchive, Repository 0.2): Planzeile S -- ein Tensor aus k Teilarchiven (Byte-Bereiche nacheinander). P2 über
//     Teile: liegt jeder Teil roh, zusammenhängend und an 64 KiB ausgerichtet, werden die Teile als Ansichten nacheinander in einen
//     reservierten zusammenhängenden Adressbereich gelegt (Windows: VirtualAlloc2 mit Platzhalter + MapViewOfFile3; Linux: mmap
//     PROT_NONE + MAP_FIXED je Teil -- Linux UNVERIFIED); sonst Kopie Teil für Teil. Bit 5/6: Fehler erst, wenn die Ansicht scheitert
//   Fassung 17 (Schichtteilung dichter Modelle, 12.12.2026): u7g_gpu_schichten_setzen(n) vor dem Laden -- n_gpu_layers der folgenden
//     Ladevorgänge (< 0 = alle, Vorgabe); die vorderen Schichten rechnet die CPU (Wahl in ggml.gpu_schichten_waehlen)
//   Fassung 18 (BF16 nativ aus Teilarchiven): Planzeile V --
//     eine BF16-Quelle aus k Teilarchiven (wie S), die Teile nacheinander gelesen und wie U nativ umgeformt (eigene Funktionen
//     v_zeile_lesen, v_quelle_lesen); enthält Fassung 17. Dazu u7g_karte_kennung(n, puffer, groesse): PCI-Bus-ID der n-ten GPU;
//     u7g_op_offload_setzen(an) vor dem Kontext: op_offload (-1 Vorgabe, 0 aus, 1 an)
//   Fassung 19 (Medienmodelle): eigene Rechengraphen auf ggml für Bild-/Audiomodelle in
//     uds7_medien.cpp, Gewichte direkt aus UDS7 (u7g_whisper_laden/_kodieren/_dekodieren/_freigeben); kein llama.cpp-Modell
//   ohne neue Fassung (Abfrage über das Symbol): u7g_moe_cache_cpu_anteil_setzen(anteil) vor dem Kontext -- Fehlgriffe des
//     Expertencaches zum Anteil auf der CPU rechnen statt hochladen (moe_cache_cpu_share); u7g_moe_cache_cpu_anteil() liest ihn
//   ohne neue Fassung (Abfrage über das Symbol): u7g_ubatch_setzen(n) vor dem Kontext -- Teilschritt n_ubatch des Prefills
//     (0 = Vorgabe min(n_batch, 512), sonst min(n, n_batch)); u7g_ubatch() liest den gesetzten Wert
//   ohne neue Fassung (Abfrage über das Symbol): u7g_promptweg_setzen(n) vor dem Kontext -- Prompts mit 2 bis n-1 Token
//     rechnen ohne Expertencache und ohne op_offload (Experten im RAM auf der CPU), ab n und beim Erzeugen wie bisher;
//     0 = aus (Vorgabe). Braucht den Patch llama_set_moe_bypass und einen Kontext mit Expertencache; u7g_promptweg() liest ihn
//   ohne neue Fassung (Abfrage über das Symbol): u7g_swa_full_setzen(n) vor dem Kontext -- swa_full des K/V-Caches (-1 Vorgabe von
//     llama.cpp: voller SWA-Cache, 0 klein wie llama-server/Ollama: n_swa + n_ubatch Zellen je SWA-Schicht, 1 voll); u7g_swa_full() liest ihn
#include <memory>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <vector>

#include "llama.h"

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#define U7G_EXPORT extern "C" __declspec(dllexport)
using bib_t = HMODULE;
static std::wstring breit(const std::string & s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w(n > 0 ? n - 1 : 0, L'\0');
    if (n > 1) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
}
static bib_t bib_laden(const std::string & pfad) {
    return LoadLibraryExW(breit(pfad).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
}
static void * bib_sym(bib_t b, const char * n) { return b ? reinterpret_cast<void *>(GetProcAddress(b, n)) : nullptr; }
static const char * TRENNER = "\\";
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define U7G_EXPORT extern "C" __attribute__((visibility("default")))
using bib_t = void *;
static bib_t bib_laden(const std::string & pfad) { return dlopen(pfad.c_str(), RTLD_NOW | RTLD_GLOBAL); }
static void * bib_sym(bib_t b, const char * n) { return b ? dlsym(b, n) : nullptr; }
static const char * TRENNER = "/";
#endif

// (UDiSCo 1.43.0): die Exporte heissen udisco_*; die alten zenith_* fuehrt die Bibliothek nur in 1.43.x als
// verborgene Weiterleitung. Erst der neue Name, dann der alte -- so laufen 1.42.x und 1.43.x, nach 1.44.0 der neue.
//
static void * bib_sym_udisco(bib_t b, const char * rest) {
    void * p = bib_sym(b, (std::string("udisco_") + rest).c_str());
    return p ? p : bib_sym(b, (std::string("zenith_") + rest).c_str());
}

static std::mutex g_sperre;
static std::string g_fehler;
static void fehler_setzen(const std::string & t) {
    std::lock_guard<std::mutex> l(g_sperre);
    g_fehler = t;
}

// --- Funktionszeiger: llama.cpp / ggml ------------------------------------------------------------------------------------------
struct Llama {
    bib_t bibs[3] = {nullptr, nullptr, nullptr};
    decltype(&llama_backend_init) backend_init = nullptr;
    decltype(&llama_model_default_params) model_default_params = nullptr;
    decltype(&llama_context_default_params) context_default_params = nullptr;
    decltype(&llama_model_init_from_user) model_init_from_user = nullptr;
    decltype(&llama_model_free) model_free = nullptr;
    decltype(&llama_model_load_from_file) model_load_from_file = nullptr;
    decltype(&llama_init_from_model) init_from_model = nullptr;
    decltype(&ggml_backend_tensor_get) tensor_get = nullptr;
    decltype(&llama_free) free_ctx = nullptr;
    decltype(&llama_model_get_vocab) model_get_vocab = nullptr;
    decltype(&llama_vocab_n_tokens) vocab_n_tokens = nullptr;
    decltype(&llama_batch_get_one) batch_get_one = nullptr;
    decltype(&llama_decode) decode = nullptr;
    decltype(&llama_get_logits_ith) get_logits_ith = nullptr;
    decltype(&llama_get_memory) get_memory = nullptr;
    decltype(&llama_memory_clear) memory_clear = nullptr;
    // gemeinsamer Prompt-Anfang (u7g_prefill_wieder, 23.12.2026): optional, fehlen sie, rechnet der Host den Prompt ganz neu
    decltype(&llama_memory_seq_rm) memory_seq_rm = nullptr;
    decltype(&llama_memory_seq_pos_min) memory_seq_pos_min = nullptr;
    decltype(&llama_model_n_swa) model_n_swa = nullptr;
    decltype(&llama_model_n_layer) model_n_layer = nullptr;
    decltype(&llama_log_set) log_set = nullptr;
    decltype(&gguf_init_from_buffer) gguf_from_buffer = nullptr;
    decltype(&gguf_free) gguf_free_fn = nullptr;
    decltype(&ggml_nbytes) nbytes = nullptr;
    decltype(&ggml_backend_tensor_set) tensor_set = nullptr;
    decltype(&ggml_backend_buffer_is_host) buffer_is_host = nullptr;
    decltype(&ggml_backend_buffer_get_type) buffer_get_type = nullptr;
    decltype(&ggml_backend_buft_get_device) buft_get_device = nullptr;
    decltype(&ggml_backend_dev_host_buffer_type) dev_host_buffer_type = nullptr;
    decltype(&ggml_backend_buft_alloc_buffer) buft_alloc_buffer = nullptr;
    decltype(&ggml_backend_buffer_get_base) buffer_get_base = nullptr;
    decltype(&ggml_backend_buffer_free) buffer_free = nullptr;
    // P2 (Fassung 9, optional): Rückruf der fünften Patchstelle (llama_model_set_user_ptr_cb) und CPU-Puffer über fremden Speicher
    void (*set_user_ptr_cb)(void * (*)(const char *, size_t, ggml_backend_buffer_t *, void *), void *) = nullptr;
    decltype(&ggml_backend_cpu_buffer_from_ptr) cpu_buffer_from_ptr = nullptr;
    // C (Fassung 10, optional): Zähler des Expertencaches der Karte (sechste Patchstelle llama_moe_cache_get_stats)
    bool (*moe_cache_get_stats)(llama_context *, uint64_t *) = nullptr;
    // Weg je Prompt-Länge (optional, Patch llama_set_moe_bypass): Expertencache und op_offload je llama_decode umgehen
    bool (*set_moe_bypass)(llama_context *, bool) = nullptr;
    // C2c (Fassung 13, optional): Zähler des Lesers (neunte Patchstelle llama_moe_cache_get_reader_stats)
    bool (*moe_cache_get_reader_stats)(llama_context *, uint64_t *) = nullptr;
    // Fassung 14 (optional): Op-Bezeichnung für die Zeitmessung (ggml-base)
    const char * (*op_desc)(const struct ggml_tensor *) = nullptr;
    // C2b (Fassung 12, optional): Abbilder des Aufrufers als Mappings (achte Patchstelle)
    void (*add_user_mapping)(llama_model *, const char *, const void *, size_t) = nullptr;
    // C2 (Fassung 11): Registrierfunktionen des Karten-Backends (ggml_backend_register_host_buffer), über die Geräteregistrierung
    ggml_backend_reg_t (*dev_backend_reg)(ggml_backend_dev_t) = nullptr;
    void * (*reg_get_proc_address)(ggml_backend_reg_t, const char *) = nullptr;
    decltype(&ggml_backend_load_all_from_path) load_all_from_path = nullptr;
    decltype(&ggml_backend_dev_by_type) dev_by_type = nullptr;
    decltype(&ggml_backend_dev_buffer_type) dev_buffer_type = nullptr;
    decltype(&ggml_backend_dev_count) dev_count = nullptr;
    decltype(&ggml_backend_dev_get) dev_get = nullptr;
    decltype(&ggml_backend_dev_memory) dev_memory = nullptr;
    decltype(&ggml_backend_dev_type) dev_type = nullptr;
    decltype(&ggml_backend_dev_get_props) dev_get_props = nullptr;
    // Speichertempo je Karte (u7g_karte_tempo, optional)
    decltype(&ggml_backend_dev_init) dev_init = nullptr;
    decltype(&ggml_backend_free) backend_free = nullptr;
    decltype(&ggml_backend_synchronize) synchronize = nullptr;
    decltype(&ggml_backend_alloc_ctx_tensors) alloc_ctx_tensors = nullptr;
    decltype(&ggml_backend_tensor_copy) tensor_copy = nullptr;
    decltype(&ggml_init) g_init = nullptr;
    decltype(&ggml_free) g_free = nullptr;
    decltype(&ggml_new_tensor_1d) new_tensor_1d = nullptr;
    void * sym(const char * n) const {
        for (bib_t b : bibs) {
            if (void * p = bib_sym(b, n)) return p;
        }
        return nullptr;
    }
};
static Llama L;
static bool g_offen = false;
static int g_protokoll = 1;   // 0 still, 1 Warnungen/Fehler, 2 alles

static void protokoll(enum ggml_log_level stufe, const char * text, void *) {
    if (g_protokoll >= 2 || (g_protokoll >= 1 && (stufe == GGML_LOG_LEVEL_WARN || stufe == GGML_LOG_LEVEL_ERROR))) {
        fputs(text, stderr);
    }
}

// --- UDiSCo: chunkweiser Leser ----------------------------------------------------------------------------------------------------
struct Udisco {
    bib_t bib = nullptr;
    int64_t (*oeffnen)(const char *, size_t, uint64_t) = nullptr;
    int64_t (*datei)(int64_t, const char *, size_t) = nullptr;
    int (*mitglied_lesen)(int64_t, int64_t, void *, size_t, uint64_t *) = nullptr;
    void (*schliessen)(int64_t) = nullptr;
    int64_t (*anzahl)(int64_t, int64_t) = nullptr;                                     // P1: Kartentensoren stückweise
    int64_t (*groesse)(int64_t, int64_t, int64_t) = nullptr;
    int (*chunk_lesen)(int64_t, int64_t, int64_t, void *, size_t, uint64_t *) = nullptr;
    int (*gespeichert_info)(int64_t, int64_t, int64_t, uint64_t *) = nullptr;           // P2: Lage roher Chunks in der Datei
    // 20.12.2026, Mitgliedssumme nebenher (ältere Bibliothek ohne diese Aufrufe: mitglied_lesen wie bisher)
    int (*mitglied_sha256)(int64_t, int64_t, char *) = nullptr;
    int (*sha256_hex)(const unsigned char *, uint64_t, char *) = nullptr;
    void * (*sha256_neu)() = nullptr;
    int (*sha256_weiter)(void *, const unsigned char *, uint64_t) = nullptr;
    int (*sha256_ende)(void *, char *) = nullptr;
    int (*roh_bereich)(int64_t, int64_t, uint64_t, void *, uint64_t) = nullptr;         // ein roher Chunk = ganzes Mitglied, ungeprüft
    bool verteilt() const {
        return anzahl && groesse && chunk_lesen && gespeichert_info && mitglied_sha256 && sha256_hex && sha256_neu && sha256_weiter && sha256_ende;
    }
};
static Udisco U;

// Prüfer: rechnet die SHA-256 ganzer Mitglieder auf mehreren Fäden, während schon weitergelesen wird. Das Laden gilt erst als gelungen,
// wenn alle Summen stimmen (warten_alle). Die Summe je Chunk ersetzt sie nicht: ein falsches, gültig neu gesiegeltes Manifest
// (Chunks vertauscht, weggelassen, doppelt) fällt nur hier auf. Der Speicher eines Auftrags muss bis warten(id) bestehen.
struct Pruefer {
    struct Auftrag { uint64_t id; const uint8_t * p; uint64_t n; std::string soll, wo; };
    std::mutex m;
    std::condition_variable cv, cv_fertig;
    std::vector<Auftrag> reihe;        // FIFO ab kopf
    size_t kopf = 0;
    std::vector<uint64_t> offen;       // Nummern wartend oder in Arbeit
    uint64_t naechste = 1;
    std::vector<std::thread> faeden;
    bool ende = false;
    std::string fehler;                // erster Befund (kleinste Nummer)
    uint64_t fehler_id = ~uint64_t(0);
    void starten(int f) {
        for (int k = 0; k < std::max(1, f); ++k) {
            try {
                faeden.emplace_back([this]() { arbeiten(); });
            } catch (const std::system_error &) {
                break;                 // ohne Faden rechnet geben() selbst
            }
        }
    }
    void rechnen(const Auftrag & a) {
        char ist[65] = {0};
        const int r = U.sha256_hex(a.p, a.n, ist);
        std::lock_guard<std::mutex> l(m);
        if ((r != 0 || a.soll != ist) && a.id < fehler_id) {
            fehler_id = a.id;
            fehler = a.wo + " beschädigt (SHA-256 des Mitglieds stimmt nicht)";
        }
        offen.erase(std::find(offen.begin(), offen.end(), a.id));
        cv_fertig.notify_all();
    }
    void arbeiten() {
        for (;;) {
            Auftrag a;
            {
                std::unique_lock<std::mutex> l(m);
                cv.wait(l, [this]() { return ende || kopf < reihe.size(); });
                if (kopf >= reihe.size()) return;
                a = std::move(reihe[kopf++]);
                if (kopf == reihe.size()) {
                    reihe.clear();
                    kopf = 0;
                }
            }
            rechnen(a);
        }
    }
    uint64_t geben(const uint8_t * p, uint64_t n, const char * soll, const std::string & wo) {
        Auftrag a{0, p, n, soll, wo};
        {
            std::lock_guard<std::mutex> l(m);
            a.id = naechste++;
            offen.push_back(a.id);
            if (!faeden.empty()) {
                const uint64_t id = a.id;
                reihe.push_back(std::move(a));
                cv.notify_one();
                return id;
            }
        }
        rechnen(a);
        return a.id;
    }
    void warten(uint64_t id) {         // 0 = kein Auftrag
        if (id == 0) return;
        std::unique_lock<std::mutex> l(m);
        cv_fertig.wait(l, [&]() { return std::find(offen.begin(), offen.end(), id) == offen.end(); });
    }
    bool warten_alle(std::string & grund) {
        std::unique_lock<std::mutex> l(m);
        cv_fertig.wait(l, [this]() { return offen.empty(); });
        if (fehler.empty()) return true;
        grund = fehler;
        return false;
    }
    void beenden() {
        {
            std::lock_guard<std::mutex> l(m);
            ende = true;
        }
        cv.notify_all();
        for (auto & x : faeden) x.join();
        faeden.clear();
    }
    ~Pruefer() { beenden(); }
};

// Summe eines Mitglieds, das in Stücken über den Doppelpuffer geht (Kartentensoren über STUECK): je Stück weiter(), am Ende enden()
struct Stromsumme {
    void * stand = nullptr;
    char soll[65] = {0};
    bool beginnen(int64_t h, int64_t nr) {   // false: Bibliothek oder Archiv ohne Summe, dann wie bisher nur je Chunk geprüft
        if (!U.verteilt() || U.mitglied_sha256(h, nr, soll) != 0) return false;
        stand = U.sha256_neu();
        return stand != nullptr;
    }
    void weiter(const uint8_t * p, uint64_t n) {
        if (stand) U.sha256_weiter(stand, p, n);
    }
    bool enden() {                      // true: stimmt oder war nicht begonnen
        if (!stand) return true;
        char ist[65] = {0};
        const int r = U.sha256_ende(stand, ist);
        stand = nullptr;
        return r == 0 && std::memcmp(ist, soll, 64) == 0;
    }
    ~Stromsumme() {
        if (stand) U.sha256_ende(stand, nullptr);
    }
};

// Schließer: verdrängte Archivgriffe schließt ein Hintergrundfaden (UnmapViewOfFile/munmap einer berührten Abbildung dauert);
// warten() am Ende des Ladens, danach ist kein Griff mehr offen
struct Schliesser {
    std::mutex m;
    std::condition_variable cv;
    std::vector<int64_t> offen;
    int laufend = 0;
    std::thread faden;
    bool ende = false;
    void starten() {
        faden = std::thread([this]() {
            std::unique_lock<std::mutex> l(m);
            for (;;) {
                cv.wait(l, [this]() { return ende || !offen.empty(); });
                if (offen.empty() && ende) return;
                int64_t h = offen.back();
                offen.pop_back();
                ++laufend;
                l.unlock();
                U.schliessen(h);
                l.lock();
                --laufend;
                cv.notify_all();
            }
        });
    }
    void spaeter(int64_t h) {
        {
            std::lock_guard<std::mutex> l(m);
            offen.push_back(h);
        }
        cv.notify_all();
    }
    void warten() {
        std::unique_lock<std::mutex> l(m);
        cv.wait(l, [this]() { return offen.empty() && laufend == 0; });
    }
    void beenden() {
        {
            std::lock_guard<std::mutex> l(m);
            ende = true;
        }
        cv.notify_all();
        if (faden.joinable()) faden.join();
    }
    ~Schliesser() { beenden(); }
};

// 20.12.2026: die Chunks [c0, c1) eines Mitglieds an ihre Versaetze in ziel lesen, verteilt auf `faeden` Faeden (vorher
// nacheinander in einem Faden). Jeder Chunk wird wie bisher von der Bibliothek gegen seine SHA-256 geprueft; der Leser des Griffs ist
// nur lesend und von mehreren Faeden nutzbar (so liest ihn auch udisco_uds7_chunks_mitglieder_lesen). Rueckgabe false mit Grund.
static bool chunks_verteilt_lesen(int faeden, int64_t h, int64_t nr, int64_t c0, int64_t c1, uint8_t * ziel, uint64_t soll,
                                  const std::string & wo, std::string & grund, std::atomic<bool> * defekt) {
    constexpr size_t GRUPPE = 8;   // 8 Chunks (bei 256 KiB 2 MiB) je Griff in die Arbeitsliste
    std::vector<uint64_t> lage(size_t(c1 - c0) + 1, 0);
    for (int64_t c = c0; c < c1; ++c) {
        const int64_t g = U.groesse(h, nr, c);
        if (g <= 0) {
            grund = wo + ": Chunk " + std::to_string(c) + " mit Größe " + std::to_string(g);
            return false;
        }
        lage[size_t(c - c0) + 1] = lage[size_t(c - c0)] + uint64_t(g);
    }
    if (lage.back() != soll) {
        grund = wo + ": Stück mit " + std::to_string(lage.back()) + " statt " + std::to_string(soll) + " Bytes";
        if (defekt) *defekt = true;
        return false;
    }
    const size_t n = lage.size() - 1;
    std::atomic<size_t> naechster{0};
    std::mutex sperre;
    size_t erster = n;   // der kleinste fehlerhafte Chunk, damit die Meldung nicht von der Reihenfolge der Faeden abhaengt
    int rc_erster = 0;
    auto arbeit = [&]() {
        for (size_t a = naechster.fetch_add(GRUPPE); a < n; a = naechster.fetch_add(GRUPPE)) {
            for (size_t i = a; i < std::min(n, a + GRUPPE); ++i) {
                uint64_t aus = 0;
                int r = U.chunk_lesen(h, nr, c0 + int64_t(i), ziel + lage[i], size_t(lage[i + 1] - lage[i]), &aus);
                if (r == 0 && aus != lage[i + 1] - lage[i]) r = -2;
                if (r != 0) {
                    std::lock_guard<std::mutex> l(sperre);
                    if (i < erster) {
                        erster = i;
                        rc_erster = r;
                    }
                    return;   // die uebrigen Faeden lesen ihre Gruppen zu Ende, das Stueck gilt danach als nicht lesbar
                }
            }
        }
    };
    const size_t f = std::min<size_t>(size_t(std::max(1, faeden)), (n + GRUPPE - 1) / GRUPPE);
    std::vector<std::thread> helfer;
    for (size_t k = 1; k < f; ++k) {
        try {
            helfer.emplace_back(arbeit);
        } catch (const std::system_error &) {   // kein weiterer Faden: mit den vorhandenen weiter
            break;
        }
    }
    arbeit();
    for (auto & x : helfer) x.join();
    if (erster < n) {
        grund = wo + " Chunk " + std::to_string(c0 + int64_t(erster)) + (rc_erster == -2 ? " beschädigt (" : " nicht lesbar (") +
                std::to_string(rc_erster) + ")";
        if (defekt && rc_erster == -2) *defekt = true;
        return false;
    }
    return true;
}

// Mitglied aus einem rohen Chunk in Stücken zu 4 MiB kopieren (ungeprüft, die Summe rechnet danach der Prüfer)
static bool roh_verteilt_lesen(int faeden, int64_t h, int64_t nr, uint8_t * ziel, uint64_t n) {
    constexpr uint64_t TEIL = uint64_t(4) << 20;
    std::atomic<uint64_t> naechster{0};
    std::atomic<bool> gut{true};
    auto arbeit = [&]() {
        for (uint64_t a = naechster.fetch_add(TEIL); a < n && gut; a = naechster.fetch_add(TEIL)) {
            if (U.roh_bereich(h, nr, a, ziel + a, std::min(TEIL, n - a)) != 0) gut = false;
        }
    };
    const uint64_t f = std::min<uint64_t>(uint64_t(std::max(1, faeden)), (n + TEIL - 1) / TEIL);
    std::vector<std::thread> helfer;
    for (uint64_t k = 1; k < f; ++k) {
        try {
            helfer.emplace_back(arbeit);
        } catch (const std::system_error &) {
            break;
        }
    }
    arbeit();
    for (auto & x : helfer) x.join();
    return gut;
}

// Ein Leser je Faden: je Archivpfad ein eigener Handle (die Bibliothek erwartet einen Handle je Faden)
struct Leser {
    // höchstens GRENZE Archive offen (zuletzt benutzte zuerst): die Tensoren kommen schichtweise, ein offenes Archiv hält seine
    // Abbildung im Arbeitssatz; alle offen ließ den Arbeitssatz beim Laden auf die Modellgröße steigen
    static constexpr size_t GRENZE = 1;
    static constexpr size_t ROH_AB = size_t(8) << 20;
    std::unordered_map<std::string, int64_t> handles;
    std::vector<std::string> reihe;   // zuletzt benutzt hinten
    Schliesser * schliesser = nullptr; // gesetzt: verdrängte Griffe im Hintergrund schließen
    int faeden = 1;                    // Fäden für die Chunks eines Mitglieds (leser_haupt: die Lesefäden des Modells)
    Pruefer * pruefer = nullptr;       // gesetzt (leser_haupt): Mitgliedssumme nebenher, wenn der Aufrufer auf die Nummer warten kann
    std::atomic<bool> * defekt = nullptr; // gesetzt: Archiv beschädigt (nicht: fehlt, zu groß, kein Speicher)
    ~Leser() { schliessen(); }
    void schliessen() {
        for (auto & kv : handles) U.schliessen(kv.second);
        handles.clear();
        reihe.clear();
    }
    // `id` gesetzt: der Aufrufer hält `ziel` bis pruefer->warten(*id); dann chunkweise auf `faeden` Fäden, die SHA-256 des Mitglieds
    // rechnet der Prüfer nebenher (*id = 0: schon geprüft). Ohne `id` ist das Mitglied bei Rückkehr vollständig geprüft.
    int lesen(const std::string & archiv, const std::string & mitglied, uint8_t * ziel, size_t n, std::string & grund, uint64_t * id = nullptr) {
        if (id) *id = 0;
        int64_t h = 0, nr = 0;
        if (griff(archiv, mitglied, h, nr, grund) != 0) return -1;
        uint64_t info[4] = {0, 0, 0, 0};
        char soll[65] = {0};
        const int64_t k = id && pruefer && U.verteilt() ? U.anzahl(h, nr) : 0;
        if (k > 1 && U.gespeichert_info(h, nr, 0, info) == 0 && U.mitglied_sha256(h, nr, soll) == 0) {
            const std::string wo = archiv + ": " + mitglied;
            if (!chunks_verteilt_lesen(faeden, h, nr, 0, k, ziel, n, wo, grund, defekt)) return -1;
            *id = pruefer->geben(ziel, n, soll, wo);
            return 0;
        }
        // Ein einziger roher Chunk (Expertentensoren, 100 MiB und mehr): in Stücken kopieren, seine Summe ist die des Mitglieds und
        // kommt vom Prüfer. -4: anders abgelegt, dann wie bisher
        if (k == 1 && U.roh_bereich && n >= ROH_AB && U.groesse(h, nr, 0) == int64_t(n) && U.mitglied_sha256(h, nr, soll) == 0 &&
            U.roh_bereich(h, nr, 0, ziel, 1) == 0) {
            const std::string wo = archiv + ": " + mitglied;
            if (!roh_verteilt_lesen(faeden, h, nr, ziel, n)) {
                grund = wo + " nicht lesbar";
                return -1;
            }
            *id = pruefer->geben(ziel, n, soll, wo);
            return 0;
        }
        uint64_t geschrieben = 0;
        int r = U.mitglied_lesen(h, nr, ziel, n, &geschrieben);
        if (r != 0 || geschrieben != n) {
            grund = archiv + ": " + mitglied + (r == -2 ? " beschädigt" : r == -5 ? " größer als erwartet" : " nicht lesbar") + " (" +
                    std::to_string(r) + ", " + std::to_string(geschrieben) + " von " + std::to_string(n) + " Bytes)";
            if (defekt && r == -2) *defekt = true;
            return -1;
        }
        return 0;
    }
    // Griff des Archivs (offen gehalten, höchstens GRENZE) und Nummer des Mitglieds
    int griff(const std::string & archiv, const std::string & mitglied, int64_t & h_aus, int64_t & nr_aus, std::string & grund) {
        auto it = handles.find(archiv);
        if (it != handles.end()) {
            reihe.erase(std::find(reihe.begin(), reihe.end(), archiv));
            reihe.push_back(archiv);
        } else {
            while (handles.size() >= GRENZE && !reihe.empty()) {
                if (schliesser) schliesser->spaeter(handles[reihe.front()]);
                else U.schliessen(handles[reihe.front()]);
                handles.erase(reihe.front());
                reihe.erase(reihe.begin());
            }
            int64_t h = U.oeffnen(archiv.c_str(), archiv.size(), ~uint64_t(0));
            if (h <= 0) {
                grund = archiv + ": nicht lesbar (" + std::to_string(h) + ")";
                if (defekt && h == -2) *defekt = true;
                return -1;
            }
            it = handles.emplace(archiv, h).first;
            reihe.push_back(archiv);
        }
        int64_t nr = U.datei(it->second, mitglied.c_str(), mitglied.size());
        if (nr < 0) {
            grund = archiv + ": Mitglied " + mitglied + (nr == -4 ? " fehlt" : " nicht lesbar (" + std::to_string(nr) + ")");
            return -1;
        }
        h_aus = it->second;
        nr_aus = nr;
        return 0;
    }
};

// --- Plan: woher jeder GGUF-Tensor kommt ------------------------------------------------------------------------------------------
// Zeilen, Felder mit Tabulator:  T <name> <archiv> <mitglied> <bytes>
//                                E <name> <archiv> <rolle> <n> <bytes_je_experte>   (Mitglieder e%04d.<rolle>, j = 0..n-1)
//                                U <name> <archiv> <mitglied> <bytes_quelle> <umformung>   (Fassung 15, Quelle BF16)
//                                S <name> <bytes> <k> (<archiv> <mitglied> <bytes>)*k        (Fassung 16, Teilarchive nacheinander)
// Umformung: durch Komma getrennte Schritte in dieser Reihenfolge -- f32 (BF16 -> F32), plus1, negexp (-exp, nur nach f32),
// zeilen:<start>:<nk>:<nvk>:<hd> (Zeilen [start, start+nk*nvk*hd) von (nk, nvk, hd) nach (nvk, nk, hd)), spalten:<nk>:<nvk>:<hd>
// (dasselbe auf den Spalten jeder Zeile). Zeile = ne[0] des Tensors (1D: ein Element).
struct Umformung {
    bool f32 = false;
    struct Schritt { char art; int64_t start, nk, nvk, hd; };   // 'p' plus1, 'e' negexp, 'z' zeilen, 's' spalten
    std::vector<Schritt> schritte;
};

struct TeilQuelle {
    std::string archiv, mitglied;
    uint64_t bytes = 0;
};

struct Eintrag {
    char art = 'T';
    std::string archiv, mitglied, rolle;
    uint64_t bytes = 0;
    int n = 0;
    Umformung um;   // U und V
    std::vector<TeilQuelle> teile;   // S (Fassung 16) und V (Fassung 18)
};

static bool umformung_lesen(const std::string & text, Umformung & u, std::string & grund) {
    std::vector<std::string> teile;
    size_t a = 0;
    for (size_t b; (b = text.find(',', a)) != std::string::npos; a = b + 1) teile.push_back(text.substr(a, b - a));
    teile.push_back(text.substr(a));
    for (size_t i = 0; i < teile.size(); ++i) {
        const std::string & t = teile[i];
        std::vector<std::string> f;
        size_t c = 0;
        for (size_t d; (d = t.find(':', c)) != std::string::npos; c = d + 1) f.push_back(t.substr(c, d - c));
        f.push_back(t.substr(c));
        auto zahl = [&](const std::string & z, int64_t & aus) -> bool {
            if (z.empty() || z.find_first_not_of("0123456789") != std::string::npos || z.size() > 12) return false;
            aus = std::stoll(z);
            return true;
        };
        Umformung::Schritt s{0, 0, 0, 0, 0};
        if (t == "f32") {
            if (i != 0) { grund = "f32 nur als erster Schritt"; return false; }
            u.f32 = true;
            continue;
        } else if (t == "plus1" || t == "negexp") {
            if (!u.f32) { grund = t + " nur nach f32"; return false; }
            s.art = t == "plus1" ? 'p' : 'e';
        } else if (f[0] == "zeilen" && f.size() == 5) {
            s.art = 'z';
            if (!zahl(f[1], s.start) || !zahl(f[2], s.nk) || !zahl(f[3], s.nvk) || !zahl(f[4], s.hd)) { grund = "zeilen: Zahl"; return false; }
        } else if (f[0] == "spalten" && f.size() == 4) {
            s.art = 's';
            if (!zahl(f[1], s.nk) || !zahl(f[2], s.nvk) || !zahl(f[3], s.hd)) { grund = "spalten: Zahl"; return false; }
        } else {
            grund = "Umformung '" + t + "' unbekannt";
            return false;
        }
        if ((s.art == 'z' || s.art == 's') && (s.nk < 1 || s.nvk < 1 || s.hd < 1)) { grund = "Umordnung mit 0"; return false; }
        u.schritte.push_back(s);
    }
    return true;
}

// Quellindex der Zielposition i im Bereich [start, start+nk*nvk*hd): Ziel (v, k, h) <- Quelle (k, v, h)
static inline int64_t v_quelle(int64_t i, int64_t start, int64_t nk, int64_t nvk, int64_t hd) {
    const int64_t r = i - start, h = r % hd, kv = r / hd, k = kv % nk, v = kv / nk;
    return start + (k * nvk + v) * hd + h;
}

static inline float bf16_f32(uint16_t b) {
    uint32_t x = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

// BF16-Quelle (n_werte Werte, Zeilenlänge zeile) nach ziel (F32 bei u.f32, sonst BF16); Rückgabe false mit grund bei Größenfehler
static bool umformen(const Umformung & u, int64_t zeile, const uint8_t * quelle, uint64_t quelle_bytes, uint8_t * ziel, uint64_t ziel_bytes,
                     std::string & grund) {
    if (zeile < 1 || quelle_bytes % 2 || (quelle_bytes / 2) % uint64_t(zeile)) { grund = "Quelle passt nicht zur Zeilenlänge"; return false; }
    const int64_t n = int64_t(quelle_bytes / 2), zeilen = n / zeile;
    if (u.f32 && uint64_t(n) > UINT64_MAX / 4) { grund = "Zielgröße zu groß"; return false; }
    const uint64_t soll = uint64_t(n) * (u.f32 ? 4 : 2);
    if (soll != ziel_bytes) { grund = "Ziel " + std::to_string(ziel_bytes) + " Bytes statt " + std::to_string(soll); return false; }
    // Umordnung als Quellindex je Zielposition (Zeilen und Spalten getrennt, mehrere Schritte nacheinander zusammengesetzt)
    std::vector<int64_t> zi, si;
    for (const auto & s : u.schritte) {
        if (s.art != 'z' && s.art != 's') continue;
        const int64_t laenge = s.art == 'z' ? zeilen : zeile;
        const int64_t start = s.art == 'z' ? s.start : 0;
        if (start < 0 || start > laenge || s.nk < 1 || s.nvk < 1 || s.hd < 1 ||
            s.nk > (laenge - start) / s.nvk / s.hd) { grund = "Umordnung über " + std::to_string(laenge) + " hinaus"; return false; }
        std::vector<int64_t> & idx = s.art == 'z' ? zi : si;
        if (idx.empty()) { idx.resize(size_t(laenge)); for (int64_t i = 0; i < laenge; ++i) idx[size_t(i)] = i; }
        std::vector<int64_t> neu(idx);
        for (int64_t i = start; i < start + s.nk * s.nvk * s.hd; ++i) neu[size_t(i)] = idx[size_t(v_quelle(i, start, s.nk, s.nvk, s.hd))];
        idx.swap(neu);
    }
    // Zusammenhängende BF16-Zeilen behalten ihr Bitmuster, auch bei Zeilentausch.
    if (!u.f32 && si.empty()) {
        if (!n) return true;
        if (zi.empty()) {
            std::memcpy(ziel, quelle, size_t(quelle_bytes));
        } else {
            const size_t breite = size_t(zeile) * 2;
            for (size_t r = 0; r < zi.size(); ++r)
                std::memcpy(ziel + r * breite, quelle + size_t(zi[r]) * breite, breite);
        }
        return true;
    }
    // Reihenfolge und Wiederholungen der Rechenschritte bleiben erhalten.
    std::vector<char> rechnung;
    for (const auto & s : u.schritte)
        if (s.art == 'p' || s.art == 'e') rechnung.push_back(s.art);
    for (int64_t r = 0; r < zeilen; ++r) {
        const int64_t rq = zi.empty() ? r : zi[size_t(r)];
        const auto * ein = quelle + size_t(rq * zeile) * 2;
        auto * aus = ziel + size_t(r * zeile) * (u.f32 ? 4 : 2);
        if (u.f32 && si.empty() && (rechnung.empty() || (rechnung.size() == 1 && rechnung.front() == 'p'))) {
            auto erweitern = [&](auto plus) {
                for (size_t c = 0; c < size_t(zeile); ++c) {
                    uint16_t b;
                    std::memcpy(&b, ein + 2 * c, 2);
                    const float f = plus(bf16_f32(b));
                    std::memcpy(aus + 4 * c, &f, 4);
                }
            };
            if (rechnung.empty()) erweitern([](float f) { return f; });
            else erweitern([](float f) { return f + 1.0f; });
            continue;
        }
        for (size_t c = 0; c < size_t(zeile); ++c) {
            uint16_t b;
            std::memcpy(&b, ein + 2 * (si.empty() ? c : size_t(si[c])), 2);
            if (!u.f32) {
                std::memcpy(aus + 2 * c, &b, 2);
                continue;
            }
            float f = bf16_f32(b);
            for (char art : rechnung) {
                if (art == 'p') f = f + 1.0f;
                else f = -std::exp(f);
            }
            std::memcpy(aus + 4 * c, &f, 4);
        }
    }
    return true;
}

// --- P2: Datei-Abbild roh abgelegter Tensoren ----------------------------------------------------------------------------------
// (Weg a): ein Tensor, den ggml nur über get_rows liest und der im Archiv roh und zusammenhängend liegt,
// wird nicht kopiert, sondern aus der Datei abgebildet (nur lesend, verdrängbar). Arbeitssatz nur für berührte Zeilen, kein privater
// Speicher. Die Ansicht beginnt an der Abbildungsgranularität (Basis ausgerichtet), der Tensor im Abstand des Mitglieds dahinter.
// Die SHA-256 des Mitglieds prüft dieser Weg nicht (Rundreise und Prüfakte des Konverters, `uds7modell pruefen`).
struct DateiAbbild {
    void * ansicht = nullptr;
    size_t laenge = 0;
#ifdef _WIN32
    HANDLE datei = INVALID_HANDLE_VALUE;
    HANDLE abbildung = nullptr;
#else
    int fd = -1;
#endif
    ggml_backend_buffer_t puffer = nullptr;
    // C2 (Fassung 11): an Ort und Stelle gepinnter Bereich [gepinnt, gepinnt + gepinnt_n) und die Freigabe des Backends
    void * gepinnt = nullptr;
    size_t gepinnt_n = 0;
    void (*loesen)(void *) = nullptr;
    // Fassung 16: Bereich aus Teilansichten (ansicht = Anfang, laenge = ganzer Bereich); je Teil eine Ansicht, gepinnte Teile einzeln
    bool teilbereich = false;
    struct Abschnitt { void * z; size_t n; bool privat; };   // Ansicht einer Datei oder privater Rest (Ende des letzten Teils)
    std::vector<Abschnitt> teil_ansichten;
    std::vector<void *> teil_gepinnt;
};

static void teilbereich_schliessen(DateiAbbild & a);

static void abbild_schliessen(DateiAbbild & a) {
    if (a.gepinnt && a.loesen) a.loesen(a.gepinnt);
    a.gepinnt = nullptr;
    a.gepinnt_n = 0;
    if (a.loesen) for (void * z : a.teil_gepinnt) a.loesen(z);
    a.teil_gepinnt.clear();
    if (a.puffer && L.buffer_free) L.buffer_free(a.puffer);
    a.puffer = nullptr;
    if (a.teilbereich) {
        teilbereich_schliessen(a);
        return;
    }
#ifdef _WIN32
    if (a.ansicht) UnmapViewOfFile(a.ansicht);
    if (a.abbildung) CloseHandle(a.abbildung);
    if (a.datei != INVALID_HANDLE_VALUE) CloseHandle(a.datei);
    a.abbildung = nullptr;
    a.datei = INVALID_HANDLE_VALUE;
#else
    if (a.ansicht) munmap(a.ansicht, a.laenge);
    if (a.fd >= 0) close(a.fd);
    a.fd = -1;
#endif
    a.ansicht = nullptr;
    a.laenge = 0;
}

// [versatz, versatz + n) der Datei abbilden; zeiger zeigt auf versatz
// Umgebungsvariable für llama setzen: der Host hat die statische Laufzeit (/MT), sein _putenv_s erreicht llama.dll nicht -- daher
// zusätzlich über die gemeinsame ucrtbase.dll (deren getenv liest llama.dll) und das Prozess-Environment
static void umgebung_setzen(const char * name, const char * wert) {
#ifdef _WIN32
    _putenv_s(name, wert);
    SetEnvironmentVariableA(name, wert);
    if (HMODULE ucrt = GetModuleHandleW(L"ucrtbase.dll")) {
        using putenv_s_t = int (*)(const char *, const char *);
        if (auto f = reinterpret_cast<putenv_s_t>(GetProcAddress(ucrt, "_putenv_s"))) f(name, wert);
    }
#else
    setenv(name, wert, 1);
#endif
}

// Größe einer Datei in Bytes, 0 wenn unbekannt
static uint64_t datei_groesse(const std::string & pfad) {
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA d;
    if (!GetFileAttributesExW(breit(pfad).c_str(), GetFileExInfoStandard, &d)) return 0;
    return (uint64_t(d.nFileSizeHigh) << 32) | d.nFileSizeLow;
#else
    struct stat st;
    return stat(pfad.c_str(), &st) == 0 ? uint64_t(st.st_size) : 0;
#endif
}

static bool abbild_oeffnen(const std::string & pfad, uint64_t versatz, uint64_t n, DateiAbbild & a, uint8_t *& zeiger, std::string & grund) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    const uint64_t gran = si.dwAllocationGranularity;
    const uint64_t start = versatz / gran * gran;
    a.datei = CreateFileW(breit(pfad).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (a.datei == INVALID_HANDLE_VALUE) {
        grund = pfad + ": CreateFileW " + std::to_string(GetLastError());
        return false;
    }
    a.abbildung = CreateFileMappingW(a.datei, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!a.abbildung) {
        grund = pfad + ": CreateFileMappingW " + std::to_string(GetLastError());
        abbild_schliessen(a);
        return false;
    }
    a.laenge = size_t(versatz - start + n);
    a.ansicht = MapViewOfFile(a.abbildung, FILE_MAP_READ, DWORD(start >> 32), DWORD(start & 0xffffffffu), a.laenge);
    if (!a.ansicht) {
        grund = pfad + ": MapViewOfFile " + std::to_string(GetLastError());
        abbild_schliessen(a);
        return false;
    }
#else
    const uint64_t gran = uint64_t(sysconf(_SC_PAGESIZE));
    const uint64_t start = versatz / gran * gran;
    a.fd = open(pfad.c_str(), O_RDONLY);
    if (a.fd < 0) {
        grund = pfad + ": open";
        return false;
    }
    a.laenge = size_t(versatz - start + n);
    void * v = mmap(nullptr, a.laenge, PROT_READ, MAP_SHARED, a.fd, off_t(start));
    if (v == MAP_FAILED) {
        grund = pfad + ": mmap";
        a.laenge = 0;
        abbild_schliessen(a);
        return false;
    }
    a.ansicht = v;
#endif
    zeiger = static_cast<uint8_t *>(a.ansicht) + (versatz - start);
    return true;
}

// --- Fassung 16: Teilansichten in einem reservierten zusammenhängenden Adressbereich ---------------------------------------------
// Jeder Teil wird als Ansicht seiner Datei nacheinander in den Bereich gelegt; der Konverter legt rohe Teile an 64 KiB ausgerichtet ab
// (Füllmitglied davor), jeder Teil außer dem letzten ist ein Vielfaches von 64 KiB. Vom letzten Teil wird nur bis zur letzten
// 64-KiB-Grenze abgebildet; der Rest (unter 64 KiB) kommt als Kopie in privaten Speicher dahinter -- die Datei braucht keine Füllung
// hinter den Daten (die Reihenfolge der Mitglieder bestimmt das Archiv, nicht der Konverter)
static constexpr uint64_t TEIL_AUSRICHTUNG = uint64_t(64) << 10;
struct TeilLage {
    std::string archiv;
    uint64_t versatz = 0, bytes = 0, laenge = 0, rest = 0;   // Daten in der Datei, Rohbytes, abgebildete Länge, kopierter Rest
};

#ifdef _WIN32
#ifndef MEM_RESERVE_PLACEHOLDER
#define MEM_RESERVE_PLACEHOLDER 0x00040000
#endif
#ifndef MEM_REPLACE_PLACEHOLDER
#define MEM_REPLACE_PLACEHOLDER 0x00004000
#endif
#ifndef MEM_PRESERVE_PLACEHOLDER
#define MEM_PRESERVE_PLACEHOLDER 0x00000002
#endif
// zur Laufzeit aus kernelbase.dll (ab Windows 10 1803): kein Bindungszwang an mincore.lib, ohne die Funktionen Kopie statt Ansicht
using virtualalloc2_t = PVOID (WINAPI *)(HANDLE, PVOID, SIZE_T, ULONG, ULONG, void *, ULONG);
using mapviewoffile3_t = PVOID (WINAPI *)(HANDLE, HANDLE, PVOID, ULONG64, SIZE_T, ULONG, ULONG, void *, ULONG);
static bool platzhalter_funktionen(virtualalloc2_t & va2, mapviewoffile3_t & mv3) {
    HMODULE kb = GetModuleHandleW(L"kernelbase.dll");
    if (!kb) kb = LoadLibraryW(L"kernelbase.dll");
    va2 = kb ? reinterpret_cast<virtualalloc2_t>(GetProcAddress(kb, "VirtualAlloc2")) : nullptr;
    mv3 = kb ? reinterpret_cast<mapviewoffile3_t>(GetProcAddress(kb, "MapViewOfFile3")) : nullptr;
    return va2 && mv3;
}
#endif

static void teilbereich_schliessen(DateiAbbild & a) {
#ifdef _WIN32
    // jede ersetzte Ansicht einzeln lösen; nicht ersetzte Platzhalter (Abbruch mitten im Aufbau) danach freigeben
    auto * b = static_cast<uint8_t *>(a.ansicht);
    size_t pos = 0;
    for (auto & s : a.teil_ansichten) {
        if (s.z && !s.privat) UnmapViewOfFile(s.z);
        else if (b) VirtualFree(b + pos, 0, MEM_RELEASE);   // privater Rest oder noch nicht ersetzter Platzhalter
        pos += s.n;
    }
    if (b && pos < a.laenge) VirtualFree(b + pos, 0, MEM_RELEASE);
#else
    if (a.ansicht) munmap(a.ansicht, a.laenge);   // eine Freigabe für Reserve und alle MAP_FIXED-Teile
#endif
    a.teil_ansichten.clear();
    a.teilbereich = false;
    a.ansicht = nullptr;
    a.laenge = 0;
}

// Bereich aus allen Teilen anlegen; false mit Grund, wenn ein Schritt scheitert (der Aufrufer liest dann Teil für Teil)
static bool teilbereich_oeffnen(const std::vector<TeilLage> & lagen, DateiAbbild & a, std::string & grund) {
    uint64_t gesamt = 0;
    for (const auto & l : lagen) gesamt += l.laenge + (l.rest + TEIL_AUSRICHTUNG - 1) / TEIL_AUSRICHTUNG * TEIL_AUSRICHTUNG;
    a.teilbereich = true;
    a.laenge = size_t(gesamt);
#ifdef _WIN32
    virtualalloc2_t va2 = nullptr;
    mapviewoffile3_t mv3 = nullptr;
    if (!platzhalter_funktionen(va2, mv3)) {
        grund = "VirtualAlloc2/MapViewOfFile3 fehlen (Windows älter als 10 1803)";
        a.teilbereich = false;
        a.laenge = 0;
        return false;
    }
    a.ansicht = va2(GetCurrentProcess(), nullptr, SIZE_T(gesamt), MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, nullptr, 0);
    if (!a.ansicht) {
        grund = "VirtualAlloc2 (Platzhalter " + std::to_string(gesamt) + " B) " + std::to_string(GetLastError());
        a.teilbereich = false;
        a.laenge = 0;
        return false;
    }
    auto * b = static_cast<uint8_t *>(a.ansicht);
    uint64_t pos = 0;
    for (size_t k = 0; k < lagen.size(); ++k) {
        const auto & l = lagen[k];
        HANDLE d = CreateFileW(breit(l.archiv).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (d == INVALID_HANDLE_VALUE) {
            grund = l.archiv + ": CreateFileW " + std::to_string(GetLastError());
            teilbereich_schliessen(a);
            return false;
        }
        if (l.laenge) {
            a.teil_ansichten.push_back({nullptr, size_t(l.laenge), false});
            // Platzhalter teilen: [pos, pos + laenge) wird eigener Platzhalter (nicht nötig, wenn er schon bis zum Ende reicht)
            if (pos + l.laenge < gesamt && !VirtualFree(b + pos, SIZE_T(l.laenge), MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)) {
                grund = "Platzhalter teilen (Teil " + std::to_string(k) + ") " + std::to_string(GetLastError());
                CloseHandle(d);
                teilbereich_schliessen(a);
                return false;
            }
            HANDLE abb = CreateFileMappingW(d, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (!abb) {
                grund = l.archiv + ": CreateFileMappingW " + std::to_string(GetLastError());
                CloseHandle(d);
                teilbereich_schliessen(a);
                return false;
            }
            void * v = mv3(abb, GetCurrentProcess(), b + pos, ULONG64(l.versatz), SIZE_T(l.laenge), MEM_REPLACE_PLACEHOLDER, PAGE_READONLY,
                           nullptr, 0);
            const DWORD fe = GetLastError();
            CloseHandle(abb);   // die Ansicht hält die Abbildung
            if (v != b + pos) {
                grund = l.archiv + ": MapViewOfFile3 (Teil " + std::to_string(k) + ") " + std::to_string(fe);
                CloseHandle(d);
                teilbereich_schliessen(a);
                return false;
            }
            a.teil_ansichten.back().z = v;
            pos += l.laenge;
        }
        if (l.rest) {   // Rest des letzten Teils: privater Speicher im verbleibenden Platzhalter, aus der Datei gelesen
            const uint64_t n = (l.rest + TEIL_AUSRICHTUNG - 1) / TEIL_AUSRICHTUNG * TEIL_AUSRICHTUNG;
            a.teil_ansichten.push_back({nullptr, size_t(n), true});
            void * v = va2(GetCurrentProcess(), b + pos, SIZE_T(n), MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE,
                           nullptr, 0);
            if (v != b + pos) {
                grund = "VirtualAlloc2 (Rest " + std::to_string(l.rest) + " B) " + std::to_string(GetLastError());
                CloseHandle(d);
                teilbereich_schliessen(a);
                return false;
            }
            a.teil_ansichten.back().z = v;
            OVERLAPPED ov{};
            const uint64_t ab = l.versatz + l.laenge;
            ov.Offset = DWORD(ab & 0xffffffffu);
            ov.OffsetHigh = DWORD(ab >> 32);
            DWORD gelesen = 0;
            if (!ReadFile(d, v, DWORD(l.rest), &gelesen, &ov) || gelesen != DWORD(l.rest)) {
                grund = l.archiv + ": Rest nicht lesbar (" + std::to_string(GetLastError()) + ")";
                CloseHandle(d);
                teilbereich_schliessen(a);
                return false;
            }
            DWORD alt = 0;
            VirtualProtect(v, SIZE_T(n), PAGE_READONLY, &alt);
            pos += n;
        }
        CloseHandle(d);
    }
#else
    void * r = mmap(nullptr, size_t(gesamt), PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (r == MAP_FAILED) {
        grund = "mmap (Reserve " + std::to_string(gesamt) + " B)";
        a.teilbereich = false;
        a.laenge = 0;
        return false;
    }
    a.ansicht = r;
    auto * b = static_cast<uint8_t *>(r);
    uint64_t pos = 0;
    for (size_t k = 0; k < lagen.size(); ++k) {
        const auto & l = lagen[k];
        const int fd = open(l.archiv.c_str(), O_RDONLY);
        if (fd < 0) {
            grund = l.archiv + ": open";
            teilbereich_schliessen(a);
            return false;
        }
        if (l.laenge) {
            void * v = mmap(b + pos, size_t(l.laenge), PROT_READ, MAP_SHARED | MAP_FIXED, fd, off_t(l.versatz));
            if (v != b + pos) {
                grund = l.archiv + ": mmap MAP_FIXED (Teil " + std::to_string(k) + ")";
                close(fd);
                teilbereich_schliessen(a);
                return false;
            }
            a.teil_ansichten.push_back({v, size_t(l.laenge), false});
            pos += l.laenge;
        }
        if (l.rest) {
            const uint64_t n = (l.rest + TEIL_AUSRICHTUNG - 1) / TEIL_AUSRICHTUNG * TEIL_AUSRICHTUNG;
            void * v = mmap(b + pos, size_t(n), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
            if (v != b + pos || pread(fd, v, size_t(l.rest), off_t(l.versatz + l.laenge)) != ssize_t(l.rest)) {
                grund = l.archiv + ": Rest nicht lesbar";
                close(fd);
                teilbereich_schliessen(a);
                return false;
            }
            mprotect(v, size_t(n), PROT_READ);
            a.teil_ansichten.push_back({v, size_t(n), true});
            pos += n;
        }
        close(fd);
    }
#endif
    return true;
}

struct Modell {
    llama_model * modell = nullptr;
    gguf_context * kopf = nullptr;
    std::unordered_map<std::string, Eintrag> plan;
    std::vector<std::string> ueberschreib_muster;
    std::vector<llama_model_tensor_buft_override> ueberschreib;
    int faeden = 8;
    bool trocken = false;   // nur Namen und Größen prüfen, nichts lesen (faeden < 0)
    std::string fehler;
    std::vector<uint8_t> puffer;          // Rückfall ohne gepinnten Puffer (P1)
    // P1 (11.12.2026): Kartentensoren über zwei gepinnte Stücke (Lesen des nächsten während des Hochladens des vorigen);
    // Host-Tensoren (CPU-Experten, PLE) werden direkt nach t->data gelesen, ohne Zwischenpuffer
    static constexpr size_t STUECK = size_t(256) << 20;
    ggml_backend_buffer_t stueck_puffer = nullptr;
    uint8_t * stueck[2] = {nullptr, nullptr};
    uint64_t bytes_direkt = 0, bytes_stueckweise = 0;
    uint64_t bytes_umgeformt = 0;   // Fassung 15: Planzeilen U
    int tensoren_teilansicht = 0;   // Fassung 16: Planzeilen S als Teilansichten (P2 über Teile)
    uint64_t bytes_teile = 0;       // Fassung 16: Planzeilen S kopiert (Teil für Teil)
    // P2: abgebildete Tensoren (Datei-Abbild statt Kopie), freigegeben erst nach dem Modell (Destruktor)
    bool abbild_aus = false;
    // C (Fassung 10): Experten der RAM-Schichten im gepinnten Host-Puffer der Karte (Schalter Bit 4), damit der Expertencache
    // fehlende Experten im Graphen direkt aus dem RAM in seine Kartenslots kopiert (llama_moe_cache, Suche im Graphen)
    bool experten_gepinnt = false;
    int haupt_karte = 0;
    // Verteilung (u7g_karten_setzen): GPU-Indizes und Anteile wie an llama.cpp gegeben; leer = nur haupt_karte
    std::vector<int> karten;
    std::vector<float> anteile;
    std::unordered_map<ggml_backend_dev_t, std::pair<uint64_t, int>> je_karte;   // Gerät -> Bytes und Tensoren im Kartenspeicher
    // C2 (Fassung 11, Schalter Bit 5): Experten (_exps) nur aus dem Datei-Abbild (roh abgelegt), jeder Bereich mit der Registrierung
    // der Karte gepinnt (nur lesend, cudaHostRegisterReadOnly); die Karte liest Fehlgriffe direkt aus dem Abbild. Kein Rückfall:
    // liegt ein Expertentensor nicht roh oder scheitert das Pinnen, scheitert das Laden (Rückfall C1 = Bit 4 ausdrücklich)
    bool experten_abbild = false;
    bool (*pinnen)(void *, size_t) = nullptr;
    void (*loesen)(void *) = nullptr;
    uint64_t bytes_gepinnt = 0;
    int tensoren_gepinnt = 0;
    // C2b (Fassung 12, Schalter Bit 6): Ringweg -- je Archiv eines Expertentensors ein Abbild der ganzen Datei (nicht gepinnt, nur
    // berührte Seiten), nach dem Laden als Mapping bei llama angemeldet; Bit 7: der Leser liest mit Direct I/O statt gepuffert
    bool experten_ring = false;
    bool ring_direkt = false;
    std::unordered_map<std::string, DateiAbbild *> ring_abbilder;   // Archivpfad -> Abbild der ganzen Datei (in abbilder)
    uint64_t ring_bytes_tensoren = 0;
    int ring_tensoren = 0;
    std::vector<std::unique_ptr<DateiAbbild>> abbilder;
    uint64_t bytes_abbild = 0;
    ~Modell() {
        for (auto & a : abbilder) abbild_schliessen(*a);
    }
    std::atomic<uint64_t> bytes{0};
    std::atomic<int> tensoren{0};
    std::vector<std::string> gesetzt;
    double lese_s = 0, setz_s = 0;
    double lese_t_s = 0, lese_e_s = 0;          // Aufteilung: dichte Tensoren (T) und Expertentensoren (E)
    uint64_t bytes_t = 0, bytes_e = 0;
    // Leser bleiben über alle Tensoren offen (je Archiv ein Griff je Faden): vorher öffnete jeder Rückruf die Archive neu.
    // Der Schließer steht vor den Lesern: er wird nach ihnen zerstört und schließt, was noch in der Warteschlange liegt
    Schliesser schliesser;
    Leser leser_haupt;
    Pruefer pruefer;
    std::atomic<bool> defekt{false};
    // Ring über den 2 * STUECK Bytes des Doppelpuffers für Kartentensoren bis STUECK: jeder Platz bleibt belegt, bis seine Summe
    // gerechnet ist; so laufen mehrere Summen zugleich, ohne zusätzlichen Speicher
    struct Ringplatz { size_t von, bis; uint64_t id; };
    std::vector<Ringplatz> ring;
    size_t ring_pos = 0;
    uint8_t * ring_platz(size_t n) {
        if (ring_pos + n > 2 * STUECK) ring_pos = 0;
        const size_t von = ring_pos, bis = von + n;
        for (size_t i = 0; i < ring.size();) {
            if (ring[i].von < bis && von < ring[i].bis) {
                pruefer.warten(ring[i].id);
                ring.erase(ring.begin() + std::ptrdiff_t(i));
            } else {
                ++i;
            }
        }
        ring_pos = (bis + 4095) & ~size_t(4095);
        return stueck[0] + von;
    }
    void ring_belegt(const uint8_t * p, size_t n, uint64_t id) {
        if (id) ring.push_back({size_t(p - stueck[0]), size_t(p - stueck[0]) + n, id});
    }
    void ring_leeren() {                // vor jeder anderen Nutzung des Doppelpuffers
        for (const auto & r : ring) pruefer.warten(r.id);
        ring.clear();
        ring_pos = 0;
    }
    std::vector<std::unique_ptr<Leser>> leser_faeden;
};

static double jetzt_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// P2: Rückruf der fünften Patchstelle -- eigener Host-Speicher für einen Tensor, wenn sein Mitglied roh und zusammenhängend liegt
static void * user_ptr(const char * name, size_t nbytes, ggml_backend_buffer_t * puffer, void * ud) {
    auto * m = static_cast<Modell *>(ud);
    *puffer = nullptr;
    if (m->abbild_aus || m->trocken || !U.gespeichert_info || !U.anzahl || !L.cpu_buffer_from_ptr) return nullptr;
    const bool exps = std::strstr(name, "_exps") != nullptr;
    if (m->experten_gepinnt && exps) return nullptr;
    const bool ring = m->experten_ring && exps;     // Bit 6: Ringweg, Abbild der ganzen Datei
    const bool muss = (m->experten_abbild || m->experten_ring) && exps;   // Bit 5/6: Experten nur aus dem Abbild
    auto nicht = [&](const std::string & grund) -> void * {
        if (muss) m->fehler += (m->fehler.empty() ? "" : "; ") + (std::string("Bit 5: ") + name + " " + grund);
        return nullptr;
    };
    auto it = m->plan.find(name);
    if (it != m->plan.end() && it->second.art == 'S' && it->second.bytes == nbytes) {
        // Fassung 16: Teile als Ansichten nacheinander; jede Vorbedingung, die nicht hält, heißt Kopie (Bit 5/6: Fehler)
        const Eintrag & e = it->second;
        std::vector<TeilLage> lagen;
        std::string grund;
        for (size_t k = 0; k < e.teile.size(); ++k) {
            const TeilQuelle & q = e.teile[k];
            int64_t h = 0, nr = 0;
            if (m->leser_haupt.griff(q.archiv, q.mitglied, h, nr, grund) != 0) return nicht("Teil " + std::to_string(k) + " nicht lesbar (" + grund + ")");
            const int64_t c_n = U.anzahl(h, nr);
            if (c_n <= 0) return nicht("Teil " + std::to_string(k) + " ohne Chunks");
            uint64_t start = 0, pos = 0;
            for (int64_t c = 0; c < c_n; ++c) {
                uint64_t f[4] = {0, 0, 0, 0};
                if (U.gespeichert_info(h, nr, c, f) != 0 || f[3] != 0 || f[0] != f[1]) return nicht("Teil " + std::to_string(k) + " liegt nicht roh");
                if (c == 0) start = f[2];
                else if (f[2] != start + pos) return nicht("Teil " + std::to_string(k) + " liegt nicht zusammenhängend");
                pos += f[1];
            }
            if (pos != q.bytes) return nicht("Teil " + std::to_string(k) + ": Größe im Archiv weicht ab");
            const bool letzter = k + 1 == e.teile.size();
            if (start % TEIL_AUSRICHTUNG != 0 || (!letzter && q.bytes % TEIL_AUSRICHTUNG != 0))
                return nicht("Teil " + std::to_string(k) + " nicht an 64 KiB ausgerichtet (Daten ab " + std::to_string(start) + ")");
            const uint64_t laenge = q.bytes / TEIL_AUSRICHTUNG * TEIL_AUSRICHTUNG;   // letzter Teil: Rest als Kopie
            lagen.push_back({q.archiv, start, q.bytes, laenge, q.bytes - laenge});
        }
        auto a = std::make_unique<DateiAbbild>();
        if (!teilbereich_oeffnen(lagen, *a, grund)) {
            if (muss) return nicht("Teilansicht nicht möglich (" + grund + ")");
            protokoll(GGML_LOG_LEVEL_WARN, ("u7g: Teilansicht " + std::string(name) + " nicht möglich (" + grund + "), Kopie\n").c_str(), nullptr);
            return nullptr;
        }
        a->puffer = L.cpu_buffer_from_ptr(a->ansicht, a->laenge);
        if (!a->puffer) {
            abbild_schliessen(*a);
            return nicht("ohne CPU-Puffer über der Teilansicht");
        }
        if (muss && !ring) {   // C2: jeden Teil einzeln pinnen (Experten liegen nie über zwei Teilen)
            a->loesen = m->loesen;
            for (const auto & s : a->teil_ansichten) {   // je Abschnitt (Ansicht bzw. privater Rest) einzeln
                if (!m->pinnen || !m->pinnen(s.z, s.n)) {
                    abbild_schliessen(*a);
                    return nicht("Teil nicht pinnbar (ggml_backend_register_host_buffer)");
                }
                a->teil_gepinnt.push_back(s.z);
                m->bytes_gepinnt += s.n;
            }
            m->tensoren_gepinnt++;
        }
        // Ringweg (Bit 6): der Leser des Expertencaches kennt nur ganze Dateien; Fehlgriffe aus Teilansichten liest llama über das
        // Abbild (kein Direct I/O für diese Teile)
        if (ring) {
            m->ring_bytes_tensoren += nbytes;
            m->ring_tensoren++;
        }
        m->tensoren_teilansicht++;
        void * z = a->ansicht;
        *puffer = a->puffer;
        m->abbilder.push_back(std::move(a));
        return z;
    }
    if (it == m->plan.end() || it->second.art != 'T' || it->second.bytes != nbytes) return nicht("nicht als ganzer Tensor im Plan");
    const Eintrag & e = it->second;
    int64_t h = 0, nr = 0;
    std::string grund;
    if (m->leser_haupt.griff(e.archiv, e.mitglied, h, nr, grund) != 0) return nicht("Archiv nicht lesbar (" + grund + ")");
    const int64_t k = U.anzahl(h, nr);
    if (k <= 0) return nicht("ohne Chunks");
    uint64_t start = 0, pos = 0;
    for (int64_t c = 0; c < k; ++c) {
        uint64_t f[4] = {0, 0, 0, 0};   // Rohbytes, gespeichert, Lage in der Datei, Art (0 roh)
        if (U.gespeichert_info(h, nr, c, f) != 0 || f[3] != 0 || f[0] != f[1]) return nicht("liegt nicht roh im Archiv");
        if (c == 0) {
            start = f[2];
        } else if (f[2] != start + pos) {
            return nicht("liegt nicht zusammenhängend im Archiv");
        }
        pos += f[1];
    }
    if (pos != nbytes) return nicht("Größe im Archiv weicht ab");
    if (ring) {   // C2b: ganze Datei abbilden (ein Abbild je Archiv), nicht pinnen; llama liest Fehlgriffe über den Ring
        auto f = m->ring_abbilder.find(e.archiv);
        DateiAbbild * ab = f == m->ring_abbilder.end() ? nullptr : f->second;
        if (!ab) {
            const uint64_t groesse = datei_groesse(e.archiv);
            if (groesse < start + nbytes) return nicht("Dateigröße unbekannt");
            auto a = std::make_unique<DateiAbbild>();
            uint8_t * z0 = nullptr;
            if (!abbild_oeffnen(e.archiv, 0, groesse, *a, z0, grund)) return nicht("nicht abbildbar (" + grund + ")");
            a->puffer = L.cpu_buffer_from_ptr(a->ansicht, a->laenge);
            if (!a->puffer) {
                abbild_schliessen(*a);
                return nicht("ohne CPU-Puffer über dem Abbild");
            }
            ab = a.get();
            m->abbilder.push_back(std::move(a));
            m->ring_abbilder[e.archiv] = ab;
        }
        *puffer = ab->puffer;
        m->ring_bytes_tensoren += nbytes;
        m->ring_tensoren++;
        return static_cast<uint8_t *>(ab->ansicht) + start;
    }
    auto a = std::make_unique<DateiAbbild>();
    uint8_t * z = nullptr;
    if (!abbild_oeffnen(e.archiv, start, nbytes, *a, z, grund)) {
        if (muss) return nicht("nicht abbildbar (" + grund + ")");
        protokoll(GGML_LOG_LEVEL_WARN, ("u7g: Abbild " + std::string(name) + " nicht möglich (" + grund + "), Kopie\n").c_str(), nullptr);
        return nullptr;
    }
    a->puffer = L.cpu_buffer_from_ptr(a->ansicht, a->laenge);
    if (!a->puffer) {
        abbild_schliessen(*a);
        return nicht("ohne CPU-Puffer über dem Abbild");
    }
    if (muss) {   // C2: genau den Tensorbereich an Ort und Stelle pinnen (die Karte liest ihn bei Fehlgriffen direkt)
        if (!m->pinnen || !m->pinnen(z, nbytes)) {
            abbild_schliessen(*a);
            return nicht("nicht pinnbar (ggml_backend_register_host_buffer)");
        }
        a->gepinnt = z;
        a->gepinnt_n = nbytes;
        a->loesen = m->loesen;
        m->bytes_gepinnt += nbytes;
        m->tensoren_gepinnt++;
    }
    *puffer = a->puffer;
    m->abbilder.push_back(std::move(a));
    return z;
}

// P1 (11.12.2026): zwei gepinnte Stücke für Kartentensoren, angelegt beim ersten Kartentensor über den Host-Puffertyp der Karte;
// ohne gepinnten Puffertyp ein gewöhnlicher Rückfallpuffer derselben Größe
// 23.12.2026 (Inkling-2-Mini, Ablage mit Expertentensoren als ein roher Chunk von 382 MB): ein Chunk über Modell::STUECK passt in
// keines der beiden gepinnten Stücke. Dann liest der Aufrufer das Mitglied ganz über den Rückfallpuffer (`puffer`). Dessen Größe
// darf nie einer bloß behaupteten Angabe folgen (Notstopp 22.12. mit 86 GB): die Chunkgrößen müssen genau `soll` ergeben
// (Tensorgröße aus dem Plan) und durch wirklich gespeicherte Bytes gedeckt sein -- dieselbe Schranke wie uds7::vorab_hoechstens
// (include/udisco/uds7_stufen.hpp): höchstens das 256-Fache der gespeicherten Bytes, mindestens 16 MiB. Rückgabe false mit Grund.
static uint64_t vorab_hoechstens(uint64_t behauptet, uint64_t gespeichert) {
    const uint64_t decke = gespeichert > (UINT64_MAX >> 8U) ? UINT64_MAX : gespeichert * 256U;
    const uint64_t mindestens = uint64_t(16) << 20U;
    const uint64_t h = decke > mindestens ? decke : mindestens;
    return behauptet < h ? behauptet : h;
}

static bool uebergross_pruefen(int64_t h, int64_t nr, int64_t c_n, uint64_t soll, const std::string & wo, bool & gross,
                               std::string & grund, std::atomic<bool> * defekt, uint64_t stueck = Modell::STUECK) {
    gross = false;
    uint64_t summe = 0, gespeichert = 0;
    for (int64_t c = 0; c < c_n; ++c) {
        const int64_t g = U.groesse(h, nr, c);
        if (g <= 0) {
            grund = wo + ": Chunk " + std::to_string(c) + " mit Größe " + std::to_string(g);
            return false;
        }
        if (uint64_t(g) > stueck) gross = true;
        summe += uint64_t(g);
        if (summe > soll) break;   // schon zu groß: nicht weiter zählen
    }
    if (!gross) return true;
    if (summe != soll) {
        grund = wo + ": Chunks ergeben mindestens " + std::to_string(summe) + " Bytes, der Plan nennt " + std::to_string(soll);
        if (defekt) *defekt = true;
        return false;
    }
    if (!U.gespeichert_info) {
        grund = wo + ": Chunk größer als ein Stück, die Bibliothek nennt die gespeicherten Bytes nicht";
        return false;
    }
    for (int64_t c = 0; c < c_n; ++c) {
        uint64_t f[4] = {0, 0, 0, 0};
        if (U.gespeichert_info(h, nr, c, f) != 0) {
            grund = wo + ": Chunk " + std::to_string(c) + " ohne Angabe der gespeicherten Bytes";
            return false;
        }
        gespeichert += f[1];
    }
    if (vorab_hoechstens(soll, gespeichert) != soll) {
        grund = wo + ": " + std::to_string(soll) + " Bytes behauptet, nur " + std::to_string(gespeichert) +
                " gespeichert -- über der Vorabschranke, kein Puffer angelegt";
        if (defekt) *defekt = true;
        return false;
    }
    return true;
}

static bool stuecke_holen(Modell * m, ggml_tensor * t) {
    if (m->stueck[0]) return true;
    ggml_backend_dev_t dev = L.buft_get_device(L.buffer_get_type(t->buffer));
    ggml_backend_buffer_type_t hb = dev ? L.dev_host_buffer_type(dev) : nullptr;
    if (hb) m->stueck_puffer = L.buft_alloc_buffer(hb, 2 * Modell::STUECK);
    if (m->stueck_puffer) {
        m->stueck[0] = static_cast<uint8_t *>(L.buffer_get_base(m->stueck_puffer));
    } else {
        m->puffer.resize(2 * Modell::STUECK);
        m->stueck[0] = m->puffer.data();
    }
    m->stueck[1] = m->stueck[0] + Modell::STUECK;
    return m->stueck[0] != nullptr;
}

static void stuecke_freigeben(Modell * m) {
    if (m->stueck_puffer) L.buffer_free(m->stueck_puffer);
    m->stueck_puffer = nullptr;
    m->stueck[0] = m->stueck[1] = nullptr;
    std::vector<uint8_t>().swap(m->puffer);
}

// Experten j0..j1-1 eines E-Eintrags parallel nach ziel (ziel zeigt auf Experte j0)
static bool experten_lesen(Modell * m, const Eintrag & e, int j0, int j1, uint8_t * ziel, std::string & fehler) {
    const int f = std::max(1, std::min(m->faeden, j1 - j0));
    while (int(m->leser_faeden.size()) < f) {
        m->leser_faeden.push_back(std::make_unique<Leser>());
        m->leser_faeden.back()->schliesser = &m->schliesser;
        m->leser_faeden.back()->defekt = &m->defekt;
    }
    std::atomic<int> naechster{j0};
    std::mutex fs;
    std::string erster_fehler;
    std::vector<std::thread> arbeiter;
    for (int k = 0; k < f; ++k) {
        arbeiter.emplace_back([&, k]() {
            Leser & le = *m->leser_faeden[k];
            char mitglied[64];
            for (int j = naechster++; j < j1; j = naechster++) {
                snprintf(mitglied, sizeof(mitglied), "e%04d.%s", j, e.rolle.c_str());
                std::string grund;
                if (le.lesen(e.archiv, mitglied, ziel + uint64_t(j - j0) * e.bytes, e.bytes, grund) != 0) {
                    std::lock_guard<std::mutex> l(fs);
                    if (erster_fehler.empty()) erster_fehler = grund;
                    naechster = j1;
                    return;
                }
            }
        });
    }
    for (auto & a : arbeiter) a.join();
    if (!erster_fehler.empty()) {
        fehler = erster_fehler;
        return false;
    }
    return true;
}

// Fassung 16: Tensor aus Teilarchiven setzen (Kopie). Host: jeder Teil direkt an seinen Versatz in t->data. Karte: je Teil Chunk-Gruppen
// bis STUECK, gelesen im Doppelpuffer (Teil i+1 lesen, während Teil i hochgeladen wird); der Griff wird je Stück neu geholt, weil der
// Leser nur ein Archiv offen hält
static bool geteilt_setzen(Modell * m, ggml_tensor * t, const Eintrag & e, bool host, std::string & grund) {
    if (host) {
        uint8_t * ziel = static_cast<uint8_t *>(t->data);
        uint64_t von = 0;
        for (const auto & q : e.teile) {
            uint64_t id = 0;   // ziel bleibt bis zum Ende des Ladens, gewartet wird dort
            if (m->leser_haupt.lesen(q.archiv, q.mitglied, ziel + von, size_t(q.bytes), grund, &id) != 0) return false;
            von += q.bytes;
        }
        return true;
    }
    if (!stuecke_holen(m, t)) {
        grund = "kein Zwischenpuffer für die Karte";
        return false;
    }
    m->ring_leeren();
    struct Stueck { size_t k; uint64_t von, bis; int64_t c0, c1; };   // c0 < 0: ganzer Teil (Teil <= STUECK, ohne Chunkweg)
    std::vector<Stueck> st;
    uint64_t basis = 0;
    for (size_t k = 0; k < e.teile.size(); ++k) {
        const auto & q = e.teile[k];
        if (q.bytes <= Modell::STUECK || !U.anzahl || !U.groesse || !U.chunk_lesen) {
            if (q.bytes > Modell::STUECK) {   // alte Bibliothek ohne chunkweises Lesen: Teil ganz über den Rückfallpuffer
                m->puffer.resize(std::max<size_t>(m->puffer.size(), size_t(q.bytes)));
                if (m->leser_haupt.lesen(q.archiv, q.mitglied, m->puffer.data(), size_t(q.bytes), grund) != 0) return false;
                L.tensor_set(t, m->puffer.data(), basis, q.bytes);
            } else {
                st.push_back({k, basis, basis + q.bytes, -1, -1});
            }
            basis += q.bytes;
            continue;
        }
        int64_t h = 0, nr = 0;
        if (m->leser_haupt.griff(q.archiv, q.mitglied, h, nr, grund) != 0) return false;
        const int64_t c_n = U.anzahl(h, nr);
        bool gross = false;
        if (!uebergross_pruefen(h, nr, c_n, q.bytes, q.archiv + ": " + q.mitglied, gross, grund, &m->defekt)) return false;
        if (gross) {   // ein Chunk über STUECK: Teil ganz über den Rückfallpuffer, Größe oben gedeckt
            m->puffer.resize(std::max<size_t>(m->puffer.size(), size_t(q.bytes)));
            if (m->leser_haupt.lesen(q.archiv, q.mitglied, m->puffer.data(), size_t(q.bytes), grund) != 0) return false;
            L.tensor_set(t, m->puffer.data(), basis, q.bytes);
            basis += q.bytes;
            continue;
        }
        uint64_t von = basis, groesse = 0;
        int64_t c0 = 0;
        for (int64_t c = 0; c < c_n; ++c) {
            const int64_t g = U.groesse(h, nr, c);
            if (g <= 0 || uint64_t(g) > Modell::STUECK) {
                grund = q.mitglied + ": Chunk " + std::to_string(c) + " mit Größe " + std::to_string(g);
                return false;
            }
            if (groesse + uint64_t(g) > Modell::STUECK) {
                st.push_back({k, von, von + groesse, c0, c});
                von += groesse;
                groesse = 0;
                c0 = c;
            }
            groesse += uint64_t(g);
        }
        st.push_back({k, von, von + groesse, c0, c_n});
        if (von + groesse != basis + q.bytes) {
            m->defekt = true;
            grund = q.mitglied + ": Chunks ergeben " + std::to_string(von + groesse - basis) + " Bytes, der Plan nennt " + std::to_string(q.bytes);
            return false;
        }
        basis += q.bytes;
    }
    uint64_t ids[2] = {0, 0};        // laufende Summe je Pufferhälfte: vor dem nächsten Lesen dorthin abwarten
    auto lesen = [&](const Stueck & s, int b, std::string & g) -> bool {
        const auto & q = e.teile[s.k];
        m->pruefer.warten(ids[b]);
        ids[b] = 0;
        if (s.c0 < 0) return m->leser_haupt.lesen(q.archiv, q.mitglied, m->stueck[b], size_t(q.bytes), g, &ids[b]) == 0;
        int64_t h = 0, nr = 0;
        if (m->leser_haupt.griff(q.archiv, q.mitglied, h, nr, g) != 0) return false;
        return chunks_verteilt_lesen(m->faeden, h, nr, s.c0, s.c1, m->stueck[b], s.bis - s.von, q.archiv + ": " + q.mitglied, g, &m->defekt);
    };
    if (st.empty()) return true;
    // Summe der Teile über STUECK: Soll vorab holen (der Griff wechselt später), Stück für Stück neben dem Hochladen rechnen
    std::vector<std::unique_ptr<Stromsumme>> summen(e.teile.size());
    for (const auto & s : st) {
        if (s.c0 < 0 || summen[s.k]) continue;
        int64_t h = 0, nr = 0;
        if (m->leser_haupt.griff(e.teile[s.k].archiv, e.teile[s.k].mitglied, h, nr, grund) != 0) return false;
        summen[s.k] = std::make_unique<Stromsumme>();
        summen[s.k]->beginnen(h, nr);
    }
    if (!lesen(st[0], 0, grund)) return false;
    for (size_t i = 0; i < st.size(); ++i) {
        std::string gn;
        bool ok_n = true;
        std::thread vorlesen, summe;
        const uint8_t * hier = m->stueck[i & 1];
        if (st[i].c0 >= 0) summe = std::thread([&, i]() { summen[st[i].k]->weiter(hier, st[i].bis - st[i].von); });
        if (i + 1 < st.size()) vorlesen = std::thread([&, i]() { ok_n = lesen(st[i + 1], int((i + 1) & 1), gn); });
        L.tensor_set(t, hier, st[i].von, st[i].bis - st[i].von);
        if (vorlesen.joinable()) vorlesen.join();
        if (summe.joinable()) summe.join();
        if (!ok_n) {
            grund = gn;
            m->pruefer.warten(ids[0]);
            m->pruefer.warten(ids[1]);
            return false;
        }
        if (st[i].c0 >= 0 && (i + 1 == st.size() || st[i + 1].k != st[i].k) && !summen[st[i].k]->enden()) {
            grund = e.teile[st[i].k].archiv + ": " + e.teile[st[i].k].mitglied + " beschädigt (SHA-256 des Mitglieds stimmt nicht)";
            m->defekt = true;
            m->pruefer.warten(ids[0]);
            m->pruefer.warten(ids[1]);
            return false;
        }
    }
    m->pruefer.warten(ids[0]);          // der Doppelpuffer gehört danach wieder dem Ring
    m->pruefer.warten(ids[1]);
    return true;
}

// Fassung 18, Planzeile V: die Teile einer BF16-Quelle nacheinander in `quelle` (e.bytes groß) lesen
// `ids`: laufende Summen, vor dem Freigeben der Quelle abzuwarten
static bool v_quelle_lesen(Modell * m, const Eintrag & e, uint8_t * quelle, std::string & grund, std::vector<uint64_t> & ids) {
    uint64_t von = 0;
    for (size_t k = 0; k < e.teile.size(); ++k) {
        const auto & q = e.teile[k];
        std::string g;
        uint64_t id = 0;
        if (von + q.bytes > e.bytes || m->leser_haupt.lesen(q.archiv, q.mitglied, quelle + von, size_t(q.bytes), g, &id) != 0) {
            grund = "Teil " + std::to_string(k) + ": " + (g.empty() ? std::string("über die Quellgröße") : g);
            return false;
        }
        if (id) ids.push_back(id);
        von += q.bytes;
    }
    return true;
}

static void tensor_setzen_intern(ggml_tensor * t, Modell * m);

// Nach dem letzten Tensor des Plans auf alle Summen warten, noch im Rückruf: scheitert llama.cpp danach, gibt es die Tensorpuffer
// selbst frei, und dann darf kein Prüffaden mehr darin lesen. Das Ergebnis wertet u7g_modell_laden aus.
static void tensor_setzen(ggml_tensor * t, void * ud) {
    Modell * m = static_cast<Modell *>(ud);
    tensor_setzen_intern(t, m);
    if (m->gesetzt.size() >= m->plan.size() || !m->fehler.empty()) {
        std::string g;
        m->pruefer.warten_alle(g);
    }
}

static void tensor_setzen_intern(ggml_tensor * t, Modell * m) {
    const std::string name = t->name;
    auto it = m->plan.find(name);
    const size_t n = L.nbytes(t);
    if (it == m->plan.end()) {   // alle Abweichungen sammeln (ein Lauf zeigt den ganzen Befund)
        m->fehler += (m->fehler.empty() ? "" : "; ") + ("Tensor " + name + " wird vom Modell angelegt, steht aber nicht im UDS7-Plan");
        return;
    }
    const Eintrag & e = it->second;
    const uint64_t erwartet = e.art == 'E' ? e.bytes * uint64_t(e.n) : (e.art == 'U' || e.art == 'V') ? e.bytes / 2 * (e.um.f32 ? 4 : 2) : e.bytes;   // S: Summe
    if (erwartet != n) {
        m->fehler += (m->fehler.empty() ? "" : "; ") +
                     ("Tensor " + name + ": ggml erwartet " + std::to_string(n) + " Bytes, der Plan nennt " + std::to_string(erwartet));
        return;
    }
    if (m->trocken) {
        m->tensoren++;
        m->gesetzt.push_back(name);
        return;
    }
    if (!m->fehler.empty()) return;
    // P2: liegt im Datei-Abbild, nichts zu lesen (nach Adresse, nicht nach Name: ein Duplikat desselben Namens auf der Karte,
    // etwa token_embd als Ausgabe bei gebundenen Gewichten, wird weiter gelesen)
    bool abgebildet = false;
    for (const auto & a : m->abbilder) {
        const auto * b = static_cast<const uint8_t *>(a->ansicht);
        const auto * d = static_cast<const uint8_t *>(t->data);
        if (d && d >= b && d + n <= b + a->laenge) abgebildet = true;
    }
    if (abgebildet) {
        m->bytes_abbild += n;
        m->bytes += n;
        m->tensoren++;
        m->gesetzt.push_back(name);
        return;
    }
    const bool host = t->buffer && t->data && L.buffer_is_host(t->buffer);
    if (!host && t->buffer) {
        auto & jk = m->je_karte[L.buft_get_device(L.buffer_get_type(t->buffer))];
        jk.first += n;
        jk.second++;
    }
    double t0 = jetzt_s();
    if (e.art == 'S') {   // Fassung 16: Teile nacheinander; Host direkt nach t->data, Karte in Stücken bis STUECK (Doppelpuffer)
        std::string g;
        if (!geteilt_setzen(m, t, e, host, g)) {
            m->fehler = name + ": " + g;
            return;
        }
        const double d = jetzt_s() - t0;
        m->lese_t_s += d;
        m->lese_s += d;
        m->bytes_t += n;
        m->bytes_teile += n;
        if (host) m->bytes_direkt += n;
        else m->bytes_stueckweise += n;
        m->bytes += n;
        m->tensoren++;
        m->gesetzt.push_back(name);
        return;
    }
    if (e.art == 'U' || e.art == 'V') {   // Fassung 15/17: Quelle ganz lesen (V: Teile nacheinander), nativ umformen, schreiben
        std::vector<uint8_t> quelle(e.bytes), aus;
        std::string g;
        struct Warten {                 // auf jedem Weg hinaus, bevor `quelle` verschwindet (nach ihr angelegt, vor ihr zerstört)
            Pruefer & p;
            std::vector<uint64_t> ids;
            ~Warten() {
                for (uint64_t x : ids) p.warten(x);
            }
        } summen{m->pruefer, {}};
        if (e.art == 'U') {
            uint64_t id = 0;
            if (m->leser_haupt.lesen(e.archiv, e.mitglied, quelle.data(), e.bytes, g, &id) != 0) {
                m->fehler = name + ": " + g;
                return;
            }
            if (id) summen.ids.push_back(id);
        } else {
            if (!v_quelle_lesen(m, e, quelle.data(), g, summen.ids)) {
                m->fehler = name + ": " + g;
                return;
            }
            m->bytes_teile += n;
        }
        const double lese_u = jetzt_s() - t0;
        uint8_t * ziel = host ? static_cast<uint8_t *>(t->data) : nullptr;
        if (!ziel) {
            aus.resize(n);
            ziel = aus.data();
        }
        const int64_t zeile = t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1 ? 1 : t->ne[0];
        if (!umformen(e.um, zeile, quelle.data(), e.bytes, ziel, n, g)) {
            m->fehler = name + ": Umformung: " + g;
            return;
        }
        if (!host) L.tensor_set(t, ziel, 0, n);
        m->lese_t_s += lese_u;
        m->lese_s += lese_u;
        m->bytes_t += n;
        m->setz_s += jetzt_s() - t0 - lese_u;
        m->bytes_umgeformt += n;
        m->bytes += n;
        m->tensoren++;
        m->gesetzt.push_back(name);
        return;
    }
    double lese = 0;   // reine Lesezeit (bei Kartentensoren überlappt mit dem Hochladen)
    std::string grund;
    if (host) {
        // direkt in den Host-Puffer des Tensors: kein Zwischenpuffer, keine Kopie
        uint8_t * ziel = static_cast<uint8_t *>(t->data);
        uint64_t id = 0;   // ziel bleibt bis zum Ende des Ladens, gewartet wird dort
        bool ok = e.art == 'T' ? m->leser_haupt.lesen(e.archiv, e.mitglied, ziel, n, grund, &id) == 0
                               : experten_lesen(m, e, 0, e.n, ziel, grund);
        if (!ok) {
            m->fehler = name + ": " + grund;
            return;
        }
        lese = jetzt_s() - t0;
        m->bytes_direkt += n;
    } else {
        if (!stuecke_holen(m, t)) {
            m->fehler = name + ": kein Zwischenpuffer für die Karte";
            return;
        }
        const bool im_ring = e.art == 'T' && n <= Modell::STUECK;
        if (im_ring) {
            uint8_t * platz = m->ring_platz(n);
            uint64_t id = 0;
            const double a = jetzt_s();
            if (m->leser_haupt.lesen(e.archiv, e.mitglied, platz, n, grund, &id) != 0) {
                m->fehler = name + ": " + grund;
                return;
            }
            lese = jetzt_s() - a;
            m->ring_belegt(platz, n, id);
            L.tensor_set(t, platz, 0, n);
        } else {
            m->ring_leeren();
        }
        Stromsumme summe;                 // dichter Tensor über STUECK
        // Teilstücke [von, bis) des Tensors: Experten in Gruppen bis STUECK, dichte Tensoren in Chunk-Gruppen bis STUECK
        struct Teil { uint64_t von, bis; int j0, j1; int64_t c0, c1; };
        std::vector<Teil> teile;
        int64_t h = 0, nr = 0, n_chunks = 0;
        if (im_ring) {
            // oben fertig
        } else if (e.art == 'E') {
            const int je = int(std::max<uint64_t>(1, Modell::STUECK / std::max<uint64_t>(1, e.bytes)));
            if (e.bytes > Modell::STUECK) {
                m->fehler = name + ": Experte größer als ein Stück (" + std::to_string(e.bytes) + " Bytes)";
                return;
            }
            for (int j = 0; j < e.n; j += je) {
                int j1 = std::min(e.n, j + je);
                teile.push_back({uint64_t(j) * e.bytes, uint64_t(j1) * e.bytes, j, j1, 0, 0});
            }
        } else if (!U.anzahl || !U.groesse || !U.chunk_lesen) {   // alte Bibliothek ohne chunkweises Lesen: Rückfall ganzer Tensor
            m->puffer.resize(std::max<size_t>(m->puffer.size(), n));
            if (m->leser_haupt.lesen(e.archiv, e.mitglied, m->puffer.data(), n, grund) != 0) {
                m->fehler = name + ": " + grund;
                return;
            }
            lese = jetzt_s() - t0;
            L.tensor_set(t, m->puffer.data(), 0, n);
        } else {
            if (m->leser_haupt.griff(e.archiv, e.mitglied, h, nr, grund) != 0) {
                m->fehler = name + ": " + grund;
                return;
            }
            n_chunks = U.anzahl(h, nr);
            bool gross = false;
            if (!uebergross_pruefen(h, nr, n_chunks, n, e.archiv + ": " + e.mitglied, gross, grund, &m->defekt)) {
                m->fehler = name + ": " + grund;
                return;
            }
            if (gross) {   // ein Chunk über STUECK: ganzer Tensor über den Rückfallpuffer, Größe oben gedeckt; teile bleibt leer
                m->puffer.resize(std::max<size_t>(m->puffer.size(), n));
                if (m->leser_haupt.lesen(e.archiv, e.mitglied, m->puffer.data(), n, grund) != 0) {
                    m->fehler = name + ": " + grund;
                    return;
                }
                lese = jetzt_s() - t0;
                L.tensor_set(t, m->puffer.data(), 0, n);
            } else {
            summe.beginnen(h, nr);
            uint64_t von = 0, groesse = 0;
            int64_t c0 = 0;
            for (int64_t c = 0; c < n_chunks; ++c) {
                const int64_t g = U.groesse(h, nr, c);
                if (g <= 0 || uint64_t(g) > Modell::STUECK) {
                    m->fehler = name + ": Chunk " + std::to_string(c) + " mit Größe " + std::to_string(g);
                    return;
                }
                if (groesse + uint64_t(g) > Modell::STUECK) {
                    teile.push_back({von, von + groesse, 0, 0, c0, c});
                    von += groesse;
                    groesse = 0;
                    c0 = c;
                }
                groesse += uint64_t(g);
            }
            teile.push_back({von, von + groesse, 0, 0, c0, n_chunks});
            if (von + groesse != n) {
                m->defekt = true;
                m->fehler = name + ": Chunks ergeben " + std::to_string(von + groesse) + " Bytes, ggml erwartet " + std::to_string(n);
                return;
            }
            }   // Ende Chunkweg (nicht gross)
        }
        auto teil_lesen = [&](const Teil & tl, uint8_t * ziel, std::string & g) -> bool {
            if (e.art == 'E') return experten_lesen(m, e, tl.j0, tl.j1, ziel, g);
            return chunks_verteilt_lesen(m->faeden, h, nr, tl.c0, tl.c1, ziel, tl.bis - tl.von, e.archiv + ": " + e.mitglied, g, &m->defekt);
        };
        // Doppelpuffer: Teil i+1 wird gelesen, während Teil i hochgeladen wird (leer: Rückfall oben schon gesetzt)
        if (!teile.empty()) {
        std::string g0;
        double tl0 = jetzt_s();
        if (!teil_lesen(teile[0], m->stueck[0], g0)) {
            m->fehler = name + ": " + g0;
            return;
        }
        lese += jetzt_s() - tl0;
        for (size_t i = 0; i < teile.size(); ++i) {
            std::string gn;
            bool ok_n = true;
            double dn = 0;
            std::thread vorlesen;
            if (i + 1 < teile.size()) {
                vorlesen = std::thread([&, i]() {
                    double a = jetzt_s();
                    ok_n = teil_lesen(teile[i + 1], m->stueck[(i + 1) & 1], gn);
                    dn = jetzt_s() - a;
                });
            }
            std::thread summieren;
            if (summe.stand) summieren = std::thread([&, i]() { summe.weiter(m->stueck[i & 1], teile[i].bis - teile[i].von); });
            L.tensor_set(t, m->stueck[i & 1], teile[i].von, teile[i].bis - teile[i].von);
            if (vorlesen.joinable()) vorlesen.join();
            if (summieren.joinable()) summieren.join();
            lese += dn;
            if (!ok_n) {
                m->fehler = name + ": " + gn;
                return;
            }
        }
        if (!summe.enden()) {
            m->defekt = true;
            m->fehler = name + ": " + e.archiv + ": " + e.mitglied + " beschädigt (SHA-256 des Mitglieds stimmt nicht)";
            return;
        }
        }
        m->bytes_stueckweise += n;
    }
    double t1 = t0 + lese;
    if (e.art == 'T') {
        m->lese_t_s += lese;
        m->bytes_t += n;
    } else {
        m->lese_e_s += lese;
        m->bytes_e += n;
    }
    m->lese_s += lese;
    m->setz_s += jetzt_s() - t1;
    m->bytes += n;
    m->tensoren++;
    m->gesetzt.push_back(name);
}

static bool umformung_lesen(const std::string & text, Umformung & u, std::string & grund);

// Fassung 18, Planzeile V: `V name bytes_quelle umformung k (archiv mitglied bytes)*k` -- Teile summieren sich zur BF16-Quelle
static bool v_zeile_lesen(const std::vector<std::string> & f, Eintrag & e, std::string & grund) {
    if (f.size() < 5) {
        grund = "Zeile V zu kurz";
        return false;
    }
    const uint64_t k = std::stoull(f[4]);
    if (k < 1 || f.size() != 5 + 3 * k) {
        grund = "Zeile V: " + std::to_string(k) + " Teile, " + std::to_string(f.size()) + " Felder";
        return false;
    }
    e.art = 'V';
    e.bytes = std::stoull(f[2]);
    if (!umformung_lesen(f[3], e.um, grund))
        return false;
    uint64_t summe = 0;
    for (size_t i = 5; i + 2 < f.size(); i += 3) {
        e.teile.push_back({f[i], f[i + 1], std::stoull(f[i + 2])});
        summe += e.teile.back().bytes;
    }
    if (summe != e.bytes || e.bytes % 2) {
        grund = "Teile ergeben " + std::to_string(summe) + " statt " + std::to_string(e.bytes) + " Bytes der BF16-Quelle";
        return false;
    }
    return true;
}

static bool plan_lesen(const char * text, std::unordered_map<std::string, Eintrag> & plan, std::string & grund) {
    std::istringstream ein(text);
    std::string zeile;
    int nr = 0;
    while (std::getline(ein, zeile)) {
        ++nr;
        if (!zeile.empty() && zeile.back() == '\r') zeile.pop_back();
        if (zeile.empty()) continue;
        std::vector<std::string> f;
        size_t a = 0;
        for (size_t b; (b = zeile.find('\t', a)) != std::string::npos; a = b + 1) f.push_back(zeile.substr(a, b - a));
        f.push_back(zeile.substr(a));
        Eintrag e;
        if (f[0] == "T" && f.size() == 5) {
            e.art = 'T';
            e.archiv = f[2];
            e.mitglied = f[3];
            e.bytes = std::stoull(f[4]);
        } else if (f[0] == "U" && f.size() == 6) {
            e.art = 'U';
            e.archiv = f[2];
            e.mitglied = f[3];
            e.bytes = std::stoull(f[4]);   // Bytes der Quelle (BF16)
            std::string g;
            if (!umformung_lesen(f[5], e.um, g)) {
                grund = "Plan Zeile " + std::to_string(nr) + " (" + f[1] + "): " + g;
                return false;
            }
        } else if (f[0] == "V") {
            std::string g;
            if (!v_zeile_lesen(f, e, g)) {
                grund = "Plan Zeile " + std::to_string(nr) + " (" + (f.size() > 1 ? f[1] : std::string()) + "): " + g;
                return false;
            }
        } else if (f[0] == "S" && f.size() >= 4 && f.size() == 4 + 3 * std::stoull(f[3]) && std::stoull(f[3]) >= 1) {
            e.art = 'S';
            e.bytes = std::stoull(f[2]);
            uint64_t summe = 0;
            for (size_t i = 4; i + 2 < f.size(); i += 3) {
                e.teile.push_back({f[i], f[i + 1], std::stoull(f[i + 2])});
                summe += e.teile.back().bytes;
            }
            if (summe != e.bytes) {
                grund = "Plan Zeile " + std::to_string(nr) + " (" + f[1] + "): Teile ergeben " + std::to_string(summe) + " statt " +
                        std::to_string(e.bytes) + " Bytes";
                return false;
            }
        } else if (f[0] == "E" && f.size() == 6) {
            e.art = 'E';
            e.archiv = f[2];
            e.rolle = f[3];
            e.n = std::stoi(f[4]);
            e.bytes = std::stoull(f[5]);
        } else {
            grund = "Plan Zeile " + std::to_string(nr) + " ungültig";
            return false;
        }
        if (!plan.emplace(f[1], e).second) {
            grund = "Plan: Tensor " + f[1] + " doppelt";
            return false;
        }
    }
    return true;
}

struct Kontext {
    Modell * modell = nullptr;
    llama_context * ctx = nullptr;
    int n_vocab = 0;
    int n_batch = 0;   // Fassung 9: längere Prompts in Stücken dieser Größe (llama_decode lehnt n_tokens > n_batch ab)
    uint64_t moe_cache_bytes = 0;   // Fassung 10: Größe des Expertencaches dieses Kontexts (0 = ohne)
    int promptweg = 0;   // Prompts mit 2 bis promptweg-1 Token ohne Expertencache (u7g_promptweg_setzen), 0 = aus
    std::vector<llama_token> ids;   // Token im Speicher des Kontexts, in Reihenfolge (u7g_prefill*, u7g_schritt); leer = unbekannt
    int wieder = 0;                 // u7g_prefill_wieder: aus dem Speicher übernommene Token des letzten Prompts
    int wieder_grund = 0;           // 0 übernommen oder nichts gemeinsam, 1 seq_rm abgelehnt (rekurrent), 2 SWA-Fenster fehlt, 3 ohne Funktionen,
                                    // 4 gemeinsamer Anfang kürzer als ein Teilschritt (nach dem Abrunden auf die Teilschrittgrenze)
    int n_ubatch = 0;               // Teilschritt des Kontexts (cp.n_ubatch)
    int prefill_n = 0;              // Länge des letzten Prompts (u7g_prefill*): bis dahin in Teilschritten ab 0 gerechnet, dahinter Einzelschritte
    // Routing-Spur (ab Fassung 6, u7g_spur_setzen vor dem Kontext): je MoE-Schicht und Rechenschritt die gewählten Experten
    // (Tensor ffn_moe_topk-<s> über cb_eval, llama.cpp ruft ihn je Knoten). Satz: [schicht, n_token, n_used, ids n_token*n_used]
    std::vector<int32_t> spur;
    std::vector<unsigned char> spur_puffer;
    // Zeitmessung (Fassung 14, u7g_zeit_setzen vor dem Kontext): je Abschnitt des Schedulers (ein Knoten bzw. bis zum nächsten
    // Grenzknoten) die Zeit vom ersten Nachfragen bis zum Rückruf nach dem Synchronisieren; vor_ns = Lücke seit dem vorigen Abschnitt
    // (bzw. dem Beginn von llama_decode: Graphbau, Eingaben); ein Satz "<nach>" je llama_decode für den Rest bis zu dessen Ende.
    int zeit_modus = 0;
    std::vector<std::string> zeit_grenzen;
    bool seg_offen = false;
    int32_t seg_n = 0;
    std::chrono::steady_clock::time_point seg_start, letztes_ende;
    std::vector<struct ZeitSatz> zeit;
    int64_t rueckrufe = 0;
};

// Satz der Zeitmessung, 160 Byte (Python: ggml.ZEIT_SATZ)
struct ZeitSatz {
    int64_t ns;
    int64_t vor_ns;
    int32_t op;          // ggml_op des letzten Knotens im Abschnitt; -2 = "<nach>"
    int32_t n_knoten;    // Knoten im Abschnitt
    int32_t typ0;        // ggml_type von src[0] (-1 ohne)
    int32_t frei;
    uint64_t bytes_src0;
    uint64_t bytes_dst;
    int64_t ne_src0[4];
    int64_t ids_n;       // MUL_MAT_ID: Zahl der gewählten Experten (ne0*ne1 von src[2]), sonst 0
    char name[48];
    char op_desc[24];
};
static_assert(sizeof(ZeitSatz) == 160, "ZeitSatz 160 Byte");

static std::atomic<int> g_spur_an{0};
static std::atomic<int> g_zeit_modus{0};
static std::mutex g_zeit_sperre;
static std::string g_zeit_grenzen;

// cb_eval: ask -> nur ffn_moe_topk-* anfordern; sonst die Experten-IDs (int32, Zeilen evtl. mit Abstand nb[1]) anhängen
static bool spur_cb(struct ggml_tensor * t, bool ask, void * nutzer) {
    if (std::strncmp(t->name, "ffn_moe_topk-", 13) != 0) return !ask ? true : false;
    if (ask) return true;
    auto * k = static_cast<Kontext *>(nutzer);
    if (t->type != GGML_TYPE_I32) return true;
    const int schicht = std::atoi(t->name + 13);
    const int64_t n_used = t->ne[0], n_tok = t->ne[1];
    const size_t nb = L.nbytes(t);
    k->spur_puffer.resize(nb);
    L.tensor_get(t, k->spur_puffer.data(), 0, nb);
    k->spur.push_back(schicht);
    k->spur.push_back(int32_t(n_tok));
    k->spur.push_back(int32_t(n_used));
    for (int64_t r = 0; r < n_tok; ++r) {
        const auto * z = reinterpret_cast<const int32_t *>(k->spur_puffer.data() + size_t(r) * t->nb[1]);
        for (int64_t e = 0; e < n_used; ++e) k->spur.push_back(z[e]);
    }
    return true;
}

// cb_eval der Zeitmessung (und der Spur): ask -> Abschnitt öffnen, Knoten anfordern (Modus 1 alle, Modus 2 Grenzknoten, Spur topk);
// sonst Satz schreiben und die Spur bedienen
static bool zeit_spur_cb(struct ggml_tensor * t, bool ask, void * nutzer) {
    auto * k = static_cast<Kontext *>(nutzer);
    const bool spur_knoten = g_spur_an && std::strncmp(t->name, "ffn_moe_topk-", 13) == 0;
    if (ask) {
        if (k->zeit_modus > 0) {
            if (!k->seg_offen) {
                k->seg_offen = true;
                k->seg_n = 0;
                k->seg_start = std::chrono::steady_clock::now();
            }
            ++k->seg_n;
        }
        bool need = spur_knoten;
        if (k->zeit_modus == 1) {
            need = true;
        } else if (k->zeit_modus == 2) {
            for (const auto & g : k->zeit_grenzen) {
                if (std::strncmp(t->name, g.c_str(), g.size()) == 0) need = true;
            }
        }
        return need;
    }
    ++k->rueckrufe;
    if (k->zeit_modus > 0 && k->seg_offen) {
        const auto jetzt = std::chrono::steady_clock::now();
        ZeitSatz z{};
        z.ns = std::chrono::duration_cast<std::chrono::nanoseconds>(jetzt - k->seg_start).count();
        z.vor_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(k->seg_start - k->letztes_ende).count();
        z.op = int32_t(t->op);
        z.n_knoten = k->seg_n;
        z.typ0 = t->src[0] ? int32_t(t->src[0]->type) : -1;
        z.bytes_src0 = t->src[0] ? uint64_t(L.nbytes(t->src[0])) : 0;
        z.bytes_dst = uint64_t(L.nbytes(t));
        for (int i = 0; i < 4; ++i) z.ne_src0[i] = t->src[0] ? t->src[0]->ne[i] : 0;
        z.ids_n = (t->op == GGML_OP_MUL_MAT_ID && t->src[2]) ? t->src[2]->ne[0] * t->src[2]->ne[1] : 0;
        std::snprintf(z.name, sizeof(z.name), "%.*s", int(sizeof(z.name) - 1), t->name);
        std::snprintf(z.op_desc, sizeof(z.op_desc), "%s", L.op_desc ? L.op_desc(t) : "?");
        k->zeit.push_back(z);
        k->seg_offen = false;
        k->letztes_ende = std::chrono::steady_clock::now();
    }
    if (spur_knoten) return spur_cb(t, false, nutzer);
    return true;
}

static int argmax(const float * z, int n) {
    int best = 0;
    float bw = z[0];
    for (int i = 1; i < n; ++i) {
        if (z[i] > bw) {
            bw = z[i];
            best = i;
        }
    }
    return best;
}

static void u7g_modell_freigeben_intern(Modell * m) {
    if (!m) return;
    if (m->modell) L.model_free(m->modell);
    if (m->kopf) L.gguf_free_fn(m->kopf);
    delete m;
}

// --- Schnittstelle ----------------------------------------------------------------------------------------------------------------
U7G_EXPORT const char * u7g_fehler() {
    std::lock_guard<std::mutex> l(g_sperre);
    return g_fehler.c_str();
}

U7G_EXPORT int u7g_fassung() { return 19; }

// 23.12.2026: Prüfung der Ladewege für Chunks über einem Stück, für Tests mit kleinem `stueck` (die Ladewege nutzen Modell::STUECK).
// Rückgabe 1: ein Chunk über `stueck`, Größe durch gespeicherte Bytes gedeckt (Rückfallpuffer zulässig); 0: kein solcher Chunk;
// -1: abgelehnt (Grund in u7g_fehler); -2: Bibliothek nicht geöffnet oder Mitglied nicht lesbar. Legt keinen Datenpuffer an.
U7G_EXPORT int u7g_uebergross_pruefen(const char * archiv, const char * mitglied, uint64_t soll, uint64_t stueck) {
    if (!U.bib || !U.oeffnen || !U.datei || !U.anzahl || !U.groesse || !archiv || !mitglied) {
        fehler_setzen("u7g_uebergross_pruefen: Bibliothek nicht geöffnet");
        return -2;
    }
    const int64_t h = U.oeffnen(archiv, std::strlen(archiv), ~uint64_t(0));
    if (h <= 0) {
        fehler_setzen(std::string(archiv) + ": nicht lesbar (" + std::to_string(h) + ")");
        return -2;
    }
    const int64_t nr = U.datei(h, mitglied, std::strlen(mitglied));
    int rc = -2;
    if (nr >= 0) {
        bool gross = false;
        std::atomic<bool> defekt{false};
        std::string grund;
        rc = uebergross_pruefen(h, nr, U.anzahl(h, nr), soll, std::string(archiv) + ": " + mitglied, gross, grund, &defekt,
                                stueck ? stueck : Modell::STUECK) ? (gross ? 1 : 0) : -1;
        if (rc < 0) fehler_setzen(grund);
    } else {
        fehler_setzen(std::string(mitglied) + ": nicht im Archiv");
    }
    U.schliessen(h);
    return rc;
}

// Gegenprobe der Umformung (Fassung 15): dieselbe Funktion wie beim Laden; 0 = gut, -1 Umformung ungültig, -2 Größen
U7G_EXPORT int u7g_umformen(const char * umformung, int64_t zeile, const uint8_t * quelle, uint64_t quelle_bytes, uint8_t * ziel,
                            uint64_t ziel_bytes) {
    Umformung u;
    std::string grund;
    if (!umformung_lesen(umformung ? umformung : "", u, grund)) {
        fehler_setzen(grund);
        return -1;
    }
    if (!umformen(u, zeile, quelle, quelle_bytes, ziel, ziel_bytes, grund)) {
        fehler_setzen(grund);
        return -2;
    }
    return 0;
}

// Zeitmessung für die folgenden Kontexte (Fassung 14): modus 0 aus (Vorgabe, kein Rückruf), 1 je Knoten, 2 nur an Grenzknoten
// (grenzen: Namensanfänge durch Komma). Wie die Spur teilt sie den Graphen (Synchronisieren je Abschnitt) -- nur für Messläufe.
U7G_EXPORT void u7g_zeit_setzen(int modus, const char * grenzen) {
    std::lock_guard<std::mutex> l(g_zeit_sperre);
    g_zeit_modus = (modus == 1 || modus == 2) ? modus : 0;
    g_zeit_grenzen = grenzen ? grenzen : "";
}

// Routing-Spur für die folgenden Kontexte an/aus (Fassung 6). Kostet Tempo (cb_eval teilt den Graphen, keine CUDA-Graphen) --
// nur für Spurläufe ( gchunk-Beam-Kurve), nie für Tempomessungen.
U7G_EXPORT void u7g_spur_setzen(int an) { g_spur_an = an ? 1 : 0; }

U7G_EXPORT void u7g_protokoll(int stufe) { g_protokoll = stufe; }

// Ladezeiten des Modells: lese_t_s, lese_e_s, bytes_t, bytes_e, lese_s, setz_s (n Werte, höchstens 6); Rückgabe Anzahl
U7G_EXPORT int u7g_ladezeiten(int64_t modell, double * aus, int n) {
    auto * m = reinterpret_cast<Modell *>(modell);
    // Fassung 8 (P1): dazu Bytes direkt in Host-Puffer gelesen und Bytes stückweise über die gepinnten Stücke zur Karte
    // Fassung 9 (P2): dazu Bytes im Datei-Abbild
    // Fassung 15: dazu Bytes umgeformter Tensoren (Planzeile U)
    // Fassung 16: dazu Bytes der Planzeilen S, Teil für Teil kopiert, und Zahl der S-Tensoren als Teilansicht
    const double w[12] = {m->lese_t_s, m->lese_e_s, double(m->bytes_t), double(m->bytes_e), m->lese_s, m->setz_s,
                          double(m->bytes_direkt), double(m->bytes_stueckweise), double(m->bytes_abbild), double(m->bytes_umgeformt),
                          double(m->bytes_teile), double(m->tensoren_teilansicht)};
    const int k = std::min(n, 12);
    for (int i = 0; i < k; ++i) aus[i] = w[i];
    return k;
}

// CPU-Backends ohne torch (23.12.2026): ggml_backend_load_all_from_path lädt ggml-cpu-*.dll mit LoadLibraryW; Windows sucht deren
// Abhängigkeiten (OpenMP libiomp5md.dll) dann nicht im Ordner der DLL, sondern neben dem Programm und im PATH. Ohne torch, das eine
// eigene libiomp5md mitbringt, fiel so das CPU-Backend aus ("no CPU backend found", llama_model_init_from_user -4). Der Host lädt die
// CPU-Backends des Ordners vorher selbst mit LOAD_WITH_ALTERED_SEARCH_PATH (Abhängigkeiten aus demselben Ordner, kein fest
// einkompilierter Pfad); load_all_from_path findet sie danach schon geladen. Unter Linux löst dlopen über RUNPATH ($ORIGIN) auf.
static int g_cpu_vorgeladen = 0;
static void cpu_backends_vorladen(const std::string & o) {
#ifdef _WIN32
    WIN32_FIND_DATAW f;
    HANDLE h = FindFirstFileW(breit(o + TRENNER + "ggml-cpu*.dll").c_str(), &f);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        const std::wstring pfad = breit(o + TRENNER) + f.cFileName;
        if (LoadLibraryExW(pfad.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH)) ++g_cpu_vorgeladen;   // bleibt für den Prozess geladen
    } while (FindNextFileW(h, &f));
    FindClose(h);
#else
    (void) o;
#endif
}

// Zahl der vom Host vorgeladenen CPU-Backends (ab 23.12.2026, Abfrage über das Symbol selbst, keine neue Fassungsnummer); -1 vor u7g_oeffnen
U7G_EXPORT int u7g_cpu_vorgeladen() { return g_offen ? g_cpu_vorgeladen : -1; }

U7G_EXPORT int u7g_oeffnen(const char * llama_ordner, const char * udisco_bibliothek) {
    std::lock_guard<std::mutex> l(g_sperre);
    if (g_offen) return 0;
    const std::string o = llama_ordner ? llama_ordner : "";
#ifdef _WIN32
    const char * namen[3] = {"llama.dll", "ggml.dll", "ggml-base.dll"};
#else
    const char * namen[3] = {"libllama.so", "libggml.so", "libggml-base.so"};
#endif
    for (int i = 2; i >= 0; --i) {   // erst ggml-base, dann ggml, dann llama (Abhängigkeiten aus demselben Ordner)
        L.bibs[i] = bib_laden(o + TRENNER + namen[i]);
        if (!L.bibs[i]) {
            g_fehler = o + TRENNER + namen[i] + " nicht ladbar";
            return -1;
        }
    }
#define HOLE(feld, name)                                                    \
    L.feld = reinterpret_cast<decltype(L.feld)>(L.sym(name));               \
    if (!L.feld) {                                                          \
        g_fehler = std::string("Funktion ") + name + " fehlt in llama/ggml"; \
        return -2;                                                          \
    }
    HOLE(backend_init, "llama_backend_init")
    HOLE(model_default_params, "llama_model_default_params")
    HOLE(context_default_params, "llama_context_default_params")
    HOLE(model_init_from_user, "llama_model_init_from_user")
    HOLE(model_free, "llama_model_free")
    HOLE(model_load_from_file, "llama_model_load_from_file")
    HOLE(init_from_model, "llama_init_from_model")
    HOLE(free_ctx, "llama_free")
    HOLE(model_get_vocab, "llama_model_get_vocab")
    HOLE(vocab_n_tokens, "llama_vocab_n_tokens")
    HOLE(batch_get_one, "llama_batch_get_one")
    HOLE(decode, "llama_decode")
    HOLE(get_logits_ith, "llama_get_logits_ith")
    HOLE(get_memory, "llama_get_memory")
    HOLE(memory_clear, "llama_memory_clear")
    HOLE(model_n_layer, "llama_model_n_layer")
    HOLE(log_set, "llama_log_set")
    HOLE(gguf_from_buffer, "gguf_init_from_buffer")
    HOLE(gguf_free_fn, "gguf_free")
    HOLE(nbytes, "ggml_nbytes")
    HOLE(tensor_set, "ggml_backend_tensor_set")
    HOLE(buffer_is_host, "ggml_backend_buffer_is_host")
    HOLE(buffer_get_type, "ggml_backend_buffer_get_type")
    HOLE(buft_get_device, "ggml_backend_buft_get_device")
    HOLE(dev_host_buffer_type, "ggml_backend_dev_host_buffer_type")
    HOLE(buft_alloc_buffer, "ggml_backend_buft_alloc_buffer")
    HOLE(buffer_get_base, "ggml_backend_buffer_get_base")
    HOLE(buffer_free, "ggml_backend_buffer_free")
    HOLE(tensor_get, "ggml_backend_tensor_get")
    HOLE(load_all_from_path, "ggml_backend_load_all_from_path")
    HOLE(dev_by_type, "ggml_backend_dev_by_type")
    HOLE(dev_buffer_type, "ggml_backend_dev_buffer_type")
    HOLE(dev_count, "ggml_backend_dev_count")
    HOLE(dev_get, "ggml_backend_dev_get")
    HOLE(dev_memory, "ggml_backend_dev_memory")
    HOLE(dev_type, "ggml_backend_dev_type")
#undef HOLE
    L.dev_get_props = reinterpret_cast<decltype(L.dev_get_props)>(L.sym("ggml_backend_dev_get_props"));   // fehlt sie: keine Kennung
    L.dev_init = reinterpret_cast<decltype(L.dev_init)>(L.sym("ggml_backend_dev_init"));
    L.backend_free = reinterpret_cast<decltype(L.backend_free)>(L.sym("ggml_backend_free"));
    L.synchronize = reinterpret_cast<decltype(L.synchronize)>(L.sym("ggml_backend_synchronize"));
    L.alloc_ctx_tensors = reinterpret_cast<decltype(L.alloc_ctx_tensors)>(L.sym("ggml_backend_alloc_ctx_tensors"));
    L.tensor_copy = reinterpret_cast<decltype(L.tensor_copy)>(L.sym("ggml_backend_tensor_copy"));
    L.g_init = reinterpret_cast<decltype(L.g_init)>(L.sym("ggml_init"));
    L.g_free = reinterpret_cast<decltype(L.g_free)>(L.sym("ggml_free"));
    L.new_tensor_1d = reinterpret_cast<decltype(L.new_tensor_1d)>(L.sym("ggml_new_tensor_1d"));
    L.set_user_ptr_cb = reinterpret_cast<decltype(L.set_user_ptr_cb)>(L.sym("llama_model_set_user_ptr_cb"));   // ohne Patch: nullptr
    L.cpu_buffer_from_ptr = reinterpret_cast<decltype(L.cpu_buffer_from_ptr)>(L.sym("ggml_backend_cpu_buffer_from_ptr"));
    L.moe_cache_get_stats = reinterpret_cast<decltype(L.moe_cache_get_stats)>(L.sym("llama_moe_cache_get_stats"));   // ohne Patch 6: nullptr
    L.set_moe_bypass = reinterpret_cast<decltype(L.set_moe_bypass)>(L.sym("llama_set_moe_bypass"));   // ohne Patch: nullptr
    L.moe_cache_get_reader_stats = reinterpret_cast<decltype(L.moe_cache_get_reader_stats)>(L.sym("llama_moe_cache_get_reader_stats"));   // ohne Patch 9: nullptr
    L.op_desc = reinterpret_cast<decltype(L.op_desc)>(L.sym("ggml_op_desc"));   // Fassung 14, Zeitmessung
    L.dev_backend_reg = reinterpret_cast<decltype(L.dev_backend_reg)>(L.sym("ggml_backend_dev_backend_reg"));
    L.add_user_mapping = reinterpret_cast<decltype(L.add_user_mapping)>(L.sym("llama_model_add_user_mapping"));   // ohne Patch 8: nullptr
    L.reg_get_proc_address = reinterpret_cast<decltype(L.reg_get_proc_address)>(L.sym("ggml_backend_reg_get_proc_address"));
    U.bib = bib_laden(udisco_bibliothek ? udisco_bibliothek : "");
    if (!U.bib) {
        g_fehler = std::string("UDiSCo-Bibliothek nicht ladbar: ") + (udisco_bibliothek ? udisco_bibliothek : "");
        return -3;
    }
    U.oeffnen = reinterpret_cast<decltype(U.oeffnen)>(bib_sym_udisco(U.bib, "uds7_chunks_datei_oeffnen"));
    U.datei = reinterpret_cast<decltype(U.datei)>(bib_sym_udisco(U.bib, "uds7_chunks_datei"));
    U.mitglied_lesen = reinterpret_cast<decltype(U.mitglied_lesen)>(bib_sym_udisco(U.bib, "uds7_chunks_mitglied_lesen"));
    U.schliessen = reinterpret_cast<decltype(U.schliessen)>(bib_sym_udisco(U.bib, "uds7_chunks_schliessen"));
    U.anzahl = reinterpret_cast<decltype(U.anzahl)>(bib_sym_udisco(U.bib, "uds7_chunks_anzahl"));
    U.groesse = reinterpret_cast<decltype(U.groesse)>(bib_sym_udisco(U.bib, "uds7_chunks_groesse"));
    U.chunk_lesen = reinterpret_cast<decltype(U.chunk_lesen)>(bib_sym_udisco(U.bib, "uds7_chunks_lesen"));
    U.gespeichert_info = reinterpret_cast<decltype(U.gespeichert_info)>(bib_sym_udisco(U.bib, "uds7_chunks_gespeichert_info"));
    U.mitglied_sha256 = reinterpret_cast<decltype(U.mitglied_sha256)>(bib_sym_udisco(U.bib, "uds7_chunks_mitglied_sha256"));
    U.sha256_hex = reinterpret_cast<decltype(U.sha256_hex)>(bib_sym_udisco(U.bib, "uds7_sha256_hex"));
    U.sha256_neu = reinterpret_cast<decltype(U.sha256_neu)>(bib_sym_udisco(U.bib, "uds7_sha256_neu"));
    U.sha256_weiter = reinterpret_cast<decltype(U.sha256_weiter)>(bib_sym_udisco(U.bib, "uds7_sha256_weiter"));
    U.sha256_ende = reinterpret_cast<decltype(U.sha256_ende)>(bib_sym_udisco(U.bib, "uds7_sha256_ende"));
    U.roh_bereich = reinterpret_cast<decltype(U.roh_bereich)>(bib_sym_udisco(U.bib, "uds7_chunks_roh_bereich"));
    if (!U.oeffnen || !U.datei || !U.mitglied_lesen || !U.schliessen) {
        g_fehler = "UDiSCo-Bibliothek ohne chunkweisen Leser (udisco_uds7_chunks_* bzw. zenith_uds7_chunks_*)";
        return -3;
    }
    L.memory_seq_rm = reinterpret_cast<decltype(L.memory_seq_rm)>(L.sym("llama_memory_seq_rm"));
    L.memory_seq_pos_min = reinterpret_cast<decltype(L.memory_seq_pos_min)>(L.sym("llama_memory_seq_pos_min"));
    L.model_n_swa = reinterpret_cast<decltype(L.model_n_swa)>(L.sym("llama_model_n_swa"));
    L.log_set(protokoll, nullptr);
    cpu_backends_vorladen(o);
    L.load_all_from_path(o.c_str());
    L.backend_init();
    g_offen = true;
    return 0;
}

// GPU-Gerät Nummer i (Reihenfolge wie ggml, nur Typ GPU), nullptr wenn es fehlt
static ggml_backend_dev_t karte_geraet(int i) {
    int k = 0;
    for (size_t j = 0; j < L.dev_count(); ++j) {
        ggml_backend_dev_t d = L.dev_get(j);
        if (L.dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        if (k++ == i) return d;
    }
    return nullptr;
}

// Expertencache der Karte für die folgenden Kontexte (ab Fassung 10; llama_context_params.moe_cache_size, upstream llama_moe_cache):
// mib > 0 feste Größe, mib < 0 Vorgabe nach freiem Kartenspeicher (frei beim Anlegen des Kontexts minus reserve_mib für K/V,
// Rechenpuffer und MTP-Kontext; scheitert das Anlegen, je 1024 MiB weniger, höchstens viermal), 0 = aus.
// Gecacht werden nur Schichten, deren Experten alle im Host-Speicher liegen (n_cpu_moe); Fehlgriffe lädt die Karte nach, außer mit
// einem CPU-Anteil (u7g_moe_cache_cpu_anteil_setzen). Mit Routing-Spur (cb_eval) sucht der Cache auf dem Host statt im Graphen.
static std::atomic<int64_t> g_moe_cache_mib{0};
// CPU-Anteil der Fehlgriffe (llama_context_params.moe_cache_cpu_share, upstream llama_moe_cache, [EXPERIMENTAL]) für die folgenden
// Kontexte mit Expertencache: 0 = jeder Fehlgriff wird hochgeladen (wie bis Fassung 19), 1 = sobald der Cache voll ist, rechnet die
// CPU alle Fehlgriffe aus den Host-Experten, die Karte gleichzeitig die Treffer (kein Bustransport); dazwischen der Anteil im Mittel.
// Mit Anteil > 0 sucht der Cache auf dem Host (eine Synchronisation je Schicht), nicht im Graphen. Abfrage über das Symbol selbst
// (keine neue Fassungsnummer, Kern-); Werte außerhalb [0, 1] werden begrenzt, NaN gilt als 0.
static std::atomic<float> g_moe_cache_cpu_anteil{0.0f};
U7G_EXPORT void u7g_moe_cache_cpu_anteil_setzen(float anteil) {
    g_moe_cache_cpu_anteil = anteil > 0.0f ? (anteil < 1.0f ? anteil : 1.0f) : 0.0f;
}
U7G_EXPORT float u7g_moe_cache_cpu_anteil() { return g_moe_cache_cpu_anteil.load(); }
// Teilschritt des Prefills (llama_context_params.n_ubatch): mit Experten im RAM und op_offload trägt ggml-cuda die Experten einer
// Schicht je Teilschritt über den Bus; ein größerer Teilschritt teilt diese Fracht auf mehr Token. Das Erzeugen (<= 32 Token je
// Schritt) liest dabei weiter aus dem Expertencache. 0 = Vorgabe min(n_batch, 512); Abfrage über das Symbol (Kern-).
static std::atomic<int> g_ubatch{0};
U7G_EXPORT void u7g_ubatch_setzen(int n) { g_ubatch = n > 0 ? n : 0; }
U7G_EXPORT int u7g_ubatch() { return g_ubatch.load(); }

// Weg je Prompt-Länge (vor dem Kontext): Prompts mit 2 bis n-1 Token ohne Expertencache und op_offload; 0 = aus.
// Anlass 22.12.2026: im Cache-Weg kam der Prefill kurzer Prompts auf 100-130 statt rund 400 Token/s der Vorgabe
static std::atomic<int> g_promptweg{0};
U7G_EXPORT void u7g_promptweg_setzen(int n) { g_promptweg = n > 0 ? n : 0; }
U7G_EXPORT int u7g_promptweg() { return g_promptweg.load(); }
// Auslagerung von Operationen mit Gewichten im RAM auf die Karte (llama_context_params.op_offload; ggml-cuda ab Stapel 32, Umgebung
// GGML_OP_OFFLOAD_MIN_BATCH) für die folgenden Kontexte: -1 Vorgabe von llama.cpp (an), 0 aus, 1 an (Fassung 18). Gemessen 12.12.2026,
// Qwen3.6-35B-A3B BF16, Experten im RAM, Karte 1 (PCIe Gen4 x4): Prefill 31 Token 63,7 Token/s, 32 Token 14,0 (Experten über den Bus)
static std::atomic<int> g_op_offload{-1};
U7G_EXPORT void u7g_op_offload_setzen(int an) { g_op_offload = an < 0 ? -1 : (an ? 1 : 0); }
// 23.12.2026 (Messung Karte 1): llama_context_default_params setzt swa_full = true, llama-server (common.h) und damit Ollama false;
// Gemma4-12B lag mit vollem SWA-Cache bei 11,1 GB statt 9,0 GB (Ollama) und dekodierte 43,5 statt 49,8 Token/s
static std::atomic<int> g_swa_full{-1};
U7G_EXPORT void u7g_swa_full_setzen(int n) { g_swa_full = n < 0 ? -1 : (n ? 1 : 0); }
U7G_EXPORT int u7g_swa_full() { return g_swa_full.load(); }
static std::atomic<int64_t> g_moe_cache_reserve_mib{2048};
U7G_EXPORT void u7g_moe_cache_setzen(int64_t mib, int64_t reserve_mib) {
    g_moe_cache_mib = mib;
    g_moe_cache_reserve_mib = reserve_mib >= 0 ? reserve_mib : 2048;
}

// Schichtteilung (ab Fassung 17): n_gpu_layers der folgenden u7g_modell_laden*/u7g_modell_laden_datei; < 0 = alle Schichten auf die
// haupt_karte (Vorgabe, wie bis Fassung 16). llama.cpp legt die letzten n (Ausgabeschicht mitgezählt) auf die Karte, den Rest auf die CPU.
static std::atomic<int> g_gpu_schichten{-1};
U7G_EXPORT void u7g_gpu_schichten_setzen(int n) { g_gpu_schichten = n < 0 ? -1 : n; }

// Verteilung auf mehrere Karten: GPU-Indizes (Reihenfolge wie u7g_karten) und Anteile der folgenden
// u7g_modell_laden*/u7g_modell_laden_datei. llama.cpp teilt schichtweise (LLAMA_SPLIT_MODE_LAYER) in der Reihenfolge der Liste; mit
// ganzen Schichtzahlen als Anteilen, deren Summe die Zahl der Kartenschichten (Ausgabeschicht mitgezählt) ist, bekommt jede Karte genau
// so viele. n <= 1 = aus, nur haupt_karte (Vorgabe). Rückgabe 0, sonst -1 (Grund in u7g_fehler, die bisherige Wahl bleibt).
// Abfrage über das Symbol selbst (keine neue Fassungsnummer, Kern-)
static std::mutex g_karten_sperre;
static std::vector<int> g_karten;
static std::vector<float> g_anteile;
U7G_EXPORT int u7g_karten_setzen(const int * karten, const float * anteile, int n) {
    if (n <= 1) {
        std::lock_guard<std::mutex> l(g_karten_sperre);
        g_karten.clear();
        g_anteile.clear();
        return 0;
    }
    if (!g_offen || !karten || !anteile || n > 16) {
        fehler_setzen("Verteilung: Host nicht offen, Liste fehlt oder mehr als 16 Karten");
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        if (!karte_geraet(karten[i]) || !(anteile[i] > 0.0f) || !std::isfinite(anteile[i]) ||
            std::find(karten, karten + i, karten[i]) != karten + i) {
            fehler_setzen("Verteilung: Karte " + std::to_string(karten[i]) + " fehlt, ist doppelt oder hat keinen Anteil über 0");
            return -1;
        }
    }
    std::lock_guard<std::mutex> l(g_karten_sperre);
    g_karten.assign(karten, karten + n);
    g_anteile.assign(anteile, anteile + n);
    return 0;
}

// Kartenwahl in die Modellparameter; geraete und teilung müssen bis nach dem Laden leben
struct Kartenwahl {
    std::vector<ggml_backend_dev_t> geraete;
    std::vector<float> teilung;
    void setzen(llama_model_params & mp, Modell * m, int haupt_karte) {
        {
            std::lock_guard<std::mutex> l(g_karten_sperre);
            m->karten = g_karten;
            m->anteile = g_anteile;
        }
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        mp.main_gpu = haupt_karte;
        if (m->karten.empty()) return;
        for (int k : m->karten) geraete.push_back(karte_geraet(k));
        geraete.push_back(nullptr);
        teilung.assign(128, 0.0f);   // llama.cpp liest llama_max_devices() Einträge
        std::copy(m->anteile.begin(), m->anteile.end(), teilung.begin());
        mp.devices = geraete.data();
        mp.tensor_split = teilung.data();
        mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
        mp.main_gpu = 0;             // Index in geraete
    }
};

// Speichertempo der n-ten GPU in GB/s, gemessen: Kopie auf der Karte (gelesene plus geschriebene Bytes), bester von fünf Läufen mit
// 256 MiB. Nur für den Vergleich der Karten untereinander. < 0 = nicht messbar (zu wenig Speicher, Symbole fehlen)
U7G_EXPORT double u7g_karte_tempo(int karte) {
    if (!g_offen || !L.dev_init || !L.backend_free || !L.synchronize || !L.alloc_ctx_tensors || !L.tensor_copy || !L.g_init || !L.g_free ||
        !L.new_tensor_1d) return -1.0;
    ggml_backend_dev_t d = karte_geraet(karte);
    ggml_backend_t b = d ? L.dev_init(d, nullptr) : nullptr;
    if (!b) return -1.0;
    constexpr int64_t N = int64_t(256) << 20;
    ggml_init_params ip = {/*mem_size*/ size_t(1) << 16, /*mem_buffer*/ nullptr, /*no_alloc*/ true};
    ggml_context * g = L.g_init(ip);
    double bestes = -1.0;
    if (g) {
        ggml_tensor * von = L.new_tensor_1d(g, GGML_TYPE_I8, N);
        ggml_tensor * nach = L.new_tensor_1d(g, GGML_TYPE_I8, N);
        if (ggml_backend_buffer_t p = L.alloc_ctx_tensors(g, b)) {
            for (int i = 0; i < 6; ++i) {   // der erste Lauf weckt die Karte und zählt nicht
                L.synchronize(b);
                const double t0 = jetzt_s();
                L.tensor_copy(von, nach);
                L.synchronize(b);
                const double s = jetzt_s() - t0;
                if (i && s > 0) bestes = std::max(bestes, 2.0 * double(N) / s / 1e9);
            }
            L.buffer_free(p);
        }
        L.g_free(g);
    }
    L.backend_free(b);
    return bestes;
}

// Belegung nach dem Laden: Gewichte je Karte (Reihenfolge wie u7g_karten), höchstens n Einträge; Rückgabe Anzahl der Karten
U7G_EXPORT int u7g_karten_belegung(int64_t modell, uint64_t * bytes, int * tensoren, int n) {
    auto * m = reinterpret_cast<Modell *>(modell);
    int k = 0;
    for (; k < n; ++k) {
        ggml_backend_dev_t d = karte_geraet(k);
        if (!d) break;
        const auto it = m->je_karte.find(d);
        bytes[k] = it == m->je_karte.end() ? 0 : it->second.first;
        tensoren[k] = it == m->je_karte.end() ? 0 : it->second.second;
    }
    return k;
}

// Freier und gesamter Speicher der GPU-Geräte (Reihenfolge wie ggml), höchstens n Einträge; Rückgabe Anzahl
U7G_EXPORT int u7g_karten(uint64_t * frei, uint64_t * gesamt, int n) {
    if (!g_offen) return -1;
    int k = 0;
    for (size_t i = 0; i < L.dev_count() && k < n; ++i) {
        ggml_backend_dev_t d = L.dev_get(i);
        if (L.dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        size_t f = 0, g = 0;
        L.dev_memory(d, &f, &g);
        frei[k] = f;
        gesamt[k] = g;
        ++k;
    }
    return k;
}

// Kennung der n-ten GPU (Reihenfolge wie u7g_karten): PCI-Bus-ID aus ggml_backend_dev_props.device_id ("0000:82:00.0"), damit der
// Lader Linkbreite und -generation dieser Karte nachsehen kann (Vorgabe des Expertencaches, Fassung 18). Rückgabe Länge der Kennung
// (ohne Nullbyte; puffer kann nullptr sein), 0 = unbekannt, -1 = Bibliothek nicht offen oder Index außerhalb
U7G_EXPORT int u7g_karte_kennung(int karte, char * puffer, int n) {
    if (!g_offen) return -1;
    int k = 0;
    for (size_t i = 0; i < L.dev_count(); ++i) {
        ggml_backend_dev_t d = L.dev_get(i);
        if (L.dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        if (k++ != karte) continue;
        if (!L.dev_get_props) return 0;
        ggml_backend_dev_props props{};
        L.dev_get_props(d, &props);
        if (!props.device_id) return 0;
        const std::string id(props.device_id);
        if (puffer && n > 0) {
            const size_t m = std::min(id.size(), size_t(n - 1));
            std::memcpy(puffer, id.data(), m);
            puffer[m] = 0;
        }
        return int(id.size());
    }
    return -1;
}

// n_cpu_moe: die Expertentensoren (ffn_*_exps) der ersten n Schichten bleiben im RAM (wie --n-cpu-moe); haupt_karte: GPU-Index
// schalter: Bit 0 = MTP-/NextN-Schichten mitladen (llama_model_params.load_mtp; ab Fassung 5), Bit 1 = deren Experten im RAM
// (Schichtindex in Bits 8..), Bit 3 = kein Datei-Abbild roh abgelegter Tensoren, immer kopieren (ab Fassung 9; Bit 2 frei),
// Bit 4 = die Experten der n_cpu_moe Schichten in den gepinnten Host-Puffer der haupt_karte statt in den CPU-Puffer (ab Fassung 10;
// Voraussetzung für die Suche des Expertencaches im Graphen, siehe u7g_moe_cache_setzen), Bit 5 = die Experten der n_cpu_moe
// Schichten aus dem Datei-Abbild des Archivs (roh abgelegt), an Ort und Stelle für die haupt_karte gepinnt (ab Fassung 11, C2; schließt
// Bit 4 aus; mit llama-Patchstelle 7 sucht der Expertencache auch dann im Graphen und die Karte liest Fehlgriffe direkt aus dem Abbild),
// Bit 6 = Ringweg (ab Fassung 12, C2b): dieselben Experten aus dem Abbild der ganzen Archivdatei, nicht gepinnt, als Mapping bei llama
// angemeldet (Patchstelle 8); der Leser des Expertencaches liest Fehlgriffe in seinen Ring gepinnter Plätze (gepuffert, Bit 7: Direct I/O);
// schließt Bit 4 und 5 aus
U7G_EXPORT int64_t u7g_modell_laden_ex(const uint8_t * kopf, uint64_t kopf_bytes, const char * plan, int n_cpu_moe, int haupt_karte,
                                       int faeden, double * zeiten, int schalter);

U7G_EXPORT int64_t u7g_modell_laden(const uint8_t * kopf, uint64_t kopf_bytes, const char * plan, int n_cpu_moe, int haupt_karte,
                                    int faeden, double * zeiten /* lese_s, setz_s, bytes, tensoren */) {
    return u7g_modell_laden_ex(kopf, kopf_bytes, plan, n_cpu_moe, haupt_karte, faeden, zeiten, 0);
}

U7G_EXPORT int64_t u7g_modell_laden_ex(const uint8_t * kopf, uint64_t kopf_bytes, const char * plan, int n_cpu_moe, int haupt_karte,
                                       int faeden, double * zeiten, int schalter) {
    if (!g_offen) {
        fehler_setzen("u7g_oeffnen zuerst");
        return -1;
    }
    auto * m = new Modell();
    m->faeden = faeden > 0 ? faeden : 8;
    m->leser_haupt.faeden = m->faeden;
    m->leser_haupt.defekt = &m->defekt;
    m->trocken = faeden < 0;
    std::string grund;
    if (!plan_lesen(plan ? plan : "", m->plan, grund)) {
        fehler_setzen(grund);
        delete m;
        return -2;
    }
    gguf_init_params gp = {/*no_alloc*/ true, /*ctx*/ nullptr};
    m->kopf = L.gguf_from_buffer(kopf, size_t(kopf_bytes), gp);
    if (!m->kopf) {
        fehler_setzen("GGUF-Kopf nicht lesbar (gguf_init_from_buffer)");
        delete m;
        return -3;
    }
    llama_model_params mp = L.model_default_params();
    mp.n_gpu_layers = g_gpu_schichten.load();   // Fassung 17: Schichtteilung (Vorgabe -1 = alle)
    Kartenwahl kartenwahl;
    kartenwahl.setzen(mp, m, haupt_karte);
    if (!m->karten.empty()) haupt_karte = m->karten[0];
    mp.load_mtp = (schalter & 1) != 0;
    const int mtp_ram_schicht = (schalter & 2) ? (schalter >> 8) : -1;   // Bit 1: Experten der MTP-Schicht (Index in Bits 8..) im RAM
    if (n_cpu_moe > 0 || mtp_ram_schicht >= 0) {
        ggml_backend_dev_t cpu = L.dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        for (int i = 0; i < n_cpu_moe; ++i) {
            m->ueberschreib_muster.push_back("blk\\." + std::to_string(i) + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
        }
        if (mtp_ram_schicht >= 0) {
            m->ueberschreib_muster.push_back("blk\\." + std::to_string(mtp_ram_schicht) + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
        }
        ggml_backend_buffer_type_t ziel = L.dev_buffer_type(cpu);
        if (((schalter & 16) != 0) + ((schalter & 32) != 0) + ((schalter & 64) != 0) > 1 || ((schalter & 128) && !(schalter & 64))) {
            fehler_setzen((schalter & 16) && (schalter & 32) ? "Schalter Bit 4 und Bit 5 schließen sich aus"
                                                             : "Schalter Bit 4, 5 und 6 schließen sich aus (Bit 7 nur mit Bit 6)");
            L.gguf_free_fn(m->kopf);
            delete m;
            return -5;
        }
        if ((schalter & 32) && !m->karten.empty()) {
            // cudaHostRegister ohne PORTABLE gilt nur für die Karte, die registriert hat
            fehler_setzen("Schalter Bit 5 (gepinntes Datei-Abbild) nur mit einer Karte, nicht mit einer Verteilung");
            L.gguf_free_fn(m->kopf);
            delete m;
            return -5;
        }
        if (schalter & 32) {   // Bit 5 (C2): CPU-Puffertyp (Rückruf user_ptr bildet ab), gepinnt über die Registrierung der Karte
            ggml_backend_dev_t karte = karte_geraet(haupt_karte);
            ggml_backend_reg_t reg = karte && L.dev_backend_reg ? L.dev_backend_reg(karte) : nullptr;
            if (reg && L.reg_get_proc_address) {
                m->pinnen = reinterpret_cast<bool (*)(void *, size_t)>(L.reg_get_proc_address(reg, "ggml_backend_register_host_buffer"));
                m->loesen = reinterpret_cast<void (*)(void *)>(L.reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer"));
            }
            if (!m->pinnen || !m->loesen || !L.set_user_ptr_cb || !L.cpu_buffer_from_ptr || (schalter & 8)) {
                fehler_setzen("Schalter Bit 5: Karte " + std::to_string(haupt_karte) +
                              " ohne Registrierung des Host-Speichers, llama ohne Patchstelle 5 oder Bit 3 gesetzt");
                L.gguf_free_fn(m->kopf);
                delete m;
                return -5;
            }
            m->experten_abbild = true;
        }
        if (schalter & 64) {   // Bit 6 (C2b): Ringweg, verlangt Patchstelle 5 und 8
            if (!L.add_user_mapping || !L.set_user_ptr_cb || !L.cpu_buffer_from_ptr || (schalter & 8)) {
                fehler_setzen("Schalter Bit 6: llama ohne Patchstelle 5 oder 8 (llama_model_add_user_mapping) oder Bit 3 gesetzt");
                L.gguf_free_fn(m->kopf);
                delete m;
                return -5;
            }
            m->experten_ring = true;
            m->ring_direkt = (schalter & 128) != 0;
        }
        if (schalter & 16) {   // Bit 4: gepinnter Host-Puffer der Karte (CUDA_Host), sonst Fehler -- kein stiller Rückfall
            ggml_backend_dev_t karte = karte_geraet(haupt_karte);
            ggml_backend_buffer_type_t gepinnt = karte ? L.dev_host_buffer_type(karte) : nullptr;
            if (!gepinnt) {
                fehler_setzen("Schalter Bit 4: Karte " + std::to_string(haupt_karte) + " ohne gepinnten Host-Puffertyp");
                L.gguf_free_fn(m->kopf);
                delete m;
                return -5;
            }
            ziel = gepinnt;
            m->experten_gepinnt = true;
        }
        for (auto & s : m->ueberschreib_muster) m->ueberschreib.push_back({s.c_str(), ziel});
        m->ueberschreib.push_back({nullptr, nullptr});
        mp.tensor_buft_overrides = m->ueberschreib.data();
    }
    m->haupt_karte = haupt_karte;
    m->schliesser.starten();
    m->leser_haupt.schliesser = &m->schliesser;
    if (U.verteilt()) {
        m->pruefer.starten(m->faeden);
        m->leser_haupt.pruefer = &m->pruefer;
    }
    m->abbild_aus = (schalter & 8) != 0;   // Bit 3 (Fassung 9): kein Datei-Abbild, immer kopieren (Vergleich, Rückfall)
    if (L.set_user_ptr_cb) L.set_user_ptr_cb(user_ptr, m);
    m->modell = L.model_init_from_user(m->kopf, tensor_setzen, m, mp);
    if (L.set_user_ptr_cb) L.set_user_ptr_cb(nullptr, nullptr);
    {   // erst wenn alle Mitgliedssummen stimmen, gilt das Modell als geladen; danach dürfen die Puffer weg
        std::string g;
        if (!m->pruefer.warten_alle(g)) {
            m->defekt = true;
            if (m->fehler.empty()) m->fehler = g;
        }
        m->pruefer.beenden();
        m->ring.clear();
    }
    stuecke_freigeben(m);             // P1: gepinnte Stücke gleich nach dem Laden freigeben (auch im Fehlerfall)
    m->leser_faeden.clear();          // Griffe schließen, Puffer der Bibliothek freigeben
    m->leser_haupt.schliessen();
    m->schliesser.warten();
    m->schliesser.beenden();
    if (zeiten) {
        zeiten[0] = m->lese_s;
        zeiten[1] = m->setz_s;
        zeiten[2] = double(m->bytes.load());
        zeiten[3] = double(m->tensoren.load());
    }
    if (!m->modell || !m->fehler.empty()) {
        fehler_setzen(m->fehler.empty() ? "llama_model_init_from_user fehlgeschlagen (Protokoll von llama.cpp)" : m->fehler);
        if (m->modell) L.model_free(m->modell);
        L.gguf_free_fn(m->kopf);
        const bool defekt = m->defekt;
        delete m;
        return defekt ? -7 : -4;       // -7: ein Archiv ist beschädigt (im Python-Weg IntegrityError), -4: jeder andere Ladefehler
    }
    std::vector<uint8_t>().swap(m->puffer);
    if (m->experten_ring && !m->trocken) {   // C2b: die Abbilder der Expertenarchive als Mappings anmelden (vor jedem Kontext)
        for (const auto & [pfad, ab] : m->ring_abbilder) L.add_user_mapping(m->modell, pfad.c_str(), ab->ansicht, ab->laenge);
    }
    if (m->trocken) {   // Trockenlauf: alle angelegten Tensoren stehen im Plan, Größen gleich; Modell wieder freigeben
        fehler_setzen("trocken: " + std::to_string(m->tensoren.load()) + " Tensoren geprüft");
        u7g_modell_freigeben_intern(m);
        return 0;
    }
    return reinterpret_cast<int64_t>(m);
}

// Gegenprobe: dasselbe Modell aus einer GGUF-Datei (llama_model_load_from_file, gleiche Parameter wie oben); nur für Vergleiche
U7G_EXPORT int64_t u7g_modell_laden_datei(const char * pfad, int n_cpu_moe, int haupt_karte, int mmap) {
    if (!g_offen) {
        fehler_setzen("u7g_oeffnen zuerst");
        return -1;
    }
    auto * m = new Modell();
    llama_model_params mp = L.model_default_params();
    mp.n_gpu_layers = g_gpu_schichten.load();   // Fassung 17: Schichtteilung (Vorgabe -1 = alle)
    Kartenwahl kartenwahl;
    kartenwahl.setzen(mp, m, haupt_karte);
    if (!m->karten.empty()) haupt_karte = m->karten[0];
    mp.load_mode = mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    if (n_cpu_moe > 0) {
        ggml_backend_dev_t cpu = L.dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        for (int i = 0; i < n_cpu_moe; ++i) {
            m->ueberschreib_muster.push_back("blk\\." + std::to_string(i) + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
        }
        for (auto & s : m->ueberschreib_muster) m->ueberschreib.push_back({s.c_str(), L.dev_buffer_type(cpu)});
        m->ueberschreib.push_back({nullptr, nullptr});
        mp.tensor_buft_overrides = m->ueberschreib.data();
    }
    m->modell = L.model_load_from_file(pfad, mp);
    if (!m->modell) {
        fehler_setzen("llama_model_load_from_file fehlgeschlagen (Protokoll von llama.cpp)");
        delete m;
        return -4;
    }
    return reinterpret_cast<int64_t>(m);
}

// Namen der gesetzten Tensoren, durch \n getrennt (Gegenprobe: jeder gerechnete Tensor kam aus dem Plan)
U7G_EXPORT int64_t u7g_gesetzt(int64_t modell, char * ziel, uint64_t n) {
    auto * m = reinterpret_cast<Modell *>(modell);
    std::string s;
    for (auto & g : m->gesetzt) s += g + "\n";
    if (ziel && n > s.size()) memcpy(ziel, s.c_str(), s.size() + 1);
    return int64_t(s.size());
}

// Fassung 7: nur die Vokabel aus dem GGUF-Kopf (vocab_only, keine Tensoren, keine Karte) -- für einen Tokenizer, der das gerechnete
// Modell überdauert (GGUF ohne tokenizer.json, etwa qwen4 aus Ollama; Benchmark tokenisiert nach dem Schließen weiter).
struct Vokabel {
    gguf_context * kopf = nullptr;
    llama_model * modell = nullptr;
};

U7G_EXPORT int64_t u7g_vokabel_laden(const uint8_t * kopf, uint64_t kopf_bytes) {
    if (!g_offen) {
        fehler_setzen("u7g_oeffnen zuerst");
        return -1;
    }
    auto * v = new Vokabel();
    gguf_init_params gp = {/*no_alloc*/ true, /*ctx*/ nullptr};
    v->kopf = L.gguf_from_buffer(kopf, size_t(kopf_bytes), gp);
    if (!v->kopf) {
        fehler_setzen("GGUF-Kopf nicht lesbar (gguf_init_from_buffer)");
        delete v;
        return -3;
    }
    llama_model_params mp = L.model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    v->modell = L.model_init_from_user(v->kopf, nullptr, nullptr, mp);
    if (!v->modell) {
        fehler_setzen("llama_model_init_from_user (vocab_only) fehlgeschlagen (Protokoll von llama.cpp)");
        L.gguf_free_fn(v->kopf);
        delete v;
        return -4;
    }
    return reinterpret_cast<int64_t>(v);
}

U7G_EXPORT void * u7g_vokabel_modell(int64_t vokabel) { return vokabel > 0 ? reinterpret_cast<Vokabel *>(vokabel)->modell : nullptr; }

U7G_EXPORT void u7g_vokabel_freigeben(int64_t vokabel) {
    auto * v = reinterpret_cast<Vokabel *>(vokabel);
    if (!v) return;
    if (v->modell) L.model_free(v->modell);
    if (v->kopf) L.gguf_free_fn(v->kopf);
    delete v;
}

U7G_EXPORT void u7g_modell_freigeben(int64_t modell) {
    auto * m = reinterpret_cast<Modell *>(modell);
    if (!m) return;
    if (m->modell) L.model_free(m->modell);
    if (m->kopf) L.gguf_free_fn(m->kopf);
    delete m;
}

U7G_EXPORT int64_t u7g_kontext_ex(int64_t modell, int n_ctx, int n_batch, int faeden, int flash, int kv_typ, int n_rs_seq,
                                  int n_outputs_max, int n_outputs_max_per_seq);

U7G_EXPORT int64_t u7g_kontext(int64_t modell, int n_ctx, int n_batch, int faeden, int flash, int kv_typ) {
    return u7g_kontext_ex(modell, n_ctx, n_batch, faeden, flash, kv_typ, 0, 0, 0);
}

// Kontext für die Spekulation (ab Fassung 5): n_rs_seq Schnappschüsse des rekurrenten Zustands zum Zurückrollen verworfener
// Entwurfstoken, n_outputs_max(_per_seq) Logit-Zeilen je Prüfschritt (1 + Entwurfslänge), wie common_context_params_to_llama
U7G_EXPORT int64_t u7g_kontext_ex(int64_t modell, int n_ctx, int n_batch, int faeden, int flash, int kv_typ, int n_rs_seq,
                                  int n_outputs_max, int n_outputs_max_per_seq) {
    auto * m = reinterpret_cast<Modell *>(modell);
    llama_context_params cp = L.context_default_params();
    cp.n_ctx = uint32_t(n_ctx);
    cp.n_batch = uint32_t(n_batch);
    cp.n_ubatch = uint32_t(g_ubatch.load() > 0 ? std::min(g_ubatch.load(), n_batch) : std::min(n_batch, 512));
    cp.n_seq_max = 1;
    cp.n_rs_seq = uint32_t(std::max(n_rs_seq, 0));
    cp.n_outputs_max = uint32_t(std::max(n_outputs_max, 0));
    cp.n_outputs_max_per_seq = uint32_t(std::max(n_outputs_max_per_seq, 0));
    if (faeden > 0) {
        cp.n_threads = faeden;
        cp.n_threads_batch = faeden;
    }
    if (g_op_offload.load() >= 0) cp.op_offload = g_op_offload.load() != 0;
    if (g_swa_full.load() >= 0) cp.swa_full = g_swa_full.load() != 0;
    cp.flash_attn_type = flash < 0 ? LLAMA_FLASH_ATTN_TYPE_AUTO : flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (kv_typ >= 0) {   // etwa GGML_TYPE_Q8_0 (8): weniger Kartenspeicher für den K/V-Cache (V quantisiert braucht Flash-Attention)
        cp.type_k = ggml_type(kv_typ);
        cp.type_v = ggml_type(kv_typ);
    }
    auto * k = new Kontext();
    k->modell = m;
    int zeit_modus = 0;
    {
        std::lock_guard<std::mutex> l(g_zeit_sperre);
        zeit_modus = g_zeit_modus.load();
        std::stringstream ss(g_zeit_grenzen);
        for (std::string g; std::getline(ss, g, ',');) {
            if (!g.empty()) k->zeit_grenzen.push_back(g);
        }
    }
    k->zeit_modus = zeit_modus;
    if (g_spur_an || zeit_modus > 0) {
        cp.cb_eval = zeit_spur_cb;
        cp.cb_eval_user_data = k;
    }
    const int64_t cache_mib = g_moe_cache_mib.load();
    uint64_t cache_bytes = 0;
    int versuche = 1;
    if (cache_mib > 0) {
        cache_bytes = uint64_t(cache_mib) << 20;
    } else if (cache_mib < 0) {   // Vorgabe nach freiem Kartenspeicher
        size_t frei = 0, gesamt = 0;
        const uint64_t reserve = uint64_t(g_moe_cache_reserve_mib.load()) << 20;
        if (m->karten.empty()) {
            if (ggml_backend_dev_t karte = karte_geraet(m->haupt_karte)) L.dev_memory(karte, &frei, &gesamt);
            cache_bytes = frei > reserve ? uint64_t(frei) - reserve : 0;
        } else {   // llama.cpp teilt das Budget nach den Anteilen: so groß, dass jede Karte ihre Reserve behält
            double summe = 0.0, budget = -1.0;
            for (float a : m->anteile) summe += a;
            for (size_t i = 0; i < m->karten.size(); ++i) {
                size_t f = 0, g = 0;
                if (ggml_backend_dev_t karte = karte_geraet(m->karten[i])) L.dev_memory(karte, &f, &g);
                const double platz = f > reserve ? double(f - reserve) / (double(m->anteile[i]) / summe) : 0.0;
                if (budget < 0.0 || platz < budget) {
                    budget = platz;
                    frei = f;
                }
            }
            cache_bytes = uint64_t(std::max(0.0, budget));
        }
        versuche = 5;
        if (cache_bytes == 0) {   // kein stiller Kontext ohne Cache
            fehler_setzen("Expertencache nach freiem Kartenspeicher: frei " + std::to_string(frei >> 20) + " MiB, Reserve " +
                          std::to_string(reserve >> 20) + " MiB");
            delete k;
            return -2;
        }
    }
    if (m->experten_ring && cache_bytes > 0) {   // C2b: Leser des Expertencaches erzwingen; gepuffert oder Direct I/O (Bit 7)
        umgebung_setzen("LLAMA_MOE_CACHE_DIRECT_IO", "1");
        umgebung_setzen("LLAMA_MOE_CACHE_READER_BUFFERED", m->ring_direkt ? "0" : "1");
    }
    for (int v = 0; v < versuche; ++v) {
        cp.moe_cache_size = size_t(cache_bytes);
        cp.moe_cache_cpu_share = cache_bytes > 0 ? g_moe_cache_cpu_anteil.load() : 0.0f;
        k->ctx = L.init_from_model(m->modell, cp);
        if (k->ctx || cache_bytes <= (uint64_t(1024) << 20)) break;
        cache_bytes -= uint64_t(1024) << 20;
    }
    k->moe_cache_bytes = k->ctx ? cache_bytes : 0;
    if (!k->ctx) {
        fehler_setzen("llama_init_from_model fehlgeschlagen");
        delete k;
        return -1;
    }
    k->n_vocab = L.vocab_n_tokens(L.model_get_vocab(m->modell));
    k->n_batch = std::max(n_batch, 1);
    k->n_ubatch = std::max(int(cp.n_ubatch), 1);
    if (g_promptweg.load() > 0) {   // nur mit Expertencache und gepatchtem llama.cpp, sonst klarer Fehler statt stiller Vorgabe
        if (k->moe_cache_bytes == 0 || !L.set_moe_bypass) {
            fehler_setzen(k->moe_cache_bytes == 0 ? "Weg je Prompt-Länge nur mit Expertencache"
                                                  : "Weg je Prompt-Länge: llama.cpp ohne llama_set_moe_bypass");
            L.free_ctx(k->ctx);
            delete k;
            return -1;
        }
        k->promptweg = g_promptweg.load();
    }
    return reinterpret_cast<int64_t>(k);
}

U7G_EXPORT int u7g_n_vocab(int64_t kontext) { return reinterpret_cast<Kontext *>(kontext)->n_vocab; }

// Rohzeiger für eine zweite Bibliothek im selben Prozess (uds7_spec: MTP-Spekulation über common_speculative); ab Fassung 5
U7G_EXPORT void * u7g_llama_modell(int64_t modell) { return modell > 0 ? reinterpret_cast<Modell *>(modell)->modell : nullptr; }
U7G_EXPORT void * u7g_llama_kontext(int64_t kontext) { return kontext > 0 ? reinterpret_cast<Kontext *>(kontext)->ctx : nullptr; }

// C2b (ab Fassung 12): Ringweg (Schalter Bit 6): aus[0] Bytes der Expertentensoren im Abbild, aus[1] Tensoren, aus[2] Archive
// (angemeldete Mappings); Rückgabe 0, -1 ohne Modell
U7G_EXPORT int u7g_ring(int64_t modell, uint64_t * aus) {
    if (modell <= 0 || !aus) return -1;
    const auto * m = reinterpret_cast<Modell *>(modell);
    aus[0] = m->ring_bytes_tensoren;
    aus[1] = uint64_t(m->ring_tensoren);
    aus[2] = uint64_t(m->ring_abbilder.size());
    return 0;
}

// C2 (ab Fassung 11): an Ort und Stelle gepinnte Expertentensoren (Schalter Bit 5): aus[0] Bytes, aus[1] Tensoren, aus[2] Adresse des
// ersten gepinnten Bereichs (Probe der Geräteadresse über cudaPointerGetAttributes); Rückgabe 0, -1 ohne Modell
U7G_EXPORT int u7g_abbild_gepinnt(int64_t modell, uint64_t * aus) {
    if (modell <= 0 || !aus) return -1;
    const auto * m = reinterpret_cast<Modell *>(modell);
    aus[0] = m->bytes_gepinnt;
    aus[1] = uint64_t(m->tensoren_gepinnt);
    aus[2] = 0;
    for (const auto & a : m->abbilder) {
        if (a->gepinnt) {
            aus[2] = uint64_t(reinterpret_cast<uintptr_t>(a->gepinnt));
            break;
        }
    }
    return 0;
}

// Spur lesen: Zahl der int32 (aus nullptr) bzw. kopiert höchstens n; leeren setzt sie zurück
U7G_EXPORT int64_t u7g_spur_lesen(int64_t kontext, int32_t * aus, int64_t n) {
    auto * k = reinterpret_cast<Kontext *>(kontext);
    const int64_t g = int64_t(k->spur.size());
    if (aus) std::memcpy(aus, k->spur.data(), size_t(std::min(g, n)) * sizeof(int32_t));
    return g;
}
U7G_EXPORT void u7g_spur_leeren(int64_t kontext) { reinterpret_cast<Kontext *>(kontext)->spur.clear(); }

// Zähler des Expertencaches seit Anlegen des Kontexts (ab Fassung 10): aus[0..2] Treffer, Fehlgriffe, hochgeladene Bytes für
// Rechenschritte bis 8 Token, aus[3..5] dasselbe für größere, aus[6] Slots, aus[7] Bytes der Host-Experten, aus[8] Cachegröße.
// Rückgabe 0, -1 ohne Cache, -2 ohne sechste Patchstelle in llama
U7G_EXPORT int u7g_moe_cache_zaehler(int64_t kontext, uint64_t * aus) {
    auto * k = reinterpret_cast<Kontext *>(kontext);
    if (!k || !aus) return -1;
    if (!L.moe_cache_get_stats) return -2;
    if (k->moe_cache_bytes == 0 || !L.moe_cache_get_stats(k->ctx, aus)) return -1;
    aus[8] = k->moe_cache_bytes;
    return 0;
}

// Zähler des Lesers des Expertencaches und der Host-Suche seit Anlegen des Kontexts (ab Fassung 13, C2c): aus[0] Upload-Aufrufe,
// aus[1] Stücke, aus[2] gelesene Bytes, aus[3] ns Warten auf Reads, aus[4] ns Warten auf Plätze, aus[5] ns in den Uploads, aus[6]
// Host-Suchen (je Schicht und Schritt), aus[7] ns darin, aus[8..10] Fäden, Plätze, Stückgröße (0 ohne Leser).
// Rückgabe 0, -1 ohne Cache, -2 ohne neunte Patchstelle in llama
U7G_EXPORT int u7g_leser_zaehler(int64_t kontext, uint64_t * aus) {
    auto * k = reinterpret_cast<Kontext *>(kontext);
    if (!k || !aus) return -1;
    if (!L.moe_cache_get_reader_stats) return -2;
    if (k->moe_cache_bytes == 0 || !L.moe_cache_get_reader_stats(k->ctx, aus)) return -1;
    return 0;
}

// Zeitmessung lesen (Fassung 14): Zahl der Sätze (aus nullptr) bzw. kopiert höchstens n Sätze à 160 Byte
U7G_EXPORT int64_t u7g_zeit_lesen(int64_t kontext, void * aus, int64_t n) {
    auto * k = reinterpret_cast<Kontext *>(kontext);
    if (!k) return -1;
    const int64_t g = int64_t(k->zeit.size());
    if (aus) std::memcpy(aus, k->zeit.data(), size_t(std::min(g, n)) * sizeof(ZeitSatz));
    return g;
}
U7G_EXPORT void u7g_zeit_leeren(int64_t kontext) {
    if (auto * k = reinterpret_cast<Kontext *>(kontext)) k->zeit.clear();
}
// Rückrufe nach dem Rechnen (ask = false) seit dem Anlegen des Kontexts: 0, solange weder Spur noch Zeitmessung an ist
U7G_EXPORT int64_t u7g_zeit_rueckrufe(int64_t kontext) {
    auto * k = reinterpret_cast<Kontext *>(kontext);
    return k ? k->rueckrufe : -1;
}

U7G_EXPORT void u7g_kontext_freigeben(int64_t kontext) {
    auto * k = reinterpret_cast<Kontext *>(kontext);
    if (!k) return;
    if (k->ctx) L.free_ctx(k->ctx);
    delete k;
}

static int dekodieren_stuecke(Kontext * k, llama_token * ids, int n);

// n_weg: Promptlänge, nach der der Promptweg entschieden wird (u7g_prefill_wieder: die volle Länge, damit der Rest wie beim Neurechnen läuft)
static int dekodieren(Kontext * k, llama_token * ids, int n, int n_weg = -1) {
    if (n_weg < 0) n_weg = n;
    const bool umgehen = k->promptweg > 0 && n_weg > 1 && n_weg < k->promptweg;
    if (!umgehen) return dekodieren_stuecke(k, ids, n);
    L.set_moe_bypass(k->ctx, true);
    const int r = dekodieren_stuecke(k, ids, n);
    L.set_moe_bypass(k->ctx, false);
    return r;
}

static int dekodieren_stuecke(Kontext * k, llama_token * ids, int n) {
    for (int i = 0; i < n; i += k->n_batch) {   // Stücke höchstens n_batch (sonst bricht llama_decode bei langen Prompts ab)
        llama_batch b = L.batch_get_one(ids + i, std::min(k->n_batch, n - i));
        if (k->zeit_modus > 0) {
            k->seg_offen = false;
            k->letztes_ende = std::chrono::steady_clock::now();
        }
        int r = L.decode(k->ctx, b);
        if (k->zeit_modus > 0) {   // Rest nach dem letzten Abschnitt bis zum Ende von llama_decode
            ZeitSatz z{};
            const auto jetzt = std::chrono::steady_clock::now();
            z.ns = std::chrono::duration_cast<std::chrono::nanoseconds>(jetzt - k->letztes_ende).count();
            z.op = -2;
            z.n_knoten = k->seg_offen ? k->seg_n : 0;
            z.typ0 = -1;
            std::snprintf(z.name, sizeof(z.name), "<nach>");
            std::snprintf(z.op_desc, sizeof(z.op_desc), "<nach>");
            k->zeit.push_back(z);
            k->seg_offen = false;
        }
        if (r != 0) {
            fehler_setzen("llama_decode: " + std::to_string(r));
            return -1;
        }
    }
    const float * z = L.get_logits_ith(k->ctx, -1);
    if (!z) {
        fehler_setzen("keine Logits");
        return -2;
    }
    return argmax(z, k->n_vocab);
}

// Neuer Lauf: Speicher (KV und rekurrenter Zustand) leeren, Prompt rechnen; Rückgabe gieriges nächstes Token
U7G_EXPORT int u7g_prefill(int64_t kontext, const int32_t * ids, int n) {
    auto * k = reinterpret_cast<Kontext *>(kontext);
    L.memory_clear(L.get_memory(k->ctx), true);
    k->ids.assign(ids, ids + n);
    k->wieder = 0;
    k->prefill_n = n;
    const int r = dekodieren(k, k->ids.data(), n);
    if (r < 0) k->ids.clear();   // Speicherzustand unbekannt: der nächste Prompt rechnet ganz neu
    return r;
}

// Wie u7g_prefill, aber der gemeinsame Anfang mit den Token im Speicher bleibt stehen (llama_memory_seq_rm ab der ersten Abweichung,
// wie llama-server mit cache_prompt; 23.12.2026). Gerechnet wird mindestens das letzte Token (für die Logits). Voller Neurechenweg
// als Rückfall: rekurrente und hybride Speicher lehnen das teilweise Entfernen ab (seq_rm false); beim kleinen SWA-Cache muss das
// Fenster vor der Abweichung noch vorhanden sein (vor seq_rm: 0 <= pos_min <= max(0, gemeinsam - n_swa), Formel von llama-server),
// sonst ganz neu (gefunden 23.12.2026: nach seq_rm prüfte die erste Fassung einen leeren SWA-Cache und übernahm 100 von 3485 Token falsch).
// Grund und übernommene Token über u7g_prefill_wieder_info. Abfrage über das Symbol selbst, keine neue Fassungsnummer.
U7G_EXPORT int u7g_prefill_wieder(int64_t kontext, const int32_t * ids, int n) {
    auto * k = reinterpret_cast<Kontext *>(kontext);
    if (n <= 0) {
        fehler_setzen("u7g_prefill_wieder: leerer Prompt");
        return -3;
    }
    int gemeinsam = 0;
    const int grenze = std::min<int>(int(k->ids.size()), n - 1);
    while (gemeinsam < grenze && k->ids[gemeinsam] == ids[gemeinsam]) ++gemeinsam;
    k->wieder_grund = 0;
    // Gleichheit mit dem vollen Neurechnen (23.12.2026): die Kartenkerne rechnen je Stapelgröße anders (MMQ/MMVQ), deshalb nur Token
    // übernehmen, die in denselben Teilschritten entstanden sind wie beim Neurechnen ab 0 -- abgerundet auf die Teilschrittgrenze
    // (n_ubatch; teilt er n_batch nicht, auf n_batch) und höchstens bis zum Ende des letzten Prompts (dahinter Einzelschritte).
    // Der Rest läuft ab dieser Grenze in denselben Teilschritten wie beim Neurechnen. Bleibt nichts, Grund 4 und ganz neu.
    if (gemeinsam > 0) {
        const int schritt = (k->n_batch % k->n_ubatch == 0) ? k->n_ubatch : k->n_batch;
        const int roh = std::min(gemeinsam, k->prefill_n);
        gemeinsam = (roh / schritt) * schritt;
        if (gemeinsam == 0) k->wieder_grund = 4;
    }
    if (gemeinsam > 0) {
        llama_memory_t mem = L.get_memory(k->ctx);
        if (!L.memory_seq_rm || !L.memory_seq_pos_min || !L.model_n_swa) {
            k->wieder_grund = 3;
        } else {
            // vor dem Entfernen prüfen (wie llama-server): nach seq_rm wäre ein leerer SWA-Cache pos_min -1 und sähe vollständig aus
            const int n_swa = L.model_n_swa(k->modell->modell);
            const llama_pos pos_min = L.memory_seq_pos_min(mem, 0);
            if (n_swa > 0 && (pos_min < 0 || pos_min > std::max(0, gemeinsam - n_swa))) k->wieder_grund = 2;
            else if (!L.memory_seq_rm(mem, 0, gemeinsam, -1)) k->wieder_grund = 1;
        }
        if (k->wieder_grund != 0) gemeinsam = 0;
    }
    if (gemeinsam == 0) {
        const int g = k->wieder_grund;
        const int r = u7g_prefill(kontext, ids, n);
        k->wieder_grund = g;
        return r;
    }
    k->ids.assign(ids, ids + n);
    k->wieder = gemeinsam;
    k->prefill_n = n;
    const int r = dekodieren(k, k->ids.data() + gemeinsam, n - gemeinsam, n);
    if (r < 0) k->ids.clear();
    return r;
}

// aus[0] übernommene Token des letzten u7g_prefill_wieder, aus[1] Grund des Rückfalls (siehe Kontext::wieder_grund), aus[2] Token im Speicher
U7G_EXPORT int u7g_prefill_wieder_info(int64_t kontext, int32_t * aus, int n) {
    auto * k = reinterpret_cast<Kontext *>(kontext);
    const int32_t w[3] = {k->wieder, k->wieder_grund, int32_t(k->ids.size())};
    const int m = std::min(n, 3);
    for (int i = 0; i < m; ++i) aus[i] = w[i];
    return m;
}

// Speicherinhalt als unbekannt markieren: wer den llama_context über u7g_llama_kontext selbst rechnet (uds7_spec, MTP), ruft das
// vorher, sonst übernähme u7g_prefill_wieder Token, die nicht mehr im Speicher stehen
U7G_EXPORT void u7g_prefill_wieder_vergessen(int64_t kontext) {
    auto * k = reinterpret_cast<Kontext *>(kontext);
    if (k) k->ids.clear();
}

U7G_EXPORT int u7g_schritt(int64_t kontext, int32_t id) {
    auto * k = reinterpret_cast<Kontext *>(kontext);
    llama_token t = id;
    const int r = dekodieren(k, &t, 1);
    if (r < 0) k->ids.clear();
    else k->ids.push_back(t);
    return r;
}

// Zeiger auf die Logits der letzten Stelle (n_vocab float32, gültig bis zum nächsten Schritt)
U7G_EXPORT const float * u7g_logits(int64_t kontext) {
    auto * k = reinterpret_cast<Kontext *>(kontext);
    return L.get_logits_ith(k->ctx, -1);
}

// --- Fassung 19: interne Schnittstelle für die eigenen Rechengraphen der Medienmodelle (uds7_medien.cpp) ---------------------------
#include "uds7_intern.h"

void * u7g_intern_sym(const char * name) { return g_offen ? L.sym(name) : nullptr; }
void * u7g_intern_leser_neu() { return new Leser(); }
void u7g_intern_leser_frei(void * leser) { delete static_cast<Leser *>(leser); }
int u7g_intern_lesen(void * leser, const std::string & archiv, const std::string & mitglied, uint8_t * ziel, size_t n, std::string & grund) {
    return static_cast<Leser *>(leser)->lesen(archiv, mitglied, ziel, n, grund);
}
void u7g_intern_fehler(const std::string & text) { fehler_setzen(text); }
