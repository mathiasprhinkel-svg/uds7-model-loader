// Expertencache-Simulator, native Fassung: eigene kleine Bibliothek uds7_expertencache (Windows uds7_expertencache.dll, Linux
// libuds7_expertencache.so), getrennt vom Inferenz-Host. Gleichwertig zur Python-Referenz
// uds7modell.expertencache (Verfahren classlru und lru, Vorabladen nach Router-Vorhersage, Zählweise klein/gross/ohne): dieselben
// Zähler je Schritt und Schicht, bitgleich (Test test_uds7modell_expertencache.py). Kein llama.cpp, keine Karte; eigener Quelltext.
//
// classlru bildet upstream llama.cpp b13146 moe_cache_lru nach (src/llama-moe-cache.cpp): LRU-Liste je Klasse floor(log2 CRF) (0..7),
// CRF mit Halbwertszeit in Token (Uhr je Schicht, +n_tokens je Planung), Opfer: leerer Platz, sonst je Klasse der älteste nicht gewählte
// Platz mit größtem Alter/2^Klasse; Fehlgriffe in Expertenreihenfolge. Abweichungen vom Original wie in der Python-Referenz: Klasse über
// frexp (exakt), CRF in double gerechnet (fma) und als float abgelegt.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#define UDS7_EC_EXPORT extern "C" __declspec(dllexport)
#else
#define UDS7_EC_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr int32_t KEINE = 255;
constexpr int32_t MAX_KLEIN = 8;
constexpr int32_t MAX_STAPEL = 32;

struct Basis {
    int32_t n_slots, n_schicht, n_experte;
    std::vector<uint8_t> vorab_offen;   // je Schlüssel: vorab geladen, noch nicht genutzt
    int64_t n_offen = 0, genutzt = 0, verworfen = 0;
    Basis(int32_t s, int32_t l, int32_t e) : n_slots(s), n_schicht(l), n_experte(e), vorab_offen((size_t) l * e, 0) {}
    virtual ~Basis() = default;
    void treffer_vorab(int32_t key) {
        if (vorab_offen[key]) { vorab_offen[key] = 0; --n_offen; ++genutzt; }
    }
    void raus(int32_t key) {
        if (vorab_offen[key]) { vorab_offen[key] = 0; --n_offen; ++verworfen; }
    }
    void merke_vorab(int32_t key) {
        if (!vorab_offen[key]) { vorab_offen[key] = 1; ++n_offen; }
    }
    // Rückgabe < 0: Fehler (-2 zu viele Experten, -3 kein Opfer, -4 Experte außerhalb)
    virtual int32_t planen(int32_t il, const int32_t * ids, int32_t n_ids, int32_t n_tokens, int32_t & treffer, int32_t & fehl) = 0;
    virtual int32_t vorab(int32_t il, const int32_t * ids, int32_t n_ids, bool kalt, int32_t & neu) = 0;
};

struct ClassLRU final : Basis {
    static constexpr int N_KLASSEN = 8;
    double hwz;
    int32_t leer;
    std::vector<int32_t> slot_map, key_of, prev, next, head, tail;
    std::vector<int8_t> list_of;
    std::vector<float> crf;
    std::vector<int64_t> last_use, clock;
    std::vector<uint32_t> seen;
    uint32_t seen_gen = 0;
    std::unordered_map<int64_t, double> zerfall;
    std::vector<int32_t> uniq, fehl_liste;

    ClassLRU(int32_t s, int32_t l, int32_t e, double h) : Basis(s, l, e), hwz(h), leer(s), slot_map((size_t) l * e, s), key_of(s, -1),
            prev(s), next(s), head(N_KLASSEN, -1), tail(N_KLASSEN, -1), list_of(s, 0), crf((size_t) l * e, 0.0f),
            last_use((size_t) l * e, -1), clock(l, 0), seen(e, 0) {
        for (int32_t i = 0; i < s; ++i) { prev[i] = i - 1; next[i] = i + 1 < s ? i + 1 : -1; }
        head[0] = 0; tail[0] = s - 1;
    }
    void move(int32_t s, int c) {
        const int von = list_of[s];
        if (von == c && s == tail[von]) return;
        const int32_t p = prev[s], nx = next[s];
        if (p >= 0) next[p] = nx; else head[von] = nx;
        if (nx >= 0) prev[nx] = p; else tail[von] = p;
        prev[s] = tail[c]; next[s] = -1;
        if (tail[c] >= 0) next[tail[c]] = s; else head[c] = s;
        tail[c] = s; list_of[s] = (int8_t) c;
    }
    void move_alt(int32_t s, int c) {
        move(s, c);
        if (head[c] == s) return;
        const int32_t p = prev[s];
        next[p] = -1; tail[c] = p;
        prev[s] = -1; next[s] = head[c];
        prev[head[c]] = s; head[c] = s;
    }
    double decay(int64_t d) {
        auto it = zerfall.find(d);
        if (it != zerfall.end()) return it->second;
        const double x = std::exp2(-(double) d / hwz);
        if (zerfall.size() < 65536) zerfall.emplace(d, x);
        return x;
    }
    int klasse(int32_t key) const {
        const float x = crf[key];
        if (x < 1.0f) return 0;
        int ex = 0;
        std::frexp((double) x, &ex);
        return std::min(N_KLASSEN - 1, ex - 1);
    }
    void use(int32_t il, int32_t key) {
        const int64_t lu = last_use[key];
        const double f = lu >= 0 ? decay(clock[il] - lu) : 0.0;
        crf[key] = (float) std::fma((double) crf[key], f, 1.0);
        last_use[key] = clock[il];
    }
    bool is_selected(int32_t il, int32_t key) const {
        return key >= 0 && key / n_experte == il && seen[key % n_experte] == seen_gen;
    }
    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < N_KLASSEN; ++c) {
            int32_t s = head[c];
            while (s >= 0 && is_selected(il, key_of[s])) s = next[s];
            if (s < 0) continue;
            const int32_t key = key_of[s];
            if (key < 0) return s;
            const double score = std::ldexp((double) (clock[key / n_experte] - last_use[key]), -c);
            if (score > res_score) { res = s; res_score = score; }
        }
        return res;
    }
    int32_t sehen(const int32_t * ids, int32_t n) {
        ++seen_gen;
        uniq.clear();
        for (int32_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= n_experte) return -4;
            if (seen[e] != seen_gen) { seen[e] = seen_gen; uniq.push_back(e); }
        }
        return 0;
    }
    int32_t einsetzen(int32_t il, int32_t e) {
        const int32_t s = victim(il);
        if (s < 0) return -3;
        const int32_t alt = key_of[s];
        if (alt >= 0) { slot_map[alt] = leer; raus(alt); }
        const int32_t key = il * n_experte + e;
        key_of[s] = key;
        slot_map[key] = s;
        return s;
    }
    int32_t planen(int32_t il, const int32_t * ids, int32_t n_ids, int32_t n_tokens, int32_t & treffer, int32_t & fehl) override {
        if (int32_t r = sehen(ids, n_ids)) return r;
        if ((int32_t) uniq.size() > n_slots) return -2;
        treffer = 0;
        fehl_liste.clear();
        for (int32_t e : uniq) {
            const int32_t key = il * n_experte + e;
            use(il, key);
            if (slot_map[key] < n_slots) { move(slot_map[key], klasse(key)); treffer_vorab(key); ++treffer; }
            else fehl_liste.push_back(e);
        }
        std::sort(fehl_liste.begin(), fehl_liste.end());
        for (int32_t e : fehl_liste) {
            const int32_t s = einsetzen(il, e);
            if (s < 0) return s;
            move(s, klasse(il * n_experte + e));
        }
        fehl = (int32_t) fehl_liste.size();
        clock[il] += n_tokens;
        return 0;
    }
    int32_t vorab(int32_t il, const int32_t * ids, int32_t n_ids, bool kalt, int32_t & neu) override {
        if (int32_t r = sehen(ids, n_ids)) return r;
        fehl_liste.clear();
        for (int32_t e : uniq) if (slot_map[il * n_experte + e] >= n_slots) fehl_liste.push_back(e);
        std::sort(fehl_liste.begin(), fehl_liste.end());
        for (int32_t e : fehl_liste) {
            const int32_t key = il * n_experte + e;
            const int32_t s = einsetzen(il, e);
            if (s < 0) return s;
            if (!kalt) { use(il, key); move(s, klasse(key)); }
            else move_alt(s, 0);
            merke_vorab(key);
        }
        neu = (int32_t) fehl_liste.size();
        return 0;
    }
};

// reine LRU über alle Schichten wie collections.OrderedDict der Python-Referenz: Liste der Schlüssel, alt vorne
struct LRU final : Basis {
    std::vector<int32_t> prev, next;
    std::vector<uint8_t> drin, gesch;
    int32_t kopf = -1, ende = -1, n = 0;
    std::vector<int32_t> uniq, fehl_liste;
    std::vector<uint32_t> seen;
    uint32_t seen_gen = 0;
    LRU(int32_t s, int32_t l, int32_t e) : Basis(s, l, e), prev((size_t) l * e, -1), next((size_t) l * e, -1), drin((size_t) l * e, 0),
            gesch((size_t) l * e, 0), seen(e, 0) {}
    void aus_liste(int32_t k) {
        if (prev[k] >= 0) next[prev[k]] = next[k]; else kopf = next[k];
        if (next[k] >= 0) prev[next[k]] = prev[k]; else ende = prev[k];
        prev[k] = next[k] = -1;
    }
    void hinten(int32_t k) {
        prev[k] = ende; next[k] = -1;
        if (ende >= 0) next[ende] = k; else kopf = k;
        ende = k;
    }
    void vorne(int32_t k) {
        prev[k] = -1; next[k] = kopf;
        if (kopf >= 0) prev[kopf] = k; else ende = k;
        kopf = k;
    }
    int32_t sehen(const int32_t * ids, int32_t m) {
        ++seen_gen;
        uniq.clear();
        for (int32_t i = 0; i < m; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= n_experte) return -4;
            if (seen[e] != seen_gen) { seen[e] = seen_gen; uniq.push_back(e); }
        }
        return 0;
    }
    int32_t platz() {
        while (n >= n_slots) {
            int32_t k = kopf;
            while (k >= 0 && gesch[k]) k = next[k];
            if (k < 0) return -3;
            aus_liste(k); drin[k] = 0; --n; raus(k);
        }
        return 0;
    }
    void schutz(int32_t il, bool an) { for (int32_t e : uniq) gesch[il * n_experte + e] = an ? 1 : 0; }
    int32_t planen(int32_t il, const int32_t * ids, int32_t n_ids, int32_t, int32_t & treffer, int32_t & fehl) override {
        if (int32_t r = sehen(ids, n_ids)) return r;
        if ((int32_t) uniq.size() > n_slots) return -2;
        treffer = 0;
        fehl_liste.clear();
        for (int32_t e : uniq) {
            const int32_t k = il * n_experte + e;
            if (drin[k]) { aus_liste(k); hinten(k); treffer_vorab(k); ++treffer; }
            else fehl_liste.push_back(e);
        }
        std::sort(fehl_liste.begin(), fehl_liste.end());
        schutz(il, true);
        for (int32_t e : fehl_liste) {
            const int32_t r = platz();
            if (r < 0) { schutz(il, false); return r; }
            const int32_t k = il * n_experte + e;
            drin[k] = 1; ++n; hinten(k);
        }
        schutz(il, false);
        fehl = (int32_t) fehl_liste.size();
        return 0;
    }
    int32_t vorab(int32_t il, const int32_t * ids, int32_t n_ids, bool kalt, int32_t & neu) override {
        if (int32_t r = sehen(ids, n_ids)) return r;
        fehl_liste.clear();
        for (int32_t e : uniq) if (!drin[il * n_experte + e]) fehl_liste.push_back(e);
        std::sort(fehl_liste.begin(), fehl_liste.end());
        schutz(il, true);
        for (int32_t e : fehl_liste) {
            const int32_t r = platz();
            if (r < 0) { schutz(il, false); return r; }
            const int32_t k = il * n_experte + e;
            drin[k] = 1; ++n;
            if (kalt) vorne(k); else hinten(k);
            merke_vorab(k);
        }
        schutz(il, false);
        neu = (int32_t) fehl_liste.size();
        return 0;
    }
};

thread_local char g_fehler[256] = "";

int32_t fehler(int32_t code, const char * text) {
    std::snprintf(g_fehler, sizeof(g_fehler), "%s", text);
    return code;
}

}  // namespace

// Fassung der Schnittstelle (1: uds7_ec_neu/_planen/_vorab/_folge/_bilanz/_frei/_fehler)
UDS7_EC_EXPORT int32_t uds7_ec_fassung() { return 1; }

// Fehlertext des letzten Aufrufs dieses Fadens
UDS7_EC_EXPORT const char * uds7_ec_fehler() { return g_fehler; }

// verfahren 0 = classlru (halbwertszeit in Token), 1 = lru; nullptr bei unzulässigen Werten
UDS7_EC_EXPORT void * uds7_ec_neu(int32_t verfahren, int32_t slots, int32_t n_schicht, int32_t n_experte, double halbwertszeit) {
    if (slots <= 0 || n_schicht <= 0 || n_experte <= 0 || n_experte > 65535 || (int64_t) n_schicht * n_experte > (1 << 30)) {
        fehler(-1, "uds7_ec_neu: Plätze, Schichten und Experten müssen > 0 sein (Experten <= 65535)");
        return nullptr;
    }
    try {
        if (verfahren == 0) {
            if (!(halbwertszeit > 0.0)) { fehler(-1, "uds7_ec_neu: Halbwertszeit muss > 0 sein"); return nullptr; }
            return static_cast<Basis *>(new ClassLRU(slots, n_schicht, n_experte, halbwertszeit));
        }
        if (verfahren == 1) return static_cast<Basis *>(new LRU(slots, n_schicht, n_experte));
    } catch (const std::bad_alloc &) {
        fehler(-1, "uds7_ec_neu: kein Speicher");
        return nullptr;
    }
    fehler(-1, "uds7_ec_neu: Verfahren 0 (classlru) oder 1 (lru)");
    return nullptr;
}

UDS7_EC_EXPORT void uds7_ec_frei(void * h) { delete static_cast<Basis *>(h); }

// eine Planung (wie upstream plan()): treffer/fehl je Aufruf; fehl_ids (Platz für n_ids) bekommt die Fehlgriffe, wenn nicht nullptr
UDS7_EC_EXPORT int32_t uds7_ec_planen(void * h, int32_t il, const int32_t * ids, int32_t n_ids, int32_t n_tokens, int32_t * treffer,
                                   int32_t * fehl) {
    auto * b = static_cast<Basis *>(h);
    if (!b || !ids || il < 0 || il >= b->n_schicht || n_ids <= 0 || n_tokens <= 0) return fehler(-1, "uds7_ec_planen: Argumente");
    int32_t t = 0, f = 0;
    const int32_t r = b->planen(il, ids, n_ids, n_tokens, t, f);
    if (r == -2) return fehler(r, "uds7_ec_planen: mehr Experten als Plätze");
    if (r == -3) return fehler(r, "uds7_ec_planen: kein Opfer (alle Plätze gewählt)");
    if (r == -4) return fehler(r, "uds7_ec_planen: Experte außerhalb");
    if (treffer) *treffer = t;
    if (fehl) *fehl = f;
    return 0;
}

// Vorabladen der Experten ids in Schicht il; art 0 = nutzung, 1 = kalt; neu = Zahl der geladenen
UDS7_EC_EXPORT int32_t uds7_ec_vorab(void * h, int32_t il, const int32_t * ids, int32_t n_ids, int32_t art, int32_t * neu) {
    auto * b = static_cast<Basis *>(h);
    if (!b || !ids || il < 0 || il >= b->n_schicht || n_ids <= 0 || (art != 0 && art != 1)) return fehler(-1, "uds7_ec_vorab: Argumente");
    int32_t n = 0;
    const int32_t r = b->vorab(il, ids, n_ids, art == 1, n);
    if (r == -3) return fehler(r, "uds7_ec_vorab: kein Opfer (alle Plätze gewählt)");
    if (r == -4) return fehler(r, "uds7_ec_vorab: Experte außerhalb");
    if (r < 0) return fehler(r, "uds7_ec_vorab: Fehler");
    if (neu) *neu = n;
    return 0;
}

// Bilanz der Vorabladungen: out[0] genutzt, out[1] verworfen, out[2] offen
UDS7_EC_EXPORT void uds7_ec_bilanz(void * h, int64_t * out) {
    auto * b = static_cast<Basis *>(h);
    if (!b || !out) return;
    out[0] = b->genutzt; out[1] = b->verworfen; out[2] = b->n_offen;
}

// Eine ganze Folge wie uds7modell.expertencache.simulieren (Verfahren classlru/lru, Vorabladen nach Tiefen):
//   n_schritte Schritte; schritt i hat n_tokens[i] Token und je Schicht n_tokens[i]*k IDs, alle Schritte hintereinander in ids
//   (Schritt-major, dann Schicht, dann Token*k); vorhersage: [n_schritte, n_tiefen, n_schicht, 32] (255 = keine) oder nullptr,
//   hat_vorhersage[i] != 0 für Schritte mit Vorhersage; tiefen[n_tiefen]; m top-m je Tiefe; art 0 nutzung / 1 kalt
//   zaehler (Ausgabe): [n_schritte, n_schicht, 4] Treffer, Fehlgriffe, Vorabladungen für diese Zielschicht, davon früher ausgelöst
// Schritte mit n_tokens > 32 laufen nicht durch den Cache (Zähler 0); vorabgeladen wird nur in Schritten bis 8 Token.
UDS7_EC_EXPORT int32_t uds7_ec_folge(void * h, int32_t n_schritte, int32_t k, const int32_t * n_tokens, const int32_t * ids,
                                  const uint8_t * vorhersage, const uint8_t * hat_vorhersage, const int32_t * tiefen, int32_t n_tiefen,
                                  int32_t m, int32_t art, int32_t * zaehler) {
    auto * b = static_cast<Basis *>(h);
    if (!b || n_schritte < 0 || k <= 0 || !n_tokens || !ids || !zaehler || n_tiefen < 0 || (n_tiefen > 0 && (!vorhersage ||
            !hat_vorhersage || !tiefen || m < 1 || m > 32 || (art != 0 && art != 1)))) {
        return fehler(-1, "uds7_ec_folge: Argumente");
    }
    for (int32_t i = 0; i < n_tiefen; ++i) if (tiefen[i] < 1) return fehler(-1, "uds7_ec_folge: Tiefe < 1");
    const int32_t L = b->n_schicht;
    std::memset(zaehler, 0, sizeof(int32_t) * (size_t) n_schritte * L * 4);
    size_t pos = 0;
    std::vector<int32_t> kand;
    for (int32_t st = 0; st < n_schritte; ++st) {
        const int32_t nt = n_tokens[st];
        if (nt <= 0) return fehler(-1, "uds7_ec_folge: n_tokens <= 0");
        const size_t je_schicht = (size_t) nt * k;
        if (nt > MAX_STAPEL) { pos += je_schicht * L; continue; }
        const bool klein = nt <= MAX_KLEIN;
        int32_t * z = zaehler + (size_t) st * L * 4;
        for (int32_t il = 0; il < L; ++il) {
            if (klein && n_tiefen > 0 && hat_vorhersage[st]) {
                for (int32_t d = 0; d < n_tiefen; ++d) {
                    const int32_t ziel = il - 1 + tiefen[d];
                    if (ziel < 0 || ziel >= L) continue;
                    const uint8_t * v = vorhersage + (((size_t) st * n_tiefen + d) * L + ziel) * 32;
                    kand.clear();
                    for (int32_t j = 0; j < m; ++j) if (v[j] != KEINE) kand.push_back(v[j]);
                    if (kand.empty()) continue;
                    int32_t neu = 0;
                    const int32_t r = b->vorab(ziel, kand.data(), (int32_t) kand.size(), art == 1, neu);
                    if (r < 0) return fehler(r, r == -4 ? "uds7_ec_folge: Experte außerhalb" : "uds7_ec_folge: kein Opfer beim Vorabladen");
                    z[ziel * 4 + 2] += neu;
                    if (ziel > il) z[ziel * 4 + 3] += neu;
                }
            }
            int32_t t = 0, f = 0;
            const int32_t r = b->planen(il, ids + pos, (int32_t) je_schicht, nt, t, f);
            if (r == -2) return fehler(r, "uds7_ec_folge: mehr Experten als Plätze");
            if (r == -3) return fehler(r, "uds7_ec_folge: kein Opfer (alle Plätze gewählt)");
            if (r == -4) return fehler(r, "uds7_ec_folge: Experte außerhalb");
            z[il * 4 + 0] += t;
            z[il * 4 + 1] += f;
            pos += je_schicht;
        }
    }
    return 0;
}
