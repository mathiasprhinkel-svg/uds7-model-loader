// verlustfreie MTP-Spekulation: Der Stamm (Ziel) und der MTP-/NextN-Block liegen in EINEM llama_model (vom Host
// uds7_ggml aus UDS7 geladen, load_mtp); der Entwurfskontext läuft auf denselben Gewichten (Einbettung und Kopf geteilt, kein
// zweites Modell). Entwurf über common_speculative (draft-mtp, llama.cpp common, MIT, extern), Annahme gierig im eigenen Code:
// jedes ausgegebene Token ist das argmax der Ziel-Logits an seiner Stelle -- dieselbe Regel wie u7g_schritt, also gleiche Token
// wie ohne Spekulation, solange die Ziel-Logits im Prüfstapel gleich denen des Einzelschritts sind (gemessen, nicht angenommen).
// Ablauf wie examples/speculative-simple (b13146), ohne Ziel-Checkpoints (n_rs_seq > 0: Zurückrollen über Zustandsschnappschüsse).
// Gebaut gegen llama-common und llama derselben Fassung (Bindung beim Laden); der Host reicht nur Rohzeiger herüber.

#include "common.h"
#include "llama.h"
#include "speculative.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#if defined(_WIN32)
#define U7S_EXPORT extern "C" __declspec(dllexport)
#else
#define U7S_EXPORT extern "C" __attribute__((visibility("default")))
#endif

static std::mutex g_sperre;
static std::string g_fehler;
static void fehler_setzen(const std::string & t) {
    std::lock_guard<std::mutex> l(g_sperre);
    g_fehler = t;
}

// Zwei Entwurfslängen (26.12.2026, Qwen3.8-27B auf zwei Karten): Grundlänge, und die Höchstlänge erst nach VOLL vollen Annahmen in
// Folge; zurück, sobald das gleitende Mittel der angenommenen Token unter ZURUECK fällt. Hängt nur von den Token ab, nie von gemessener
// Zeit. Ein Wechsel der Stapelbreite kostet einen neuen Rechengraphen (rund 9 ms), deshalb nur zwei Längen und selten. Liegen beide
// Stapelbreiten in derselben Rechenklasse von ggml (gemessen 5 bis 8), ändert das Umschalten den Wortlaut nicht.
struct ZweiLaengen {
    static constexpr int VOLL = 3;
    static constexpr double ZURUECK = 3.0, GEDAECHTNIS = 0.5;
    int grund, hoechst, jetzige, folge = 0;
    double mittel = 0.0;
    ZweiLaengen(int g, int h) : grund(std::min(g, h)), hoechst(h), jetzige(std::min(g, h)) {}
    void lernen(int entworfen, int angenommen) {
        if (jetzige == grund) {
            folge = entworfen >= grund && angenommen >= entworfen ? folge + 1 : 0;
            if (folge >= VOLL) {
                jetzige = hoechst;
                mittel = hoechst;
            }
        } else {
            mittel = GEDAECHTNIS * mittel + (1.0 - GEDAECHTNIS) * angenommen;
            if (mittel < ZURUECK) {
                jetzige = grund;
                folge = 0;
            }
        }
    }
};

struct Spek {
    int grund = 0;                  // > 0: zwei Entwurfslängen, Grundlänge und params.draft.n_max (u7s_laengen_setzen)
    llama_model * modell = nullptr;
    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;
    common_params_speculative params;
    common_speculative * spec = nullptr;
    int n_vocab = 0;
    bool ckpt_dft = false;
    std::vector<int32_t> annahme;   // angenommene Entwurfstoken je Prüfschritt des letzten Laufs
    std::vector<int32_t> entwurf;   // Entwurfslänge je Prüfschritt des letzten Laufs
    int breite = 0;                 // > 0: jeder Prüfstapel hat genau so viele Zeilen (fehlende Entwürfe als Füllzeilen)
    bool bezug = false;             // true: Bezugslauf R_W -- keine Entwürfe, nur Zeile 0 zählt (Füllzeilen wie verworfen)
    int schicht_ab = 0, gruppe = 0, reserve = 0;
    bool behalten = false;
    int schicht_rc = 1;   // 1 regular, 0 layered, negative fallback
    int fenster = 0;                // > 0: MTP sieht nur die letzten fenster Token des Prompts
    int promptweg = 0;              // > 0: Prompts mit 2 bis promptweg-1 Token ohne Expertencache (u7s_promptweg_setzen)
};

// llama_set_moe_bypass (Patch llama-b13146-moe-bypass) zur Laufzeit suchen: ohne Patch nullptr, uds7_spec lädt weiter
using moe_bypass_fn = bool (*)(llama_context *, bool);
static moe_bypass_fn moe_bypass_suchen() {
#ifdef _WIN32
    HMODULE m = GetModuleHandleA("llama.dll");
    return m ? reinterpret_cast<moe_bypass_fn>(reinterpret_cast<void *>(GetProcAddress(m, "llama_set_moe_bypass"))) : nullptr;
#else
    return reinterpret_cast<moe_bypass_fn>(dlsym(RTLD_DEFAULT, "llama_set_moe_bypass"));
#endif
}

// llama_schicht_prefill (Patch llama-b13146-schicht) ebenso zur Laufzeit suchen: ohne Patch gewohnter Weg
using schicht_fn = int32_t (*)(llama_context *, const llama_token *, int32_t, int32_t, int32_t, bool);
static schicht_fn schicht_suchen() {
#ifdef _WIN32
    HMODULE m = GetModuleHandleA("llama.dll");
    return m ? reinterpret_cast<schicht_fn>(reinterpret_cast<void *>(GetProcAddress(m, "llama_schicht_prefill"))) : nullptr;
#else
    return reinterpret_cast<schicht_fn>(dlsym(RTLD_DEFAULT, "llama_schicht_prefill"));
#endif
}

// PROBE: Werte aus der Umgebung, bis sie als Tempo-Schlüssel kommen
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

static double jetzt() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

U7S_EXPORT int u7s_fassung() { return 2; }

// Weg je Prompt-Länge (ohne neue Fassung, Abfrage über das Symbol): Prompts mit 2 bis n-1 Token ohne Expertencache und
// op_offload; 0 = aus. Rückgabe 0, -1 ohne Handle, -2 ohne llama_set_moe_bypass im geladenen llama.cpp
U7S_EXPORT int u7s_promptweg_setzen(int64_t h, int n) {
    auto * s = reinterpret_cast<Spek *>(h);
    if (!s) return -1;
    if (n > 0 && !moe_bypass_suchen()) return -2;
    s->promptweg = n > 0 ? n : 0;
    return 0;
}

U7S_EXPORT const char * u7s_fehler() {
    std::lock_guard<std::mutex> l(g_sperre);
    return g_fehler.c_str();
}

// modell/ctx_tgt: Rohzeiger aus u7g_llama_modell/u7g_llama_kontext (Modell mit load_mtp, Zielkontext mit n_rs_seq >= n_max und
// n_outputs_max >= 1 + n_max). Legt den MTP-Kontext an (ctx_type MTP, gleiche Gewichte) und den Entwerfer.
// typen (u7s_neu_ex, Fassung 2): Bitmaske der Entwerfer -- 1 MTP, 2 ngram-simple, 4 ngram-map-k, 8 ngram-map-k4v, 16 ngram-mod,
// 32 ngram-cache. Mehrere: common_speculative fragt in fester Rangfolge (n-gram vor MTP, speculative.cpp ~3373) und nimmt den
// ersten nicht leeren Entwurf; MTP springt also ein, wo der Kontext keinen n-gram-Treffer liefert. MTP muss immer dabei sein.
U7S_EXPORT int64_t u7s_neu_schicht(void * modell, void * ctx_tgt, int n_max, int faeden, int typen,
        int fenster, int ab, int gruppe, int reserve, int behalten) {
    if ((fenster && (fenster < 512 || fenster > 8192)) || ab < 0 ||
        (ab && (!fenster || gruppe < 1 || gruppe > 20 || reserve < 200 || reserve > 65536)) ||
        (behalten != 0 && behalten != 1)) {
        fehler_setzen("Invalid per-context prefill configuration");
        return -1;
    }
    try {
        auto * s = new Spek();
        s->modell = static_cast<llama_model *>(modell);
        s->ctx_tgt = static_cast<llama_context *>(ctx_tgt);
        if (llama_model_n_layer_nextn(s->modell) <= 0) {
            fehler_setzen("Modell ohne MTP-/NextN-Schicht (nextn_predict_layers fehlt oder load_mtp aus)");
            delete s;
            return -1;
        }
        if (common_context_can_seq_rm(s->ctx_tgt) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            fehler_setzen("Zielkontext ohne Zurückrollen (n_rs_seq 0) -- Ziel-Checkpoints sind hier nicht umgesetzt");
            delete s;
            return -2;
        }
        llama_context_params cp = llama_context_default_params();
        s->fenster = fenster;
        s->schicht_ab = ab;
        s->gruppe = gruppe;
        s->reserve = reserve;
        s->behalten = behalten != 0;
        cp.n_ctx = llama_n_ctx(s->ctx_tgt);
        if (s->fenster > 0) cp.n_ctx = std::min<uint32_t>(cp.n_ctx, uint32_t(2 * s->fenster + 4096));
        cp.n_batch = llama_n_batch(s->ctx_tgt);
        cp.n_ubatch = llama_n_ubatch(s->ctx_tgt);
        cp.n_seq_max = 1;
        cp.n_rs_seq = 0;
        cp.n_outputs_max = 1;          // wie common_base_params_to_speculative: n_parallel
        cp.n_outputs_max_per_seq = 1;
        if (faeden > 0) {
            cp.n_threads = faeden;
            cp.n_threads_batch = faeden;
        }
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other = s->ctx_tgt;
        s->ctx_dft = llama_init_from_model(s->modell, cp);
        if (!s->ctx_dft) {
            fehler_setzen("MTP-Kontext: llama_init_from_model fehlgeschlagen");
            delete s;
            return -3;
        }
        s->ckpt_dft = common_context_can_seq_rm(s->ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
        if (!(typen & 1)) {
            fehler_setzen("u7s_neu_ex: typen ohne MTP (Bit 1)");
            llama_free(s->ctx_dft);
            delete s;
            return -5;
        }
        s->params.types = {COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
        const common_speculative_type ng[] = {COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K,
                                              COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, COMMON_SPECULATIVE_TYPE_NGRAM_MOD,
                                              COMMON_SPECULATIVE_TYPE_NGRAM_CACHE};
        for (int b = 0; b < 5; ++b) {
            if (typen & (2 << b)) s->params.types.push_back(ng[b]);
        }
        s->params.draft.n_max = n_max;
        s->params.draft.n_min = 0;
        s->params.draft.ctx_tgt = s->ctx_tgt;
        s->params.draft.ctx_dft = s->ctx_dft;
        s->spec = common_speculative_init(s->params, 1);
        if (!s->spec) {
            fehler_setzen("common_speculative_init fehlgeschlagen");
            llama_free(s->ctx_dft);
            delete s;
            return -4;
        }
        s->n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(s->modell));
        return reinterpret_cast<int64_t>(s);
    } catch (const std::exception & e) {
        fehler_setzen(std::string("u7s_neu: ") + e.what());
        return -9;
    }
}

// Stapelform: ggml wählt Rechenkerne nach der Zahl der Token im
// Stapel (mmvq/mmq-few/Flash-Attention), deshalb rechnen Bezug und Spekulation jeden Schritt mit derselben festen Breite.
// breite 0: frei (wie Fassung 1); breite >= 1: Stapel immer genau breite Zeilen (breite - 1 <= n_max des Zielkontexts).
U7S_EXPORT int u7s_modus(int64_t h, int breite, int bezug) {
    auto * s = reinterpret_cast<Spek *>(h);
    if (!s || breite < 0 || breite > 1 + int(s->params.draft.n_max)) {
        fehler_setzen("u7s_modus: breite ungültig (0 oder 1 .. 1 + n_max)");
        return -1;
    }
    if (bezug && breite < 1) {
        fehler_setzen("u7s_modus: Bezug braucht eine feste breite");
        return -2;
    }
    s->breite = breite;
    s->bezug = bezug != 0;
    return 0;
}

U7S_EXPORT int64_t u7s_neu_ex(void * modell, void * ctx_tgt, int n_max, int faeden, int typen) {
    return u7s_neu_schicht(modell, ctx_tgt, n_max, faeden, typen, 0, 0, 0, 0, 0);
}

U7S_EXPORT int64_t u7s_neu(void * modell, void * ctx_tgt, int n_max, int faeden) {
    return u7s_neu_ex(modell, ctx_tgt, n_max, faeden, 1);
}

U7S_EXPORT void u7s_freigeben(int64_t h) {
    auto * s = reinterpret_cast<Spek *>(h);
    if (!s) return;
    if (s->spec) common_speculative_free(s->spec);
    if (s->ctx_dft) llama_free(s->ctx_dft);
    delete s;
}

// Zwei Entwurfslängen: grund 0 = aus (immer n_max), sonst 1 .. n_max; siehe ZweiLaengen. Gilt ab der nächsten Antwort.
U7S_EXPORT int u7s_laengen_setzen(int64_t h, int grund) {
    auto * s = reinterpret_cast<Spek *>(h);
    if (!s || grund < 0 || grund > int(s->params.draft.n_max)) {
        fehler_setzen("u7s_laengen_setzen: grund ungültig (0 oder 1 .. n_max)");
        return -1;
    }
    s->grund = grund;
    return 0;
}

// Ein gieriger Lauf: prompt (n Token), höchstens grenze Ausgabetoken, Halt vor einem Token aus ende. Ausgabe in aus (aus_max).
// werte: [0] prompt_s (Prompt ohne letztes Token), [1] erzeugen_s, [2] entworfen, [3] angenommen, [4] Prüfschritte, [5] Token
// Rückgabe: Zahl der Ausgabetoken oder < 0 (u7s_fehler)
U7S_EXPORT int u7s_schicht_status(int64_t h) {
    return h ? reinterpret_cast<Spek *>(h)->schicht_rc : -100;
}

U7S_EXPORT int u7s_erzeugen(int64_t h, const int32_t * prompt, int n, int grenze, const int32_t * ende, int n_ende, int32_t * aus,
                            int aus_max, double * werte) {
    auto * s = reinterpret_cast<Spek *>(h);
    try {
        if (n < 1 || grenze < 1 || aus_max < grenze) {
            fehler_setzen("u7s_erzeugen: n, grenze oder aus_max ungültig");
            return -1;
        }
        const llama_seq_id seq = 0;
        auto ist_ende = [&](llama_token t) { return std::find(ende, ende + n_ende, t) != ende + n_ende; };
        llama_memory_clear(llama_get_memory(s->ctx_tgt), true);
        llama_memory_clear(llama_get_memory(s->ctx_dft), true);
        s->annahme.clear();
        s->entwurf.clear();
        const double t0 = jetzt();
        const int n_batch = int(llama_n_batch(s->ctx_tgt));
        const moe_bypass_fn umgehen = s->promptweg > 0 && n - 1 > 1 && n - 1 < s->promptweg ? moe_bypass_suchen() : nullptr;
        struct Zurueck { moe_bypass_fn f; llama_context * c; ~Zurueck() { if (f) f(c, false); } } zurueck{umgehen, s->ctx_tgt};
        if (umgehen) umgehen(s->ctx_tgt, true);
        // Prompt ohne letztes Token, stückweise je n_batch, jedes Stück auch an den Entwerfer
        s->schicht_rc = 1;
        int beginn = 0, dft_von = -1;
        const int schicht_ab = s->schicht_ab;
        const int mtp_ab = s->fenster > 0 ? std::max(0, n - 1 - s->fenster) : 0;
        if (schicht_ab > 0 && n - 1 >= schicht_ab && mtp_ab > 0) {
            const schicht_fn schicht = schicht_suchen();
            const int rc = schicht ? schicht(s->ctx_tgt, prompt, mtp_ab, s->gruppe,
                                             s->reserve, s->behalten) : -99;
            s->schicht_rc = rc;
            if (rc == 0) beginn = mtp_ab;
            else llama_memory_clear(llama_get_memory(s->ctx_tgt), true);
            std::fprintf(stderr, "U7S_SCHICHT rc=%d token=%d s=%.3f\n", rc, mtp_ab, jetzt() - t0);
        }
        for (int ab = beginn, bis; ab < n - 1; ab = bis) {
            bis = std::min(ab < mtp_ab ? mtp_ab : n - 1, ab + n_batch);
            common_batch bp(s->ctx_tgt);
            for (int i = ab; i < bis; ++i) bp.add(prompt[i], i, seq, false);
            const bool an_mtp = bis > mtp_ab;   // ganze Stücke vor dem Fenster braucht der Entwerfer nicht
            if (llama_process(s->ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, bp.get()) != 0) {
                fehler_setzen("Prompt: llama_process");
                return -2;
            }
            if (an_mtp && dft_von < 0) dft_von = ab;
            if (an_mtp && !common_speculative_process(s->spec, bp)) {
                fehler_setzen("Prompt: common_speculative_process");
                return -3;
            }
        }
        if (umgehen) {   // ab hier (Erzeugen) wieder mit Expertencache
            umgehen(s->ctx_tgt, false);
            zurueck.f = nullptr;
        }
        const double t_prompt = jetzt() - t0;
        llama_token id_last = prompt[n - 1];
        llama_tokens prompt_tgt(prompt, prompt + n - 1);
        prompt_tgt.reserve(llama_n_ctx(s->ctx_tgt));
        int n_past = n - 1;
        if (dft_von < 0) dft_von = n_past;
        common_speculative_begin(s->spec, seq, prompt_tgt);
        common_batch bt(s->ctx_tgt);
        llama_tokens draft;
        common_prompt_checkpoint ckpt;
        int n_aus = 0, n_entworfen = 0, n_angenommen = 0;
        bool fertig = false;
        const int n_ctx = int(llama_n_ctx(s->ctx_tgt));
        ZweiLaengen laengen(std::max(1, s->grund), int(s->params.draft.n_max));   // je Antwort neu
        while (!fertig) {
            // Hybrid draft memory cannot evict a prefix. Keep target memory intact.
            if (s->fenster > 0 && n_past - dft_von + int(s->params.draft.n_max) + 8 > int(llama_n_ctx(s->ctx_dft))) {
                llama_memory_clear(llama_get_memory(s->ctx_dft), true);
                dft_von = n_past;
            }
            const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(s->ctx_tgt), seq);
            ckpt.update_pos(prompt_tgt.size(), llama_memory_seq_pos_min(llama_get_memory(s->ctx_tgt), seq), pos_max);
            if (s->ckpt_dft) ckpt.update_dft(s->ctx_dft, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            int n_draft_max = std::min(n_ctx - n_past - 2, grenze - n_aus - 1);
            n_draft_max = std::min(n_draft_max, int(s->params.draft.n_max));   // n-gram-Entwürfe nicht länger als der Zielkontext prüft
            if (s->grund > 0) n_draft_max = std::min(n_draft_max, laengen.jetzige);
            n_draft_max = std::max(n_draft_max, 0);
            draft.clear();
            common_speculative_get_draft_params(s->spec, seq) = {
                /* .drafting = */ true,
                /* .n_max    = */ n_draft_max,
                /* .pos0     = */ n_past,
                /* .id_last  = */ id_last,
                /* .prompt   = */ &prompt_tgt,
                /* .result   = */ &draft,
            };
            if (!s->bezug) {
                common_speculative_draft(s->spec);
            }
            if (int(draft.size()) > n_draft_max) draft.resize(size_t(n_draft_max));
            const size_t n_echt = draft.size();   // nur echte Entwürfe können angenommen werden
            if (s->breite > 0) {
                const size_t ziel = size_t(std::max(0, std::min(s->breite - 1, n_ctx - n_past - 2)));
                if (draft.size() > ziel) draft.resize(ziel);
                const llama_token fuell = draft.empty() ? id_last : draft.back();
                while (draft.size() < ziel) draft.push_back(fuell);
            }
            if (s->ckpt_dft && !ckpt.load_dft(s->ctx_dft, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                fehler_setzen("MTP-Kontext: Checkpoint nicht ladbar");
                return -4;
            }
            llama_memory_seq_rm(llama_get_memory(s->ctx_dft), seq, ckpt.pos_max + 1, -1);
            // Prüfstapel [id_last, d0 .. dk-1], Logits an jeder Stelle
            bt.clear();
            bt.add(id_last, n_past++, seq, true);
            for (size_t i = 0; i < draft.size(); ++i) bt.add(draft[i], n_past + llama_pos(i), seq, true);
            if (llama_process(s->ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, bt.get()) != 0) {
                fehler_setzen("Prüfschritt: llama_process");
                return -5;
            }
            if (!s->bezug && !common_speculative_process(s->spec, bt)) {
                fehler_setzen("Prüfschritt: common_speculative_process");
                return -6;
            }
            // gierige Annahme: Token i = argmax der Ziel-Logits an Stelle i; weiter, solange es dem Entwurf gleicht
            llama_tokens ids;
            const size_t n_pruef = std::min(draft.size(), n_echt);
            for (size_t i = 0; i <= n_pruef; ++i) {
                const float * z = llama_get_logits_ith(s->ctx_tgt, int32_t(i));
                if (!z) {
                    fehler_setzen("keine Logits an Stelle " + std::to_string(i));
                    return -7;
                }
                const llama_token t = argmax(z, s->n_vocab);
                ids.push_back(t);
                if (i < n_pruef && draft[i] != t) break;
            }
            const int acc = int(ids.size()) - 1;
            if (!s->bezug) common_speculative_accept(s->spec, seq, uint16_t(acc));
            n_past += acc;
            laengen.lernen(int(n_pruef), acc);
            n_entworfen += int(n_pruef);
            n_angenommen += acc;
            s->entwurf.push_back(int32_t(n_pruef));
            s->annahme.push_back(int32_t(acc));
            for (size_t i = 0; i < ids.size(); ++i) {
                prompt_tgt.push_back(id_last);
                id_last = ids[i];
                if (ist_ende(id_last)) {
                    fertig = true;
                    break;
                }
                aus[n_aus++] = id_last;
                if (n_aus >= grenze) {
                    fertig = true;
                    break;
                }
            }
            llama_memory_seq_rm(llama_get_memory(s->ctx_tgt), seq, n_past, -1);
            llama_memory_seq_rm(llama_get_memory(s->ctx_dft), seq, n_past, -1);
            if (n_past + 2 >= n_ctx) fertig = true;
        }
        const double t_ges = jetzt() - t0;
        if (werte) {
            werte[0] = t_prompt;
            werte[1] = t_ges - t_prompt;
            werte[2] = n_entworfen;
            werte[3] = n_angenommen;
            werte[4] = double(s->annahme.size());
            werte[5] = n_aus;
        }
        return n_aus;
    } catch (const std::exception & e) {
        fehler_setzen(std::string("u7s_erzeugen: ") + e.what());
        return -9;
    }
}

// Annahme und Entwurfslänge je Prüfschritt des letzten Laufs (je n Werte); Rückgabe Zahl der Prüfschritte
U7S_EXPORT int u7s_schritte(int64_t h, int32_t * annahme, int32_t * entwurf, int n) {
    auto * s = reinterpret_cast<Spek *>(h);
    const int k = int(s->annahme.size());
    for (int i = 0; i < std::min(k, n); ++i) {
        if (annahme) annahme[i] = s->annahme[size_t(i)];
        if (entwurf) entwurf[i] = s->entwurf[size_t(i)];
    }
    return k;
}

// Lehrerlauf (Fassung 2) für den Zeilentest und den NLL-Vergleich: wie u7s_erzeugen mit fester breite, aber die Token sind
// vorgegeben (toks, m): Zeile i des Prüfstapels bekommt toks[j + i - 1] als Eingabe, die Zahl angenommener Zeilen je Schritt
// kommt aus muster (zyklisch, höchstens die vorhandenen). Je Stelle j (Logits, die toks[j] vorhersagen): argmax, log p(toks[j])
// und FNV-1a-64 der Logit-Bytes. Gleiche Hashes über verschiedene Muster belegen, dass die Zeilenlage im Stapel nichts ändert.
// werte: [0] s gesamt, [1] Prüfschritte. Rückgabe m oder < 0.
U7S_EXPORT int u7s_lehrer(int64_t h, const int32_t * prompt, int n, const int32_t * toks, int m, int breite, const int32_t * muster,
                          int n_muster, int32_t * arg_aus, double * lp_aus, uint64_t * hash_aus, double * werte) {
    auto * s = reinterpret_cast<Spek *>(h);
    try {
        if (n < 1 || m < 1 || breite < 1 || breite > 1 + int(s->params.draft.n_max) || n_muster < 1) {
            fehler_setzen("u7s_lehrer: n, m, breite oder muster ungültig");
            return -1;
        }
        const llama_seq_id seq = 0;
        llama_memory_clear(llama_get_memory(s->ctx_tgt), true);
        const double t0 = jetzt();
        const int n_batch = int(llama_n_batch(s->ctx_tgt));
        const int n_ctx = int(llama_n_ctx(s->ctx_tgt));
        if (n + m + breite + 2 >= n_ctx) {
            fehler_setzen("u7s_lehrer: Prompt und Token passen nicht in den Kontext");
            return -2;
        }
        for (int ab = 0; ab < n - 1; ab += n_batch) {
            const int bis = std::min(n - 1, ab + n_batch);
            common_batch bp(s->ctx_tgt);
            for (int i = ab; i < bis; ++i) bp.add(prompt[i], i, seq, false);
            if (llama_process(s->ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, bp.get()) != 0) {
                fehler_setzen("Lehrer-Prompt: llama_process");
                return -3;
            }
        }
        llama_token id_last = prompt[n - 1];
        int n_past = n - 1, j = 0, schritt = 0;
        common_batch bt(s->ctx_tgt);
        while (j < m) {
            const int k_max = std::min(breite - 1, m - 1 - j);
            bt.clear();
            bt.add(id_last, n_past, seq, true);
            for (int i = 0; i < breite - 1; ++i) {
                const llama_token t = i < k_max ? toks[j + i] : (k_max > 0 ? toks[j + k_max - 1] : id_last);
                bt.add(t, n_past + 1 + i, seq, true);
            }
            if (llama_process(s->ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, bt.get()) != 0) {
                fehler_setzen("Lehrer-Schritt: llama_process");
                return -4;
            }
            const int acc = std::min(int(muster[schritt % n_muster]), k_max);
            for (int i = 0; i <= acc; ++i) {
                const float * z = llama_get_logits_ith(s->ctx_tgt, int32_t(i));
                if (!z) {
                    fehler_setzen("Lehrer: keine Logits an Zeile " + std::to_string(i));
                    return -5;
                }
                double mx = z[0];
                for (int v = 1; v < s->n_vocab; ++v) mx = std::max(mx, double(z[v]));
                double su = 0.0;
                for (int v = 0; v < s->n_vocab; ++v) su += std::exp(double(z[v]) - mx);
                const int jj = j + i;
                arg_aus[jj] = argmax(z, s->n_vocab);
                lp_aus[jj] = double(z[toks[jj]]) - mx - std::log(su);
                uint64_t hs = 1469598103934665603ULL;
                const auto * b = reinterpret_cast<const unsigned char *>(z);
                for (size_t q = 0; q < size_t(s->n_vocab) * sizeof(float); ++q) {
                    hs ^= b[q];
                    hs *= 1099511628211ULL;
                }
                hash_aus[jj] = hs;
            }
            id_last = toks[j + acc];
            n_past += 1 + acc;
            j += 1 + acc;
            ++schritt;
            llama_memory_seq_rm(llama_get_memory(s->ctx_tgt), seq, n_past, -1);
        }
        if (werte) {
            werte[0] = jetzt() - t0;
            werte[1] = schritt;
        }
        return m;
    } catch (const std::exception & e) {
        fehler_setzen(std::string("u7s_lehrer: ") + e.what());
        return -9;
    }
}
