// Eigene Rechengraphen der Bild- und Audiomodelle auf ggml (Fassung 19; : kein whisper.cpp,
// kein stable-diffusion.cpp). Die Gewichte kommen über die UDiSCo-Bibliothek direkt aus den UDS7-Archiven in ggml-Tensoren, ohne
// Zwischendatei; ggml (MIT, aus llama.cpp b13146) bleibt extern und wird über u7g_oeffnen aus dem Ordner des Aufrufers gebunden.
//
// Erste Familie: Whisper (Hugging-Face-Namen, WhisperForConditionalGeneration). Der Graph folgt der Rechnung von transformers
// (modeling_whisper.py): Kodierer = conv1 (k 3, p 1) -> GELU -> conv2 (k 3, s 2, p 1) -> GELU -> + Positionen -> n Schichten
// (Pre-LN: Selbstaufmerksamkeit, FFN mit GELU) -> LayerNorm; Dekodierer = Token- + Positionseinbettung -> n Schichten (kausale
// Selbstaufmerksamkeit, Kreuzaufmerksamkeit auf die Kodiererausgabe, FFN) -> LayerNorm -> Logits über die gebundene Token-Einbettung.
// GELU exakt (erf) wie torch, LayerNorm eps 1e-5. K/V der Kreuzaufmerksamkeit rechnet der Kodierer einmal je Schicht vor.
//
// Plan (Zeilen, Felder mit Tabulator):
//   K <n_mels> <d_model> <n_kopf> <n_kod> <n_dek> <n_vocab> <n_audio> <n_text>
//   W <name> <dtype F16|F32> <ne0,ne1,...> <bytes> <k> (<archiv> <mitglied> <bytes>)*k     -- ne in ggml-Reihenfolge
// Gewichte: f32 = 0 -> Matrizen bleiben F16 (ggml-cpu b13146 rechnet sie mit float32-Aktivierungen, vec_dot_f16_f32); f32 = 1 -> alle
// Gewichte beim Laden nach F32 (Rechnung in float32 wie die Gegenprobe in transformers). Faltungskerne, Normen, Biases und
// Positionen sind immer F32 (Faltung über im2col in F32).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "uds7_intern.h"

#ifdef _WIN32
#define U7M_EXPORT extern "C" __declspec(dllexport)
#else
#define U7M_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

struct G {
    bool da = false;
    decltype(&ggml_init) init = nullptr;
    decltype(&ggml_free) free_ctx = nullptr;
    decltype(&ggml_new_tensor) new_tensor = nullptr;
    decltype(&ggml_set_name) set_name = nullptr;
    decltype(&ggml_set_input) set_input = nullptr;
    decltype(&ggml_set_output) set_output = nullptr;
    decltype(&ggml_im2col) im2col = nullptr;
    decltype(&ggml_mul_mat) mul_mat = nullptr;
    decltype(&ggml_add) add = nullptr;
    decltype(&ggml_mul) mul = nullptr;
    decltype(&ggml_gelu_erf) gelu_erf = nullptr;
    decltype(&ggml_norm) norm = nullptr;
    decltype(&ggml_soft_max_ext) soft_max_ext = nullptr;
    decltype(&ggml_permute) permute = nullptr;
    decltype(&ggml_cont) cont = nullptr;
    decltype(&ggml_reshape_2d) reshape_2d = nullptr;
    decltype(&ggml_reshape_3d) reshape_3d = nullptr;
    decltype(&ggml_transpose) transpose = nullptr;
    decltype(&ggml_get_rows) get_rows = nullptr;
    decltype(&ggml_cpy) cpy = nullptr;
    decltype(&ggml_view_2d) view_2d = nullptr;
    decltype(&ggml_new_graph_custom) new_graph_custom = nullptr;
    decltype(&ggml_build_forward_expand) build_forward_expand = nullptr;
    decltype(&ggml_tensor_overhead) tensor_overhead = nullptr;
    decltype(&ggml_graph_overhead_custom) graph_overhead_custom = nullptr;
    decltype(&ggml_nbytes) nbytes = nullptr;
    decltype(&ggml_fp16_to_fp32_row) fp16_to_fp32_row = nullptr;
    decltype(&ggml_backend_alloc_ctx_tensors_from_buft) alloc_ctx_tensors_from_buft = nullptr;
    decltype(&ggml_gallocr_new) gallocr_new = nullptr;
    decltype(&ggml_gallocr_alloc_graph) gallocr_alloc_graph = nullptr;
    decltype(&ggml_gallocr_free) gallocr_free = nullptr;
    decltype(&ggml_backend_graph_compute) graph_compute = nullptr;
    decltype(&ggml_backend_dev_by_type) dev_by_type = nullptr;
    decltype(&ggml_backend_dev_init) dev_init = nullptr;
    decltype(&ggml_backend_dev_backend_reg) dev_backend_reg = nullptr;
    decltype(&ggml_backend_reg_get_proc_address) reg_get_proc_address = nullptr;
    decltype(&ggml_backend_free) backend_free = nullptr;
    decltype(&ggml_backend_get_default_buffer_type) default_buffer_type = nullptr;
    decltype(&ggml_backend_buffer_free) buffer_free = nullptr;
    decltype(&ggml_backend_buffer_is_host) buffer_is_host = nullptr;
    decltype(&ggml_backend_tensor_set) tensor_set = nullptr;
    decltype(&ggml_backend_tensor_get) tensor_get = nullptr;
    // Kartenweg (Medienfassung 3)
    decltype(&ggml_backend_dev_count) dev_count = nullptr;
    decltype(&ggml_backend_dev_get) dev_get = nullptr;
    decltype(&ggml_backend_dev_type) dev_type = nullptr;
    decltype(&ggml_backend_supports_op) supports_op = nullptr;
    decltype(&ggml_graph_n_nodes) graph_n_nodes = nullptr;
    decltype(&ggml_graph_node) graph_node = nullptr;
    decltype(&ggml_op_desc) op_desc = nullptr;
    decltype(&ggml_gallocr_get_buffer_size) gallocr_buffer_size = nullptr;
};
G g;
std::mutex g_g_sperre;

// Karten-Genauigkeit: jede Matrixmultiplikation verlangt einen F32-Akkumulator (ggml_prec_set_acc). Ohne diese Angabe
// rechnet ggml-cuda F16-Gewichte über cuBLAS mit F16-Akkumulator (CUBLAS_COMPUTE_16F); in der Karten-Reihe vom 20.12.2026
// wich der Whisper-Kodierer in der f16-Fassung dadurch um rel 0.49 ab. Auf der CPU ändert die Angabe nichts.
decltype(&ggml_mul_mat) g_mul_mat_roh = nullptr;
bool (*g_prec_set_acc)(ggml_tensor *, enum ggml_prec) = nullptr;
ggml_tensor * g_mul_mat_f32acc(ggml_context * c, ggml_tensor * a, ggml_tensor * b) {
    ggml_tensor * y = g_mul_mat_roh(c, a, b);
    if (y && g_prec_set_acc) g_prec_set_acc(y, GGML_PREC_F32);
    return y;
}

bool g_binden(std::string & grund) {
    std::lock_guard<std::mutex> l(g_g_sperre);
    if (g.da) return true;
    bool gut = true;
#define HOLE(feld, name)                                                         \
    g.feld = reinterpret_cast<decltype(g.feld)>(u7g_intern_sym(name));            \
    if (!g.feld) {                                                               \
        grund += std::string(grund.empty() ? "" : ", ") + name;                  \
        gut = false;                                                             \
    }
    HOLE(init, "ggml_init") HOLE(free_ctx, "ggml_free") HOLE(new_tensor, "ggml_new_tensor") HOLE(set_name, "ggml_set_name")
    HOLE(set_input, "ggml_set_input") HOLE(set_output, "ggml_set_output") HOLE(im2col, "ggml_im2col") HOLE(mul_mat, "ggml_mul_mat")
    HOLE(add, "ggml_add") HOLE(mul, "ggml_mul") HOLE(gelu_erf, "ggml_gelu_erf") HOLE(norm, "ggml_norm")
    HOLE(soft_max_ext, "ggml_soft_max_ext") HOLE(permute, "ggml_permute") HOLE(cont, "ggml_cont") HOLE(reshape_2d, "ggml_reshape_2d")
    HOLE(reshape_3d, "ggml_reshape_3d") HOLE(transpose, "ggml_transpose") HOLE(get_rows, "ggml_get_rows") HOLE(cpy, "ggml_cpy")
    HOLE(view_2d, "ggml_view_2d") HOLE(new_graph_custom, "ggml_new_graph_custom") HOLE(build_forward_expand, "ggml_build_forward_expand")
    HOLE(tensor_overhead, "ggml_tensor_overhead") HOLE(graph_overhead_custom, "ggml_graph_overhead_custom") HOLE(nbytes, "ggml_nbytes")
    HOLE(fp16_to_fp32_row, "ggml_fp16_to_fp32_row") HOLE(alloc_ctx_tensors_from_buft, "ggml_backend_alloc_ctx_tensors_from_buft")
    HOLE(gallocr_new, "ggml_gallocr_new") HOLE(gallocr_alloc_graph, "ggml_gallocr_alloc_graph") HOLE(gallocr_free, "ggml_gallocr_free")
    HOLE(graph_compute, "ggml_backend_graph_compute") HOLE(dev_by_type, "ggml_backend_dev_by_type") HOLE(dev_init, "ggml_backend_dev_init")
    HOLE(dev_backend_reg, "ggml_backend_dev_backend_reg") HOLE(reg_get_proc_address, "ggml_backend_reg_get_proc_address")
    HOLE(backend_free, "ggml_backend_free") HOLE(default_buffer_type, "ggml_backend_get_default_buffer_type")
    HOLE(buffer_free, "ggml_backend_buffer_free") HOLE(buffer_is_host, "ggml_backend_buffer_is_host")
    HOLE(tensor_set, "ggml_backend_tensor_set") HOLE(tensor_get, "ggml_backend_tensor_get")
    HOLE(dev_count, "ggml_backend_dev_count") HOLE(dev_get, "ggml_backend_dev_get") HOLE(dev_type, "ggml_backend_dev_type")
    HOLE(supports_op, "ggml_backend_supports_op") HOLE(graph_n_nodes, "ggml_graph_n_nodes") HOLE(graph_node, "ggml_graph_node")
    HOLE(op_desc, "ggml_op_desc") HOLE(gallocr_buffer_size, "ggml_gallocr_get_buffer_size")
#undef HOLE
    if (!gut) {
        grund = "ggml-Funktionen fehlen (u7g_oeffnen vorher? Fassung b13146?): " + grund;
        return false;
    }
    g_prec_set_acc = reinterpret_cast<decltype(g_prec_set_acc)>(u7g_intern_sym("ggml_prec_set_acc"));
    g_mul_mat_roh = g.mul_mat;
    g.mul_mat = g_mul_mat_f32acc;
    g.da = true;
    return true;
}

std::vector<std::string> felder(const std::string & zeile) {
    std::vector<std::string> f;
    size_t a = 0;
    for (size_t b; (b = zeile.find('\t', a)) != std::string::npos; a = b + 1) f.push_back(zeile.substr(a, b - a));
    f.push_back(zeile.substr(a));
    return f;
}

bool zahl(const std::string & s, int64_t & aus) {
    if (s.empty()) return false;
    char * ende = nullptr;
    long long v = std::strtoll(s.c_str(), &ende, 10);
    if (!ende || *ende != '\0' || v < 0) return false;
    aus = v;
    return true;
}

struct Teil {
    std::string archiv, mitglied;
    uint64_t bytes = 0;
};

struct PlanTensor {
    std::string name;
    ggml_type typ = GGML_TYPE_F16;
    std::vector<int64_t> ne;
    uint64_t bytes = 0;
    std::vector<Teil> teile;
};

struct Schicht {
    ggml_tensor *ln1_w = nullptr, *ln1_b = nullptr, *q_w = nullptr, *q_b = nullptr, *k_w = nullptr, *v_w = nullptr, *v_b = nullptr,
                *o_w = nullptr, *o_b = nullptr;
    ggml_tensor *xln_w = nullptr, *xln_b = nullptr, *xq_w = nullptr, *xq_b = nullptr, *xk_w = nullptr, *xv_w = nullptr, *xv_b = nullptr,
                *xo_w = nullptr, *xo_b = nullptr;   // nur Dekodierer: Kreuzaufmerksamkeit
    ggml_tensor *ln2_w = nullptr, *ln2_b = nullptr, *fc1_w = nullptr, *fc1_b = nullptr, *fc2_w = nullptr, *fc2_b = nullptr;
    ggml_tensor *xk = nullptr, *xv = nullptr;   // vorgerechnete K/V der Kreuzaufmerksamkeit [d, n_audio]
};

struct Whisper {
    int64_t n_mels = 0, d = 0, n_kopf = 0, n_kod = 0, n_dek = 0, n_vocab = 0, n_audio = 0, n_text = 0;
    int faeden = 4, geraet = -1;
    bool f32 = false;
    uint64_t rechenpuffer = 0;
    ggml_backend_t backend = nullptr;
    ggml_context * ctx_w = nullptr;
    ggml_backend_buffer_t puffer_w = nullptr;
    ggml_gallocr_t galloc = nullptr;
    std::vector<uint8_t> meta;
    std::unordered_map<std::string, ggml_tensor *> t;
    ggml_tensor *conv1_w = nullptr, *conv1_b = nullptr, *conv2_w = nullptr, *conv2_b = nullptr, *kod_pos = nullptr, *kod_ln_w = nullptr,
                *kod_ln_b = nullptr, *tok = nullptr, *dek_pos = nullptr, *dek_ln_w = nullptr, *dek_ln_b = nullptr;
    std::vector<Schicht> kod, dek;
    bool kodiert = false;
    double lade_s = 0, lese_s = 0;
    uint64_t bytes_gelesen = 0;
    ~Whisper() {
        if (galloc) g.gallocr_free(galloc);
        if (puffer_w) g.buffer_free(puffer_w);
        if (ctx_w) g.free_ctx(ctx_w);
        if (backend) g.backend_free(backend);
    }
};

constexpr int GRAPH_KNOTEN = 16384;
constexpr float LN_EPS = 1e-5f;

double jetzt() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

ggml_context * graph_kontext(Whisper * w) {
    const size_t n = g.tensor_overhead() * GRAPH_KNOTEN + g.graph_overhead_custom(GRAPH_KNOTEN, false);
    w->meta.resize(n);
    ggml_init_params p = {n, w->meta.data(), true};
    return g.init(p);
}

ggml_tensor * ln(ggml_context * c, ggml_tensor * x, ggml_tensor * gw, ggml_tensor * gb) {
    return g.add(c, g.mul(c, g.norm(c, x, LN_EPS), gw), gb);
}

ggml_tensor * linear(ggml_context * c, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    ggml_tensor * y = g.mul_mat(c, w, x);
    return b ? g.add(c, y, b) : y;
}

// Aufmerksamkeit: q [d, nq], k/v [d, nk] -> [d, nq]; maske [nk, nq] oder nullptr
ggml_tensor * aufmerksamkeit(ggml_context * c, Whisper * w, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * maske) {
    const int64_t hd = w->d / w->n_kopf, H = w->n_kopf, nq = q->ne[1], nk = k->ne[1];
    ggml_tensor * Q = g.cont(c, g.permute(c, g.reshape_3d(c, q, hd, H, nq), 0, 2, 1, 3));   // [hd, nq, H]
    ggml_tensor * K = g.cont(c, g.permute(c, g.reshape_3d(c, k, hd, H, nk), 0, 2, 1, 3));   // [hd, nk, H]
    ggml_tensor * KQ = g.mul_mat(c, K, Q);                                                    // [nk, nq, H]
    KQ = g.soft_max_ext(c, KQ, maske, 1.0f / std::sqrt(float(hd)), 0.0f);
    ggml_tensor * Vt = g.cont(c, g.permute(c, g.reshape_3d(c, v, hd, H, nk), 1, 2, 0, 3));  // [nk, hd, H]
    ggml_tensor * KQV = g.mul_mat(c, Vt, KQ);                                                 // [hd, nq, H]
    return g.reshape_2d(c, g.cont(c, g.permute(c, KQV, 0, 2, 1, 3)), w->d, nq);              // [d, nq]
}

// Faltung 1D wie ggml_conv_1d, aber im2col in F32 (Kern F32): x [L, IC] -> [OL, OC]
ggml_tensor * faltung(ggml_context * c, ggml_tensor * kern, ggml_tensor * x, int s, int p) {
    ggml_tensor * im = g.im2col(c, kern, x, s, 0, p, 0, 1, 0, false, GGML_TYPE_F32);   // [IC*K, OL, N]
    ggml_tensor * y = g.mul_mat(c, g.reshape_2d(c, im, im->ne[0], im->ne[2] * im->ne[1]),
                                g.reshape_2d(c, kern, kern->ne[0] * kern->ne[1], kern->ne[2]));   // [N*OL, OC]
    y = g.reshape_3d(c, y, im->ne[1], im->ne[2], kern->ne[2]);                                    // [OL, N, OC]
    return g.cont(c, g.permute(c, y, 0, 2, 1, 3));                                                // [OL, OC, N]
}

bool rechnen(Whisper * w, ggml_cgraph * gf, std::string & grund) {
    // Auf der Karte vorher jeden Knoten prüfen: eine fehlende Operation wird mit Namen gemeldet statt im Backend abzubrechen
    if (w->geraet >= 0) {
        for (int i = 0; i < g.graph_n_nodes(gf); ++i) {
            ggml_tensor * k = g.graph_node(gf, i);
            if (!g.supports_op(w->backend, k)) {
                grund = std::string("Karte kann ") + g.op_desc(k) + " nicht rechnen (Knoten " + std::to_string(i) + ")";
                return false;
            }
        }
    }
    if (!g.gallocr_alloc_graph(w->galloc, gf)) {
        grund = "Rechenpuffer nicht belegbar (ggml_gallocr_alloc_graph)";
        return false;
    }
    w->rechenpuffer = std::max<uint64_t>(w->rechenpuffer, g.gallocr_buffer_size(w->galloc, 0));
    return true;
}

// Gerät wählen: geraet < 0 CPU, sonst die Karte mit dieser Nummer unter den GPU-Geräten (wie u7g_medien_laden)
ggml_backend_dev_t geraet_waehlen(int geraet, std::string & grund) {
    if (geraet < 0) {
        ggml_backend_dev_t dev = g.dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!dev) grund = "CPU-Backend nicht verfügbar (ggml-cpu im Ordner?)";
        return dev;
    }
    int n = 0;
    for (size_t i = 0; i < g.dev_count(); ++i) {
        ggml_backend_dev_t d = g.dev_get(i);
        if (g.dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        if (n++ == geraet) return d;
    }
    grund = "Karte " + std::to_string(geraet) + " nicht gefunden (" + std::to_string(n) + " GPU-Geräte; ggml-cuda im Ordner?)";
    return nullptr;
}

bool compute(Whisper * w, ggml_cgraph * gf, std::string & grund) {
    ggml_status s = g.graph_compute(w->backend, gf);
    if (s != GGML_STATUS_SUCCESS) {
        grund = "ggml_backend_graph_compute: Status " + std::to_string(int(s));
        return false;
    }
    return true;
}

ggml_tensor * hole(Whisper * w, const std::string & name, std::vector<std::string> & fehlt) {
    auto it = w->t.find(name);
    if (it == w->t.end()) {
        fehlt.push_back(name);
        return nullptr;
    }
    return it->second;
}

// erwartete Form (ggml-Reihenfolge) je Name aus den Kopfzahlen; leer = unbekannter Name
std::vector<int64_t> soll_form(const Whisper * w, const std::string & n) {
    const int64_t d = w->d;
    auto endet = [&](const char * s) {
        const size_t k = std::strlen(s);
        return n.size() >= k && n.compare(n.size() - k, k, s) == 0;
    };
    if (n == "model.encoder.conv1.weight") return {3, w->n_mels, d};
    if (n == "model.encoder.conv2.weight") return {3, d, d};
    if (n == "model.encoder.embed_positions.weight") return {d, w->n_audio};
    if (n == "model.decoder.embed_positions.weight") return {d, w->n_text};
    if (n == "model.decoder.embed_tokens.weight") return {d, w->n_vocab};
    if (endet("fc1.weight")) return {d, 4 * d};
    if (endet("fc2.weight")) return {4 * d, d};
    if (endet("fc1.bias")) return {4 * d};
    if (endet("_proj.weight")) return {d, d};
    if (endet(".bias") || endet("norm.weight")) return {d};
    return {};
}

bool plan_lesen(Whisper * w, const char * text, std::vector<PlanTensor> & aus, std::string & grund) {
    std::istringstream ein(text ? text : "");
    std::string zeile;
    bool kopf = false;
    while (std::getline(ein, zeile)) {
        if (!zeile.empty() && zeile.back() == '\r') zeile.pop_back();
        if (zeile.empty()) continue;
        auto f = felder(zeile);
        if (f[0] == "K") {
            int64_t v[8];
            if (f.size() != 9) { grund = "Planzeile K: 8 Zahlen erwartet"; return false; }
            for (int i = 0; i < 8; ++i)
                if (!zahl(f[1 + i], v[i]) || v[i] <= 0) { grund = "Planzeile K: Zahl " + std::to_string(i + 1) + " ungültig"; return false; }
            w->n_mels = v[0]; w->d = v[1]; w->n_kopf = v[2]; w->n_kod = v[3]; w->n_dek = v[4]; w->n_vocab = v[5]; w->n_audio = v[6];
            w->n_text = v[7];
            if (w->d % w->n_kopf != 0) { grund = "Planzeile K: d_model nicht durch n_kopf teilbar"; return false; }
            kopf = true;
            continue;
        }
        if (f[0] != "W" || f.size() < 6) { grund = "Planzeile unbekannt: " + zeile.substr(0, 80); return false; }
        PlanTensor p;
        p.name = f[1];
        if (f[2] == "F16") p.typ = GGML_TYPE_F16;
        else if (f[2] == "F32") p.typ = GGML_TYPE_F32;
        else { grund = p.name + ": dtype " + f[2] + " (nur F16/F32)"; return false; }
        {
            std::string s = f[3];
            size_t a = 0;
            for (size_t b;; a = b + 1) {
                b = s.find(',', a);
                int64_t v = 0;
                if (!zahl(s.substr(a, b == std::string::npos ? std::string::npos : b - a), v) || v <= 0) {
                    grund = p.name + ": Form " + s + " ungültig";
                    return false;
                }
                p.ne.push_back(v);
                if (b == std::string::npos) break;
            }
            if (p.ne.size() > 4) { grund = p.name + ": mehr als 4 Achsen"; return false; }
        }
        int64_t bytes = 0, k = 0;
        if (!zahl(f[4], bytes) || !zahl(f[5], k) || k < 1 || f.size() != size_t(6 + 3 * k)) {
            grund = p.name + ": Bytes/Teile ungültig";
            return false;
        }
        p.bytes = uint64_t(bytes);
        uint64_t summe = 0;
        for (int64_t i = 0; i < k; ++i) {
            Teil t;
            int64_t b = 0;
            t.archiv = f[6 + 3 * i];
            t.mitglied = f[7 + 3 * i];
            if (!zahl(f[8 + 3 * i], b)) { grund = p.name + ": Teilbytes ungültig"; return false; }
            t.bytes = uint64_t(b);
            summe += t.bytes;
            p.teile.push_back(t);
        }
        int64_t elemente = 1;
        for (int64_t v : p.ne) elemente *= v;
        const uint64_t soll = uint64_t(elemente) * (p.typ == GGML_TYPE_F16 ? 2 : 4);
        if (summe != p.bytes || soll != p.bytes) {
            grund = p.name + ": Bytes " + std::to_string(p.bytes) + " passen nicht (Form " + std::to_string(soll) + ", Teile " +
                    std::to_string(summe) + ")";
            return false;
        }
        aus.push_back(std::move(p));
    }
    if (!kopf) { grund = "Plan ohne Zeile K"; return false; }
    return true;
}

// Tensor im Gewichtskontext anlegen: Matrizen F16 bleiben F16 (außer f32), alles übrige F32
ggml_tensor * anlegen(Whisper * w, const PlanTensor & p) {
    const bool matrix = p.ne.size() == 2 && p.name.find("embed_positions") == std::string::npos;
    const ggml_type ziel = (matrix && !w->f32) ? p.typ : GGML_TYPE_F32;
    ggml_tensor * t = g.new_tensor(w->ctx_w, ziel, int(p.ne.size()), p.ne.data());
    g.set_name(t, p.name.substr(0, GGML_MAX_NAME - 1).c_str());
    return t;
}

}  // namespace

// Laden: Plan (K + W-Zeilen), faeden (CPU), f32 (0: Matrizen F16, 1: alles F32), geraet (< 0 CPU, sonst die Karte mit dieser Nummer
// unter den GPU-Geräten, Medienfassung 3); Rückgabe Handle > 0 oder < 0 (u7g_fehler)
U7M_EXPORT int64_t u7g_whisper_laden_geraet(const char * plan, int faeden, int f32, int geraet) {
    std::string grund;
    if (!g_binden(grund)) {
        u7g_intern_fehler(grund);
        return -1;
    }
    const double t0 = jetzt();
    auto * w = new Whisper();
    w->faeden = faeden > 0 ? faeden : 4;
    w->f32 = f32 != 0;
    w->geraet = geraet < 0 ? -1 : geraet;
    std::vector<PlanTensor> plan_t;
    if (!plan_lesen(w, plan, plan_t, grund)) {
        u7g_intern_fehler("Whisper-Plan: " + grund);
        delete w;
        return -2;
    }
    // Namen und Formen gegen die Kopfzahlen prüfen, alle Abweichungen in einem Lauf sammeln
    std::vector<std::string> befunde;
    for (const auto & p : plan_t) {
        auto s = soll_form(w, p.name);
        if (s.empty()) befunde.push_back(p.name + " unbekannt");
        else if (s != p.ne) befunde.push_back(p.name + " Form");
    }
    if (!befunde.empty()) {
        std::string t;
        for (size_t i = 0; i < befunde.size() && i < 8; ++i) t += (i ? ", " : "") + befunde[i];
        u7g_intern_fehler("Whisper-Plan: " + std::to_string(befunde.size()) + " Tensoren passen nicht zu K (" + t + ")");
        delete w;
        return -3;
    }
    ggml_backend_dev_t dev = geraet_waehlen(w->geraet, grund);
    w->backend = dev ? g.dev_init(dev, nullptr) : nullptr;
    if (!w->backend) {
        u7g_intern_fehler("Whisper: " + (grund.empty() ? std::string("Backend nicht startbar") : grund));
        delete w;
        return -4;
    }
    if (auto * reg = w->geraet < 0 ? g.dev_backend_reg(dev) : nullptr) {
        auto setzen = reinterpret_cast<ggml_backend_set_n_threads_t>(g.reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
        if (setzen) setzen(w->backend, w->faeden);
    }
    const size_t n_t = plan_t.size() + 2 * size_t(64);
    ggml_init_params p = {g.tensor_overhead() * (n_t + 16), nullptr, true};
    w->ctx_w = g.init(p);
    std::vector<ggml_tensor *> ziel(plan_t.size());
    for (size_t i = 0; i < plan_t.size(); ++i) {
        ziel[i] = anlegen(w, plan_t[i]);
        w->t[plan_t[i].name] = ziel[i];
    }
    std::vector<std::string> fehlt;
    w->conv1_w = hole(w, "model.encoder.conv1.weight", fehlt);
    w->conv1_b = hole(w, "model.encoder.conv1.bias", fehlt);
    w->conv2_w = hole(w, "model.encoder.conv2.weight", fehlt);
    w->conv2_b = hole(w, "model.encoder.conv2.bias", fehlt);
    w->kod_pos = hole(w, "model.encoder.embed_positions.weight", fehlt);
    w->kod_ln_w = hole(w, "model.encoder.layer_norm.weight", fehlt);
    w->kod_ln_b = hole(w, "model.encoder.layer_norm.bias", fehlt);
    w->tok = hole(w, "model.decoder.embed_tokens.weight", fehlt);
    w->dek_pos = hole(w, "model.decoder.embed_positions.weight", fehlt);
    w->dek_ln_w = hole(w, "model.decoder.layer_norm.weight", fehlt);
    w->dek_ln_b = hole(w, "model.decoder.layer_norm.bias", fehlt);
    for (int teil = 0; teil < 2; ++teil) {
        const int64_t n = teil == 0 ? w->n_kod : w->n_dek;
        auto & liste = teil == 0 ? w->kod : w->dek;
        liste.resize(size_t(n));
        for (int64_t i = 0; i < n; ++i) {
            const std::string v = std::string(teil == 0 ? "model.encoder" : "model.decoder") + ".layers." + std::to_string(i) + ".";
            Schicht & s = liste[size_t(i)];
            s.ln1_w = hole(w, v + "self_attn_layer_norm.weight", fehlt);
            s.ln1_b = hole(w, v + "self_attn_layer_norm.bias", fehlt);
            s.q_w = hole(w, v + "self_attn.q_proj.weight", fehlt);
            s.q_b = hole(w, v + "self_attn.q_proj.bias", fehlt);
            s.k_w = hole(w, v + "self_attn.k_proj.weight", fehlt);
            s.v_w = hole(w, v + "self_attn.v_proj.weight", fehlt);
            s.v_b = hole(w, v + "self_attn.v_proj.bias", fehlt);
            s.o_w = hole(w, v + "self_attn.out_proj.weight", fehlt);
            s.o_b = hole(w, v + "self_attn.out_proj.bias", fehlt);
            s.ln2_w = hole(w, v + "final_layer_norm.weight", fehlt);
            s.ln2_b = hole(w, v + "final_layer_norm.bias", fehlt);
            s.fc1_w = hole(w, v + "fc1.weight", fehlt);
            s.fc1_b = hole(w, v + "fc1.bias", fehlt);
            s.fc2_w = hole(w, v + "fc2.weight", fehlt);
            s.fc2_b = hole(w, v + "fc2.bias", fehlt);
            if (teil == 1) {
                s.xln_w = hole(w, v + "encoder_attn_layer_norm.weight", fehlt);
                s.xln_b = hole(w, v + "encoder_attn_layer_norm.bias", fehlt);
                s.xq_w = hole(w, v + "encoder_attn.q_proj.weight", fehlt);
                s.xq_b = hole(w, v + "encoder_attn.q_proj.bias", fehlt);
                s.xk_w = hole(w, v + "encoder_attn.k_proj.weight", fehlt);
                s.xv_w = hole(w, v + "encoder_attn.v_proj.weight", fehlt);
                s.xv_b = hole(w, v + "encoder_attn.v_proj.bias", fehlt);
                s.xo_w = hole(w, v + "encoder_attn.out_proj.weight", fehlt);
                s.xo_b = hole(w, v + "encoder_attn.out_proj.bias", fehlt);
                const int64_t ne[2] = {w->d, w->n_audio};
                s.xk = g.new_tensor(w->ctx_w, GGML_TYPE_F32, 2, ne);
                s.xv = g.new_tensor(w->ctx_w, GGML_TYPE_F32, 2, ne);
            }
        }
    }
    if (!fehlt.empty()) {
        std::string t;
        for (size_t i = 0; i < fehlt.size() && i < 8; ++i) t += (i ? ", " : "") + fehlt[i];
        u7g_intern_fehler("Whisper-Plan: " + std::to_string(fehlt.size()) + " Tensoren fehlen (" + t + ")");
        delete w;
        return -5;
    }
    ggml_backend_buffer_type_t buft = g.default_buffer_type(w->backend);
    w->puffer_w = g.alloc_ctx_tensors_from_buft(w->ctx_w, buft);
    if (!w->puffer_w) {
        u7g_intern_fehler("Whisper: Gewichtspuffer nicht belegbar");
        delete w;
        return -6;
    }
    // Lesen: je Faden ein Leser; Quelle in einen Zwischenpuffer, dann (F16 -> F32 wenn nötig) in den ggml-Tensor
    const double t_lesen = jetzt();
    std::atomic<size_t> naechster{0};
    std::atomic<uint64_t> gelesen{0};
    std::mutex fehler_sperre;
    std::string erster_fehler;
    const bool host = g.buffer_is_host(w->puffer_w);
    auto arbeit = [&]() {
        void * leser = u7g_intern_leser_neu();
        std::vector<uint8_t> roh;
        std::vector<float> f;
        for (size_t i; (i = naechster.fetch_add(1)) < plan_t.size();) {
            const PlanTensor & pt = plan_t[i];
            ggml_tensor * t = ziel[i];
            const bool direkt = host && t->type == pt.typ;
            uint8_t * z = nullptr;
            if (direkt) z = static_cast<uint8_t *>(t->data);
            else {
                roh.resize(pt.bytes);
                z = roh.data();
            }
            std::string grund_l;
            uint64_t pos = 0;
            bool gut = true;
            for (const Teil & teil : pt.teile) {
                if (u7g_intern_lesen(leser, teil.archiv, teil.mitglied, z + pos, size_t(teil.bytes), grund_l) != 0) {
                    gut = false;
                    break;
                }
                pos += teil.bytes;
            }
            if (!gut) {
                std::lock_guard<std::mutex> l(fehler_sperre);
                if (erster_fehler.empty()) erster_fehler = pt.name + ": " + grund_l;
                naechster.store(plan_t.size());
                break;
            }
            if (!direkt) {
                if (t->type == GGML_TYPE_F32 && pt.typ == GGML_TYPE_F16) {
                    const int64_t n = int64_t(pt.bytes / 2);
                    f.resize(size_t(n));
                    g.fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(roh.data()), f.data(), n);
                    g.tensor_set(t, f.data(), 0, size_t(n) * 4);
                } else if (t->type == pt.typ) {
                    g.tensor_set(t, roh.data(), 0, pt.bytes);
                } else {
                    std::lock_guard<std::mutex> l(fehler_sperre);
                    if (erster_fehler.empty()) erster_fehler = pt.name + ": Typwandlung nicht gebaut";
                    naechster.store(plan_t.size());
                    break;
                }
            }
            gelesen += pt.bytes;
        }
        u7g_intern_leser_frei(leser);
    };
    {
        const int n = std::max(1, std::min<int>(w->faeden, int(plan_t.size())));
        std::vector<std::thread> f;
        for (int i = 0; i < n; ++i) f.emplace_back(arbeit);
        for (auto & x : f) x.join();
    }
    if (!erster_fehler.empty()) {
        u7g_intern_fehler("Whisper laden: " + erster_fehler);
        delete w;
        return -7;
    }
    w->lese_s = jetzt() - t_lesen;
    w->bytes_gelesen = gelesen.load();
    w->galloc = g.gallocr_new(buft);
    w->lade_s = jetzt() - t0;
    return reinterpret_cast<int64_t>(w);
}

// Laden wie bisher (Fassung 19): immer CPU
U7M_EXPORT int64_t u7g_whisper_laden(const char * plan, int faeden, int f32) { return u7g_whisper_laden_geraet(plan, faeden, f32, -1); }

// Kodieren: mel [n_mels][n_frames] float32 (n_frames = 2 * n_audio); aus [n_audio][d] float32 (aus_n Werte, darf nullptr sein).
// Rechnet zugleich K/V der Kreuzaufmerksamkeit aller Dekodiererschichten vor. 0 = gut.
U7M_EXPORT int u7g_whisper_kodieren(int64_t h, const float * mel, int n_mels, int n_frames, float * aus, int64_t aus_n) {
    auto * w = reinterpret_cast<Whisper *>(h);
    std::string grund;
    if (n_mels != w->n_mels || n_frames != 2 * w->n_audio) {
        u7g_intern_fehler("Whisper kodieren: Merkmale " + std::to_string(n_mels) + " x " + std::to_string(n_frames) + " statt " +
                          std::to_string(w->n_mels) + " x " + std::to_string(2 * w->n_audio));
        return -1;
    }
    if (aus && aus_n != w->n_audio * w->d) {
        u7g_intern_fehler("Whisper kodieren: Ausgabe braucht " + std::to_string(w->n_audio * w->d) + " Werte");
        return -1;
    }
    ggml_context * c = graph_kontext(w);
    ggml_cgraph * gf = g.new_graph_custom(c, GRAPH_KNOTEN, false);
    const int64_t ne_mel[2] = {n_frames, n_mels};
    ggml_tensor * m = g.new_tensor(c, GGML_TYPE_F32, 2, ne_mel);
    g.set_name(m, "mel");
    g.set_input(m);
    ggml_tensor * x = faltung(c, w->conv1_w, m, 1, 1);                                    // [3000, d]
    x = g.gelu_erf(c, g.add(c, x, g.reshape_2d(c, w->conv1_b, 1, w->d)));
    x = faltung(c, w->conv2_w, x, 2, 1);                                                  // [1500, d]
    x = g.gelu_erf(c, g.add(c, x, g.reshape_2d(c, w->conv2_b, 1, w->d)));
    x = g.add(c, g.cont(c, g.transpose(c, x)), w->kod_pos);                               // [d, 1500]
    for (const Schicht & s : w->kod) {
        ggml_tensor * hh = ln(c, x, s.ln1_w, s.ln1_b);
        ggml_tensor * a = aufmerksamkeit(c, w, linear(c, hh, s.q_w, s.q_b), linear(c, hh, s.k_w, nullptr), linear(c, hh, s.v_w, s.v_b),
                                         nullptr);
        x = g.add(c, x, linear(c, a, s.o_w, s.o_b));
        hh = ln(c, x, s.ln2_w, s.ln2_b);
        x = g.add(c, x, linear(c, g.gelu_erf(c, linear(c, hh, s.fc1_w, s.fc1_b)), s.fc2_w, s.fc2_b));
    }
    x = ln(c, x, w->kod_ln_w, w->kod_ln_b);
    g.set_name(x, "kodiert");
    g.set_output(x);
    g.build_forward_expand(gf, x);
    for (const Schicht & s : w->dek) {
        g.build_forward_expand(gf, g.cpy(c, linear(c, x, s.xk_w, nullptr), s.xk));
        g.build_forward_expand(gf, g.cpy(c, linear(c, x, s.xv_w, s.xv_b), s.xv));
    }
    int r = 0;
    if (!rechnen(w, gf, grund)) r = -2;
    else {
        g.tensor_set(m, mel, 0, size_t(n_mels) * size_t(n_frames) * 4);
        if (!compute(w, gf, grund)) r = -3;
        else if (aus) g.tensor_get(x, aus, 0, size_t(aus_n) * 4);
    }
    g.free_ctx(c);
    if (r) u7g_intern_fehler("Whisper kodieren: " + grund);
    else w->kodiert = true;
    return r;
}

// Dekodieren: n Token ab Stelle 0 (ganze Folge, kausal), Logits nach aus: nur_letzte ? n_vocab : n * n_vocab Werte. 0 = gut.
U7M_EXPORT int u7g_whisper_dekodieren(int64_t h, const int32_t * ids, int n, float * aus, int64_t aus_n, int nur_letzte) {
    auto * w = reinterpret_cast<Whisper *>(h);
    std::string grund;
    if (!w->kodiert) {
        u7g_intern_fehler("Whisper dekodieren: vorher kodieren");
        return -1;
    }
    if (n < 1 || n > w->n_text) {
        u7g_intern_fehler("Whisper dekodieren: " + std::to_string(n) + " Token (1 bis " + std::to_string(w->n_text) + ")");
        return -1;
    }
    for (int i = 0; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= w->n_vocab) {
            u7g_intern_fehler("Whisper dekodieren: Token " + std::to_string(ids[i]) + " außerhalb des Vokabulars");
            return -1;
        }
    const int64_t soll = (nur_letzte ? 1 : n) * w->n_vocab;
    if (aus_n != soll) {
        u7g_intern_fehler("Whisper dekodieren: Ausgabe braucht " + std::to_string(soll) + " Werte");
        return -1;
    }
    ggml_context * c = graph_kontext(w);
    ggml_cgraph * gf = g.new_graph_custom(c, GRAPH_KNOTEN, false);
    const int64_t ne1[1] = {n};
    ggml_tensor * t_ids = g.new_tensor(c, GGML_TYPE_I32, 1, ne1);
    ggml_tensor * t_pos = g.new_tensor(c, GGML_TYPE_I32, 1, ne1);
    const int64_t ne_m[2] = {n, n};
    ggml_tensor * maske = g.new_tensor(c, GGML_TYPE_F32, 2, ne_m);
    g.set_input(t_ids);
    g.set_input(t_pos);
    g.set_input(maske);
    ggml_tensor * x = g.add(c, g.get_rows(c, w->tok, t_ids), g.get_rows(c, w->dek_pos, t_pos));   // [d, n]
    for (const Schicht & s : w->dek) {
        ggml_tensor * hh = ln(c, x, s.ln1_w, s.ln1_b);
        ggml_tensor * a = aufmerksamkeit(c, w, linear(c, hh, s.q_w, s.q_b), linear(c, hh, s.k_w, nullptr), linear(c, hh, s.v_w, s.v_b),
                                         maske);
        x = g.add(c, x, linear(c, a, s.o_w, s.o_b));
        hh = ln(c, x, s.xln_w, s.xln_b);
        a = aufmerksamkeit(c, w, linear(c, hh, s.xq_w, s.xq_b), s.xk, s.xv, nullptr);
        x = g.add(c, x, linear(c, a, s.xo_w, s.xo_b));
        hh = ln(c, x, s.ln2_w, s.ln2_b);
        x = g.add(c, x, linear(c, g.gelu_erf(c, linear(c, hh, s.fc1_w, s.fc1_b)), s.fc2_w, s.fc2_b));
    }
    x = ln(c, x, w->dek_ln_w, w->dek_ln_b);
    if (nur_letzte) x = g.view_2d(c, x, w->d, 1, x->nb[1], size_t(n - 1) * x->nb[1]);
    ggml_tensor * logits = g.mul_mat(c, w->tok, x);   // [n_vocab, n]
    g.set_output(logits);
    g.build_forward_expand(gf, logits);
    int r = 0;
    if (!rechnen(w, gf, grund)) r = -2;
    else {
        std::vector<int32_t> pos(static_cast<size_t>(n), 0);
        std::vector<float> mk(size_t(n) * size_t(n));
        for (int q = 0; q < n; ++q) {
            pos[size_t(q)] = q;
            for (int k = 0; k < n; ++k) mk[size_t(q) * size_t(n) + size_t(k)] = k <= q ? 0.0f : -INFINITY;
        }
        g.tensor_set(t_ids, ids, 0, size_t(n) * 4);
        g.tensor_set(t_pos, pos.data(), 0, size_t(n) * 4);
        g.tensor_set(maske, mk.data(), 0, mk.size() * 4);
        if (!compute(w, gf, grund)) r = -3;
        else g.tensor_get(logits, aus, 0, size_t(aus_n) * 4);
    }
    g.free_ctx(c);
    if (r) u7g_intern_fehler("Whisper dekodieren: " + grund);
    return r;
}

// Zahlen des geladenen Modells: lade_s, lese_s, bytes_gelesen, gewichte_bytes, faeden, f32, geraet, rechenpuffer_bytes (größter
// bisher belegter Rechenpuffer; n Werte, höchstens 8); Rückgabe Anzahl
U7M_EXPORT int u7g_whisper_zahlen(int64_t h, double * aus, int n) {
    auto * w = reinterpret_cast<Whisper *>(h);
    uint64_t gw = 0;
    for (ggml_tensor * t : [&]() {
             std::vector<ggml_tensor *> v;
             for (auto & kv : w->t) v.push_back(kv.second);
             return v;
         }())
        gw += g.nbytes(t);
    const double z[8] = {w->lade_s, w->lese_s, double(w->bytes_gelesen), double(gw), double(w->faeden), w->f32 ? 1.0 : 0.0,
                         double(w->geraet), double(w->rechenpuffer)};
    const int k = std::min(n, 8);
    for (int i = 0; i < k; ++i) aus[i] = z[i];
    return k;
}

U7M_EXPORT void u7g_whisper_freigeben(int64_t h) { delete reinterpret_cast<Whisper *>(h); }
