// Eigene Rechengraphen weiterer Bild-, Audio- und Videomodelle auf ggml (Medienfassung 2, Whisper auf der Karte ab 3): kein
// stable-diffusion.cpp, kein ComfyUI, kein Download.  „bild audio video
// rechenwege bauen“. Die Gewichte kommen wie
// beim Whisper-Weg (uds7_medien.cpp) über die UDiSCo-Bibliothek direkt aus den UDS7-Archiven in die ggml-Tensoren, ohne Zwischendatei.
//
// Allgemeiner Lader für alle Familien dieser Datei, ein Graph je Familie und Aufgabe:
//   vae_kl      dekodieren   Latente [1, C, h, w]   -> Bild [1, 3, 8h, 8w]   (diffusers AutoencoderKL.decode)
//   clip_text   kodieren     Token [n] (int32)      -> letzte Schicht [n, d] (transformers CLIPTextModel.last_hidden_state)
//   oobleck_vae dekodieren   Latente [1, C, L]      -> Audio [1, k, L * Hop] (diffusers AutoencoderOobleck.decode)
// Der Aufbau (Stufen, Schichten, Kanäle, Schrittweiten) folgt aus den Tensornamen und -formen; Python schreibt nur, was nicht in den
// Tensoren steht (Zeilen P: Kopfzahl, Aktivierung, Gruppen). Faltungen: conv_2d_direct / conv_3d_direct (kein im2col über das ganze
// Bild), 1D über im2col in F32 (wie Whisper), transponiert über ggml_conv_transpose_1d mit Zuschnitt der Polsterung.
//
// Plan (Zeilen, Felder mit Tabulator):
//   F <familie>
//   P <name> <zahl>                                     -- Kopfzahl, Aktivierung, Gruppen, Störung (nur Gegenprobe, siehe unten)
//   W <name> <F16|F32|BF16> <ne0,ne1,...> <bytes> <k> (<archiv> <mitglied> <bytes>)*k     -- ne in ggml-Reihenfolge
// Gewichte: BF16 immer nach F32 (ggml-cpu rundet bei BF16-Gewichten die Aktivierungen auf BF16); F16-Matrizen (2
// Achsen) bleiben mit f32 = 0 F16 (ggml-cpu rechnet sie mit float32-Aktivierungen), alles andere F32. Paare <x>.weight_g/<x>.weight_v
// (torch weight_norm, dim 0) rechnet der Lader einmal zu <x>.weight = v * g / ||v|| (Norm über alle Achsen außer der ersten).
// Gerät: geraet < 0 CPU, sonst die Karte mit dieser Nummer (erste GPU-Art = 0); vor dem Rechnen prüft der Host jeden Knoten mit
// ggml_backend_supports_op und nennt die erste nicht unterstützte Operation (kein Abbruch im Backend).
// Störung (P stoerung 1): je Familie ein absichtlich falscher Graph für die Gegenprobe (muss außerhalb der Toleranz liegen).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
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

// Fassung der Medien-Rechengraphen (unabhängig von u7g_fassung): 1 = Whisper (uds7_medien.cpp), 2 = vae_kl, clip_text, oobleck_vae
// und der allgemeine Lader dieser Datei, 3 = Whisper auf der Karte (u7g_whisper_laden_geraet, Zahlen mit Gerät und Rechenpuffer),
// 4 = F32-Akkumulator für jede Matrixmultiplikation (ggml_prec_set_acc, Karten-Genauigkeit), 5 = oobleck: transponierte Faltung auf
// der Karte als Matrixmultiplikation (transp_matmul)
constexpr int MEDIEN_FASSUNG = 5;

struct G2 {
    bool da = false;
#define F(n) decltype(&ggml_##n) n = nullptr;
    F(init) F(free) F(new_tensor) F(set_name) F(set_input) F(set_output) F(im2col) F(mul_mat)
    F(add) F(mul) F(div) F(sqr) F(sqrt) F(sin) F(exp) F(scale_bias) F(sum_rows) F(silu)
    F(gelu_quick) F(gelu_erf) F(tanh) F(norm) F(group_norm) F(rms_norm) F(soft_max_ext) F(permute) F(cont)
    F(reshape_2d) F(reshape_3d) F(reshape_4d) F(transpose) F(get_rows) F(cpy) F(view_2d) F(view_3d)
    F(view_4d) F(concat) F(clamp) F(repeat_4d) F(pad_ext) F(upscale) F(conv_2d_direct) F(conv_3d_direct) F(conv_transpose_1d)
    F(new_graph_custom) F(build_forward_expand) F(tensor_overhead) F(graph_overhead_custom) F(nbytes) F(nelements)
    F(fp16_to_fp32_row) F(graph_n_nodes) F(graph_node) F(op_desc)
    F(backend_alloc_ctx_tensors_from_buft) F(gallocr_new) F(gallocr_alloc_graph) F(gallocr_free) F(gallocr_get_buffer_size)
    F(backend_graph_compute) F(backend_dev_by_type) F(backend_dev_count) F(backend_dev_get) F(backend_dev_type)
    F(backend_dev_init) F(backend_dev_backend_reg) F(backend_reg_get_proc_address) F(backend_free)
    F(backend_get_default_buffer_type) F(backend_buffer_free) F(backend_buffer_is_host) F(backend_tensor_set)
    F(backend_tensor_get) F(backend_supports_op)
#undef F
};
G2 m;
std::mutex m_sperre;

// Karten-Genauigkeit wie in uds7_medien.cpp: jede Matrixmultiplikation verlangt einen F32-Akkumulator, sonst rechnet
// ggml-cuda F16-Gewichte über cuBLAS mit F16-Akkumulator (clip_vision f16 rel 3.6e-2 in der Karten-Reihe vom 20.12.2026).
decltype(&ggml_mul_mat) mul_mat_roh = nullptr;
bool (*prec_set_acc)(ggml_tensor *, enum ggml_prec) = nullptr;
ggml_tensor * mul_mat_f32acc(ggml_context * c, ggml_tensor * a, ggml_tensor * b) {
    ggml_tensor * y = mul_mat_roh(c, a, b);
    if (y && prec_set_acc) prec_set_acc(y, GGML_PREC_F32);
    return y;
}

bool binden(std::string & grund) {
    std::lock_guard<std::mutex> l(m_sperre);
    if (m.da) return true;
    bool gut = true;
#define H(n)                                                                   \
    m.n = reinterpret_cast<decltype(m.n)>(u7g_intern_sym("ggml_" #n));         \
    if (!m.n) {                                                                \
        grund += std::string(grund.empty() ? "" : ", ") + "ggml_" #n;         \
        gut = false;                                                           \
    }
    H(init) H(free) H(new_tensor) H(set_name) H(set_input) H(set_output) H(im2col) H(mul_mat)
    H(add) H(mul) H(div) H(sqr) H(sqrt) H(sin) H(exp) H(scale_bias) H(sum_rows) H(silu)
    H(gelu_quick) H(gelu_erf) H(tanh) H(norm) H(group_norm) H(rms_norm) H(soft_max_ext) H(permute) H(cont)
    H(reshape_2d) H(reshape_3d) H(reshape_4d) H(transpose) H(get_rows) H(cpy) H(view_2d) H(view_3d)
    H(view_4d) H(concat) H(clamp) H(repeat_4d) H(pad_ext) H(upscale) H(conv_2d_direct) H(conv_3d_direct) H(conv_transpose_1d)
    H(new_graph_custom) H(build_forward_expand) H(tensor_overhead) H(graph_overhead_custom) H(nbytes) H(nelements)
    H(fp16_to_fp32_row) H(graph_n_nodes) H(graph_node) H(op_desc)
    H(backend_alloc_ctx_tensors_from_buft) H(gallocr_new) H(gallocr_alloc_graph) H(gallocr_free) H(gallocr_get_buffer_size)
    H(backend_graph_compute) H(backend_dev_by_type) H(backend_dev_count) H(backend_dev_get) H(backend_dev_type)
    H(backend_dev_init) H(backend_dev_backend_reg) H(backend_reg_get_proc_address) H(backend_free)
    H(backend_get_default_buffer_type) H(backend_buffer_free) H(backend_buffer_is_host) H(backend_tensor_set)
    H(backend_tensor_get) H(backend_supports_op)
#undef H
    if (!gut) {
        grund = "ggml-Funktionen fehlen (u7g_oeffnen vorher? Fassung b13146?): " + grund;
        return false;
    }
    prec_set_acc = reinterpret_cast<decltype(prec_set_acc)>(u7g_intern_sym("ggml_prec_set_acc"));
    mul_mat_roh = m.mul_mat;
    m.mul_mat = mul_mat_f32acc;
    m.da = true;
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

bool endet(const std::string & n, const char * s) {
    const size_t k = std::strlen(s);
    return n.size() >= k && n.compare(n.size() - k, k, s) == 0;
}

enum class Quelle { F16, F32, BF16 };

struct Teil {
    std::string archiv, mitglied;
    uint64_t bytes = 0;
};

struct PlanT {
    std::string name;
    Quelle q = Quelle::F32;
    std::vector<int64_t> ne;
    uint64_t bytes = 0;
    std::vector<Teil> teile;
};

struct Modell {
    std::string familie;
    std::map<std::string, double> par;
    int faeden = 4, geraet = -1;
    bool f32 = false;
    ggml_backend_t backend = nullptr;
    ggml_context * ctx_w = nullptr;
    ggml_backend_buffer_t puffer_w = nullptr;
    ggml_gallocr_t galloc = nullptr;
    std::vector<uint8_t> meta;
    std::unordered_map<std::string, ggml_tensor *> t;
    double lade_s = 0, lese_s = 0, vorb_s = 0, rechnen_s = 0;
    uint64_t bytes_gelesen = 0, rechenpuffer = 0;
    ~Modell() {
        if (galloc) m.gallocr_free(galloc);
        if (puffer_w) m.backend_buffer_free(puffer_w);
        if (ctx_w) m.free(ctx_w);
        if (backend) m.backend_free(backend);
    }
    double p(const char * name, double vorgabe) const {
        auto it = par.find(name);
        return it == par.end() ? vorgabe : it->second;
    }
    ggml_tensor * w(const std::string & name) const {
        auto it = t.find(name);
        return it == t.end() ? nullptr : it->second;
    }
};

constexpr int KNOTEN = 32768;

double jetzt() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Fehler beim Graphbau (fehlender Tensor, falsche Eingabe): wird gesammelt, der Graph dann nicht gerechnet
struct Bau {
    Modell * mo;
    ggml_context * c;
    std::vector<std::string> fehlt;
    std::string grund;
    std::vector<std::pair<ggml_tensor *, std::vector<uint8_t>>> eingaben;   // weitere Eingaben (Positionen, Maske), nach dem Belegen gesetzt
    ggml_tensor * w(const std::string & name) {
        ggml_tensor * x = mo->w(name);
        if (!x) fehlt.push_back(name);
        return x;
    }
    bool hat(const std::string & name) const { return mo->w(name) != nullptr; }
    bool stoerung() const { return mo->p("stoerung", 0) != 0; }
};

// --- Bausteine ------------------------------------------------------------------------------------------------------------------

ggml_tensor * kanal_bias(Bau & b, ggml_tensor * x, ggml_tensor * bias, int achse) {
    // Bias [C] auf die Kanalachse `achse` von x legen (Rundfunk über die übrigen Achsen)
    if (!bias || !x) return x;
    int64_t ne[4] = {1, 1, 1, 1};
    ne[achse] = bias->ne[0];
    return m.add(b.c, x, m.reshape_4d(b.c, bias, ne[0], ne[1], ne[2], ne[3]));
}

// 2D-Faltung mit Bias (alle Faltungen der Familien hier haben einen; fehlt er im Plan, meldet der Bau ihn): x [W, H, C, N],
// Kern [KW, KH, IC, OC] -> [OW, OH, OC, N]
ggml_tensor * conv2d(Bau & b, ggml_tensor * x, const std::string & vor, int s, int p) {
    ggml_tensor * k = b.w(vor + ".weight");
    ggml_tensor * bias = b.w(vor + ".bias");
    if (!k || !x || !bias) return nullptr;
    ggml_tensor * y = m.conv_2d_direct(b.c, k, x, s, s, p, p, 1, 1);
    return kanal_bias(b, y, bias, 2);
}

ggml_tensor * gruppen_norm(Bau & b, ggml_tensor * x, const std::string & vor, int gruppen, float eps, int kanal_achse) {
    ggml_tensor * gw = b.w(vor + ".weight");
    ggml_tensor * gb = b.w(vor + ".bias");
    if (!gw || !gb || !x) return nullptr;
    ggml_tensor * y = m.group_norm(b.c, x, gruppen, eps);
    y = m.mul(b.c, y, m.reshape_4d(b.c, gw, kanal_achse == 0 ? gw->ne[0] : 1, kanal_achse == 1 ? gw->ne[0] : 1,
                                              kanal_achse == 2 ? gw->ne[0] : 1, kanal_achse == 3 ? gw->ne[0] : 1));
    return kanal_bias(b, y, gb, kanal_achse);
}

ggml_tensor * schicht_norm(Bau & b, ggml_tensor * x, const std::string & vor, float eps) {
    ggml_tensor * gw = b.w(vor + ".weight");
    ggml_tensor * gb = b.w(vor + ".bias");
    if (!gw || !gb || !x) return nullptr;
    return m.add(b.c, m.mul(b.c, m.norm(b.c, x, eps), gw), gb);
}

ggml_tensor * linear(Bau & b, ggml_tensor * x, const std::string & vor, bool mit_bias = true) {
    ggml_tensor * w = b.w(vor + ".weight");
    ggml_tensor * bias = mit_bias ? b.w(vor + ".bias") : nullptr;
    if (!w || !x || (mit_bias && !bias)) return nullptr;
    ggml_tensor * y = m.mul_mat(b.c, w, x);
    return bias ? m.add(b.c, y, bias) : y;
}

// Aufmerksamkeit: q, k, v [d, n] mit H Köpfen; maske [nk, nq] oder nullptr -> [d, nq]
ggml_tensor * aufmerksamkeit(Bau & b, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, int64_t H, ggml_tensor * maske) {
    if (!q || !k || !v) return nullptr;
    ggml_context * c = b.c;
    const int64_t d = q->ne[0], hd = d / H, nq = q->ne[1], nk = k->ne[1];
    ggml_tensor * Q = m.cont(c, m.permute(c, m.reshape_3d(c, q, hd, H, nq), 0, 2, 1, 3));   // [hd, nq, H]
    ggml_tensor * K = m.cont(c, m.permute(c, m.reshape_3d(c, k, hd, H, nk), 0, 2, 1, 3));   // [hd, nk, H]
    ggml_tensor * KQ = m.mul_mat(c, K, Q);                                                              // [nk, nq, H]
    KQ = m.soft_max_ext(c, KQ, maske, 1.0f / std::sqrt(float(hd)), 0.0f);
    ggml_tensor * Vt = m.cont(c, m.permute(c, m.reshape_3d(c, v, hd, H, nk), 1, 2, 0, 3));  // [nk, hd, H]
    ggml_tensor * KQV = m.mul_mat(c, Vt, KQ);                                                           // [hd, nq, H]
    return m.reshape_2d(c, m.cont(c, m.permute(c, KQV, 0, 2, 1, 3)), d, nq);                // [d, nq]
}

// 1D-Faltung über im2col in F32: x [L, IC], Kern [K, IC, OC] -> [OL, OC]
ggml_tensor * conv1d(Bau & b, ggml_tensor * x, ggml_tensor * kern, ggml_tensor * bias, int s, int p, int d) {
    if (!x || !kern) return nullptr;
    ggml_context * c = b.c;
    ggml_tensor * im = m.im2col(c, kern, x, s, 0, p, 0, d, 0, false, GGML_TYPE_F32);   // [IC*K, OL, 1]
    ggml_tensor * y = m.mul_mat(c, m.reshape_2d(c, im, im->ne[0], im->ne[2] * im->ne[1]),
                                     m.reshape_2d(c, kern, kern->ne[0] * kern->ne[1], kern->ne[2]));   // [OL, OC]
    return kanal_bias(b, y, bias, 1);
}

// --- vae_kl: diffusers AutoencoderKL, Dekodierer ----------------------------------------------------------------------------------

constexpr float VAE_EPS = 1e-6f;

ggml_tensor * vae_resnet(Bau & b, ggml_tensor * x, const std::string & vor, int gr) {
    ggml_tensor * h = m.silu(b.c, gruppen_norm(b, x, vor + ".norm1", gr, VAE_EPS, 2));
    h = conv2d(b, h, vor + ".conv1", 1, 1);
    h = m.silu(b.c, gruppen_norm(b, h, vor + ".norm2", gr, VAE_EPS, 2));
    h = conv2d(b, h, vor + ".conv2", 1, 1);
    ggml_tensor * kurz = b.hat(vor + ".conv_shortcut.weight") ? conv2d(b, x, vor + ".conv_shortcut", 1, 0) : x;
    return (h && kurz) ? m.add(b.c, kurz, h) : nullptr;
}

// Aufmerksamkeit im Mittelblock: ein Kopf über alle Bildpunkte (attention_head_dim = Kanalzahl), GroupNorm davor, Rest danach
ggml_tensor * vae_aufmerksamkeit(Bau & b, ggml_tensor * x, const std::string & vor, int gr) {
    if (!x) return nullptr;
    ggml_context * c = b.c;
    const int64_t W = x->ne[0], Hh = x->ne[1], C = x->ne[2];
    ggml_tensor * h = gruppen_norm(b, x, vor + ".group_norm", gr, VAE_EPS, 2);
    if (!h) return nullptr;
    h = m.cont(c, m.transpose(c, m.reshape_2d(c, h, W * Hh, C)));   // [C, WH]
    ggml_tensor * a = aufmerksamkeit(b, linear(b, h, vor + ".to_q"), linear(b, h, vor + ".to_k"), linear(b, h, vor + ".to_v"), 1, nullptr);
    a = linear(b, a, vor + ".to_out.0");
    if (!a) return nullptr;
    a = m.reshape_4d(c, m.cont(c, m.transpose(c, a)), W, Hh, C, 1);
    return m.add(c, x, a);
}

int anzahl(const Modell * mo, const std::string & vor, const std::string & nach) {
    int n = 0;
    while (mo->w(vor + std::to_string(n) + nach)) ++n;
    return n;
}

ggml_tensor * vae_kl_dekodieren(Bau & b, ggml_tensor * z) {
    const int gr = int(b.mo->p("gruppen", 32));
    ggml_tensor * x = z;
    if (b.hat("post_quant_conv.weight")) x = conv2d(b, x, "post_quant_conv", 1, 0);
    x = conv2d(b, x, "decoder.conv_in", 1, 1);
    x = vae_resnet(b, x, "decoder.mid_block.resnets.0", gr);
    if (b.hat("decoder.mid_block.attentions.0.to_q.weight")) x = vae_aufmerksamkeit(b, x, "decoder.mid_block.attentions.0", gr);
    x = vae_resnet(b, x, "decoder.mid_block.resnets.1", gr);
    const int n_auf = anzahl(b.mo, "decoder.up_blocks.", ".resnets.0.conv1.weight");
    if (n_auf == 0) b.fehlt.push_back("decoder.up_blocks.0.resnets.0.conv1.weight");
    for (int i = 0; i < n_auf; ++i) {
        const std::string vor = "decoder.up_blocks." + std::to_string(i);
        const int n_res = anzahl(b.mo, vor + ".resnets.", ".conv1.weight");
        for (int j = 0; j < n_res; ++j) x = vae_resnet(b, x, vor + ".resnets." + std::to_string(j), gr);
        if (b.hat(vor + ".upsamplers.0.conv.weight") && x) {
            x = m.upscale(b.c, x, 2, GGML_SCALE_MODE_NEAREST);
            x = conv2d(b, x, vor + ".upsamplers.0.conv", 1, 1);
        }
    }
    // Störung: GroupNorm am Ausgang mit halber Gruppenzahl
    x = m.silu(b.c, gruppen_norm(b, x, "decoder.conv_norm_out", b.stoerung() ? gr / 2 : gr, VAE_EPS, 2));
    return conv2d(b, x, "decoder.conv_out", 1, 1);
}

// --- clip_text: transformers CLIPTextModel -----------------------------------------------------------------------------------------

ggml_tensor * clip_text_kodieren(Bau & b, ggml_tensor * ids) {
    ggml_context * c = b.c;
    const int64_t n = ids->ne[0];
    const int64_t H = int64_t(b.mo->p("n_kopf", 0));
    const float eps = float(b.mo->p("eps", 1e-5));
    const bool erf = b.mo->p("aktivierung", 0) == 1;   // 0 quick_gelu (CLIP), 1 gelu (erf)
    ggml_tensor * tok = b.w("embeddings.token_embedding.weight");
    ggml_tensor * pos = b.w("embeddings.position_embedding.weight");
    if (!tok || !pos) return nullptr;
    if (H <= 0 || tok->ne[0] % H != 0) {
        b.grund = "Kopfzahl " + std::to_string(H) + " passt nicht zur Breite " + std::to_string(tok->ne[0]);
        return nullptr;
    }
    if (n > pos->ne[1]) {
        b.grund = std::to_string(n) + " Token, höchstens " + std::to_string(pos->ne[1]);
        return nullptr;
    }
    const int64_t ne1[1] = {n};
    ggml_tensor * t_pos = m.new_tensor(c, GGML_TYPE_I32, 1, ne1);
    m.set_input(t_pos);
    std::vector<uint8_t> roh(size_t(n) * 4);
    for (int64_t i = 0; i < n; ++i) reinterpret_cast<int32_t *>(roh.data())[i] = int32_t(i);
    b.eingaben.emplace_back(t_pos, roh);
    ggml_tensor * maske = nullptr;
    if (!b.stoerung()) {   // Störung: ohne kausale Maske
        const int64_t ne2[2] = {n, n};
        maske = m.new_tensor(c, GGML_TYPE_F32, 2, ne2);
        m.set_input(maske);
        std::vector<uint8_t> mk(size_t(n * n) * 4);
        float * f = reinterpret_cast<float *>(mk.data());
        for (int64_t q = 0; q < n; ++q)
            for (int64_t k = 0; k < n; ++k) f[q * n + k] = k <= q ? 0.0f : -INFINITY;
        b.eingaben.emplace_back(maske, mk);
    }
    ggml_tensor * x = m.add(c, m.get_rows(c, tok, ids), m.get_rows(c, pos, t_pos));   // [d, n]
    const int L = anzahl(b.mo, "encoder.layers.", ".self_attn.q_proj.weight");
    if (L == 0) b.fehlt.push_back("encoder.layers.0.self_attn.q_proj.weight");
    for (int i = 0; i < L && x; ++i) {
        const std::string v = "encoder.layers." + std::to_string(i);
        ggml_tensor * h = schicht_norm(b, x, v + ".layer_norm1", eps);
        ggml_tensor * a = aufmerksamkeit(b, linear(b, h, v + ".self_attn.q_proj"), linear(b, h, v + ".self_attn.k_proj"),
                                         linear(b, h, v + ".self_attn.v_proj"), H, maske);
        a = linear(b, a, v + ".self_attn.out_proj");
        if (!a) return nullptr;
        x = m.add(c, x, a);
        h = linear(b, schicht_norm(b, x, v + ".layer_norm2", eps), v + ".mlp.fc1");
        if (!h) return nullptr;
        h = erf ? m.gelu_erf(c, h) : m.gelu_quick(c, h);
        h = linear(b, h, v + ".mlp.fc2");
        if (!h) return nullptr;
        x = m.add(c, x, h);
    }
    return schicht_norm(b, x, "final_layer_norm", eps);
}

// --- oobleck_vae: diffusers AutoencoderOobleck, Dekodierer ---------------------------------------------------------------------

// Snake: x + 1 / (exp(beta) + 1e-9) * sin(exp(alpha) * x)^2; x [L, C], alpha/beta [1, C, 1] (torch) = ne [1, C, 1]
ggml_tensor * snake(Bau & b, ggml_tensor * x, const std::string & vor) {
    ggml_tensor * al = b.w(vor + ".alpha");
    ggml_tensor * be = b.w(vor + ".beta");
    if (!x || !al || !be) return nullptr;
    ggml_context * c = b.c;
    const int64_t C = x->ne[1];
    ggml_tensor * a = m.exp(c, m.reshape_2d(c, al, 1, C));
    ggml_tensor * e = m.reshape_2d(c, be, 1, C);
    e = b.stoerung() ? e : m.exp(c, e);   // Störung: beta ohne exp (logscale vergessen)
    e = m.scale_bias(c, e, 1.0f, 1e-9f);
    ggml_tensor * s = m.sqr(c, m.sin(c, m.mul(c, x, a)));
    return m.add(c, x, m.div(c, s, e));
}

// Transponierte 1D-Faltung als Matrixmultiplikation mit Überlagern (Kern K = J * s): P = W^T x mit W [IC, K*OC], dann je
// Teilstück j (Länge s) um j*s versetzt aufaddieren. Gleich ggml_conv_transpose_1d (Schritt s, ohne Rand, Dilatation 1). Auf der
// Karte ist der Kernel conv_transpose_1d von ggml-cuda (ein Faden je Ausgabewert über alle Eingangskanäle) rund 10-mal langsamer als
// torch (Kartenreihe 2 vom 20.12.2026: ACE-Step-VAE 2,03 s gegen 0,21 s). x [L, IC], kt [K, OC, IC] -> [(L-1)s + K, OC].
ggml_tensor * transp1d_matmul(Bau & b, ggml_tensor * kt, ggml_tensor * x, int s) {
    ggml_context * c = b.c;
    const int64_t K = kt->ne[0], OC = kt->ne[1], IC = kt->ne[2], L = x->ne[0];
    const int64_t J = K / s;
    ggml_tensor * W = m.reshape_2d(c, m.cont(c, m.permute(c, kt, 1, 2, 0, 3)), IC, K * OC);   // [IC, K*OC], Index k + K*oc
    ggml_tensor * P = m.mul_mat(c, W, m.cont(c, m.transpose(c, x)));                          // [K*OC, L]
    ggml_tensor * y = nullptr;
    for (int64_t j = 0; j < J; ++j) {
        ggml_tensor * v = m.view_3d(c, P, s, OC, L, size_t(K) * P->nb[0], P->nb[1], size_t(j * s) * P->nb[0]);   // [s, OC, L]
        ggml_tensor * t = m.reshape_2d(c, m.cont(c, m.permute(c, v, 0, 2, 1, 3)), s * L, OC);                    // [s*L, OC]
        t = m.pad_ext(c, t, int(j * s), int((J - 1 - j) * s), 0, 0, 0, 0, 0, 0);
        y = y ? m.add(c, y, t) : t;
    }
    return y;
}

ggml_tensor * oobleck_dekodieren(Bau & b, ggml_tensor * z) {
    ggml_context * c = b.c;
    ggml_tensor * x = m.reshape_2d(c, z, z->ne[0], z->ne[1]);   // [L, C]
    x = conv1d(b, x, b.w("decoder.conv1.weight"), b.w("decoder.conv1.bias"), 1, 3, 1);
    const int n_bl = anzahl(b.mo, "decoder.block.", ".conv_t1.weight");
    if (n_bl == 0) b.fehlt.push_back("decoder.block.0.conv_t1.weight_v");
    for (int i = 0; i < n_bl && x; ++i) {
        const std::string v = "decoder.block." + std::to_string(i);
        x = snake(b, x, v + ".snake1");
        ggml_tensor * kt = b.w(v + ".conv_t1.weight");   // [K, OC, IC]
        if (!x || !kt) return nullptr;
        const int K = int(kt->ne[0]), s = K / 2, p = (s + 1) / 2;
        // Karte: Matrixmultiplikation mit Überlagern (Vorgabe auf der Karte, Plan-Kennzahl transp_matmul übersteuert); CPU: ggml
        const bool tm = b.mo->p("transp_matmul", b.mo->geraet >= 0 ? 1 : 0) != 0 && s > 0 && K % s == 0;
        ggml_tensor * y = tm ? transp1d_matmul(b, kt, x, s) : m.conv_transpose_1d(c, kt, x, s, 0, 1);   // [(L-1)s + K, OC]
        const int64_t L = y->ne[0] - 2 * p;
        y = m.view_2d(c, y, L, y->ne[1], y->nb[1], size_t(p) * y->nb[0]);
        x = kanal_bias(b, m.cont(c, y), b.w(v + ".conv_t1.bias"), 1);
        const int dil[3] = {1, 3, 9};
        for (int r = 0; r < 3 && x; ++r) {
            const std::string u = v + ".res_unit" + std::to_string(r + 1);
            ggml_tensor * h = snake(b, x, u + ".snake1");
            h = conv1d(b, h, b.w(u + ".conv1.weight"), b.w(u + ".conv1.bias"), 1, 3 * dil[r], dil[r]);
            h = snake(b, h, u + ".snake2");
            h = conv1d(b, h, b.w(u + ".conv2.weight"), b.w(u + ".conv2.bias"), 1, 0, 1);
            if (!h) return nullptr;
            x = m.add(c, x, h);
        }
    }
    x = snake(b, x, "decoder.snake1");
    return conv1d(b, x, b.w("decoder.conv2.weight"), nullptr, 1, 3, 1);   // [L, k]
}

// --- vae_wan: Wan-VAE (diffusers AutoencoderKLWan, AutoencoderKLQwenImage21), Dekodierer mit den Originalnamen der Gewichte ---------
// Aktivierungen [W, H, C, T]: die Bilder einer Folge sind der Stapel der 2D-Faltung. Kausale 3D-Faltung: kt - 1 Nullbilder vorn, je
// Zeitabgriff eine 2D-Faltung mit dem Kernschnitt, Summe. Das ist dieselbe Rechnung wie die bildweise von diffusers mit feat_cache
// (CACHE_T = 2): dort steht vor jedem Bild der Rest der vorigen Bilder bzw. Nullen. Zeitliches Hochstufen (upsample3d): Bild 0 bleibt
// einzeln („Rep“), die übrigen gehen durch time_conv und werden je zwei Bilder; die Abkürzung der Residualfassung (DupUp3D) verdoppelt
// alle Bilder und verwirft das erste. Am Ende clamp(-1, 1) wie `_decode`.

// Kern [KW, KH, KT, IC*OC] (5 Achsen fasst der Plan so zusammen): Schnitt des Zeitabgriffs `abgriff` als [KW, KH, IC, OC]
ggml_tensor * wan_kern(Bau & b, ggml_tensor * k, int64_t ic, int64_t abgriff) {
    const int64_t oc = k->ne[3] / ic;
    if (k->ne[2] == 1) return m.reshape_4d(b.c, k, k->ne[0], k->ne[1], ic, oc);
    ggml_tensor * v = m.view_4d(b.c, k, k->ne[0], k->ne[1], ic, oc, k->nb[1], k->nb[3], k->nb[3] * ic, size_t(abgriff) * k->nb[2]);
    return m.cont(b.c, v);
}

// kausale 3D-Faltung (Schritt 1, räumlich „same“) mit Bias: x [W, H, IC, T] -> [W, H, OC, T]
ggml_tensor * wan_faltung(Bau & b, ggml_tensor * x, const std::string & vor) {
    ggml_tensor * k = b.w(vor + ".weight");
    ggml_tensor * bias = b.w(vor + ".bias");
    if (!x || !k || !bias) return nullptr;
    ggml_context * c = b.c;
    const int64_t ic = x->ne[2], kt = k->ne[2], T = x->ne[3];
    if (k->ne[3] % ic != 0 || k->ne[3] / ic != bias->ne[0]) {
        b.grund = vor + ": Kern passt nicht zu " + std::to_string(ic) + " Eingangskanälen";
        return nullptr;
    }
    const int p = int(k->ne[0] / 2);
    ggml_tensor * y = nullptr;
    if (kt == 1) {
        y = m.conv_2d_direct(c, wan_kern(b, k, ic, 0), x, 1, 1, p, p, 1, 1);
    } else {
        ggml_tensor * xp = m.pad_ext(c, x, 0, 0, 0, 0, 0, 0, int(kt - 1), 0);   // [W, H, IC, T + kt - 1]
        for (int64_t a = 0; a < kt; ++a) {
            ggml_tensor * xv = m.view_4d(c, xp, x->ne[0], x->ne[1], ic, T, xp->nb[1], xp->nb[2], xp->nb[3], size_t(a) * xp->nb[3]);
            ggml_tensor * t = m.conv_2d_direct(c, wan_kern(b, k, ic, a), xv, 1, 1, p, p, 1, 1);
            y = y ? m.add(c, y, t) : t;
        }
    }
    return kanal_bias(b, y, bias, 2);
}

// RMS-Norm über die Kanäle (F.normalize * sqrt(C) * gamma); Störung: ohne sqrt(C)
ggml_tensor * wan_rms(Bau & b, ggml_tensor * x, const std::string & name, bool stoeren = false) {
    ggml_tensor * g = b.w(name);
    if (!x || !g) return nullptr;
    ggml_context * c = b.c;
    const int64_t C = x->ne[2];
    if (m.nelements(g) != C) {
        b.grund = name + ": " + std::to_string(m.nelements(g)) + " statt " + std::to_string(C) + " Kanäle";
        return nullptr;
    }
    ggml_tensor * n = m.rms_norm(c, m.cont(c, m.permute(c, x, 1, 2, 0, 3)), 1e-12f);   // [C, W, H, T]
    n = m.cont(c, m.permute(c, n, 2, 0, 1, 3));                                       // [W, H, C, T]
    if (stoeren) n = m.scale_bias(c, n, 1.0f / std::sqrt(float(C)), 0.0f);
    return m.mul(c, n, m.reshape_4d(c, g, 1, 1, C, 1));
}

ggml_tensor * wan_res(Bau & b, ggml_tensor * x, const std::string & vor) {
    if (!x) return nullptr;
    ggml_tensor * kurz = b.hat(vor + ".shortcut.weight") ? wan_faltung(b, x, vor + ".shortcut") : x;
    ggml_tensor * h = m.silu(b.c, wan_rms(b, x, vor + ".residual.0.gamma"));
    h = wan_faltung(b, h, vor + ".residual.2");
    h = wan_rms(b, h, vor + ".residual.3.gamma");
    h = h ? wan_faltung(b, m.silu(b.c, h), vor + ".residual.6") : nullptr;
    return (h && kurz) ? m.add(b.c, h, kurz) : nullptr;
}

// Aufmerksamkeit je Bild, ein Kopf über alle Bildpunkte, RMS-Norm davor, Rest danach
ggml_tensor * wan_aufmerksamkeit(Bau & b, ggml_tensor * x, const std::string & vor) {
    if (!x) return nullptr;
    ggml_context * c = b.c;
    const int64_t W = x->ne[0], Hh = x->ne[1], C = x->ne[2], T = x->ne[3], n = W * Hh;
    ggml_tensor * qkv = conv2d(b, wan_rms(b, x, vor + ".norm.gamma"), vor + ".to_qkv", 1, 0);   // [W, H, 3C, T]
    if (!qkv) return nullptr;
    qkv = m.reshape_3d(c, qkv, n, 3 * C, T);
    auto teil = [&](int64_t i) { return m.view_3d(c, qkv, n, C, T, qkv->nb[1], qkv->nb[2], size_t(i * C) * qkv->nb[1]); };
    ggml_tensor * Q = m.cont(c, m.transpose(c, teil(0)));   // [C, n, T]
    ggml_tensor * K = m.cont(c, m.transpose(c, teil(1)));   // [C, n, T]
    ggml_tensor * V = m.cont(c, teil(2));                    // [n, C, T]
    ggml_tensor * KQ = m.soft_max_ext(c, m.mul_mat(c, K, Q), nullptr, 1.0f / std::sqrt(float(C)), 0.0f);   // [n_k, n_q, T]
    ggml_tensor * o = m.cont(c, m.transpose(c, m.mul_mat(c, V, KQ)));   // [n, C, T]
    o = conv2d(b, m.reshape_4d(c, o, W, Hh, C, T), vor + ".proj", 1, 0);
    return o ? m.add(c, x, o) : nullptr;
}

// Hochstufen: zeitlich (time_conv vorhanden, ab dem zweiten Bild), dann räumlich x2 nearest und 3x3-Faltung
ggml_tensor * wan_hoch(Bau & b, ggml_tensor * x, const std::string & vor) {
    if (!x) return nullptr;
    ggml_context * c = b.c;
    const int64_t W = x->ne[0], Hh = x->ne[1], C = x->ne[2], T = x->ne[3];
    if (b.hat(vor + ".time_conv.weight") && T > 1) {
        ggml_tensor * rest = m.view_4d(c, x, W, Hh, C, T - 1, x->nb[1], x->nb[2], x->nb[3], x->nb[3]);
        ggml_tensor * tc = wan_faltung(b, rest, vor + ".time_conv");   // [W, H, 2C, T-1]
        if (!tc) return nullptr;
        auto haelfte = [&](int64_t s) {
            ggml_tensor * v = m.view_4d(c, tc, W, Hh, C, T - 1, tc->nb[1], tc->nb[2], tc->nb[3], size_t(s * C) * tc->nb[2]);
            return m.reshape_4d(c, m.cont(c, v), W * Hh, C, 1, T - 1);
        };
        ggml_tensor * paar = m.concat(c, haelfte(0), haelfte(1), 2);   // [WH, C, 2, T-1]: Bild 2t + s
        ggml_tensor * erstes = m.reshape_3d(c, m.cont(c, m.view_4d(c, x, W, Hh, C, 1, x->nb[1], x->nb[2], x->nb[3], 0)), W * Hh, C, 1);
        x = m.concat(c, erstes, m.reshape_3d(c, paar, W * Hh, C, 2 * (T - 1)), 2);
        x = m.reshape_4d(c, x, W, Hh, C, 2 * T - 1);
    }
    x = m.upscale(c, x, 2, GGML_SCALE_MODE_NEAREST);
    return conv2d(b, x, vor + ".resample.1", 1, 1);
}

// Abkürzung der Residualfassung (DupUp3D, first_chunk): Kanäle wiederholen und auf 2x2 Bildpunkte und ft Bilder verteilen
ggml_tensor * wan_dup(Bau & b, ggml_tensor * x, int64_t cout, int64_t ft) {
    if (!x) return nullptr;
    ggml_context * c = b.c;
    const int64_t W = x->ne[0], Hh = x->ne[1], Cin = x->ne[2], T = x->ne[3], f = ft * 4;
    if ((cout * f) % Cin != 0) {
        b.grund = "DupUp3D: " + std::to_string(cout) + " x " + std::to_string(f) + " nicht durch " + std::to_string(Cin) + " teilbar";
        return nullptr;
    }
    const int64_t r = cout * f / Cin;
    ggml_tensor * z = m.repeat_4d(c, m.reshape_4d(c, x, W * Hh, 1, Cin, T), W * Hh, r, Cin, T);   // Kanal c' = j + r c
    z = m.reshape_4d(c, z, W, Hh, 2, cout * f / 2 * T);                                   // c' = b + 2 (a + 2 (ti + ft o))
    z = m.reshape_4d(c, m.cont(c, m.permute(c, z, 1, 2, 0, 3)), 2 * W, Hh, 2, cout * f / 4 * T);   // x2 = b + 2 x
    z = m.reshape_4d(c, m.cont(c, m.permute(c, z, 0, 2, 1, 3)), 4 * W * Hh, ft, cout, T);          // y2 = a + 2 y
    z = m.reshape_4d(c, m.cont(c, m.permute(c, z, 0, 2, 1, 3)), 2 * W, 2 * Hh, cout, ft * T);      // Bild ti + ft t
    if (ft == 2) z = m.cont(c, m.view_4d(c, z, 2 * W, 2 * Hh, cout, 2 * T - 1, z->nb[1], z->nb[2], z->nb[3], z->nb[3]));
    return z;
}

ggml_tensor * vae_wan_dekodieren(Bau & b, ggml_tensor * z) {
    ggml_context * c = b.c;
    ggml_tensor * x = m.cont(c, m.permute(c, z, 0, 1, 3, 2));   // Eingabe [w, h, T, z] -> [W, H, C, T]
    if (b.hat("conv2.weight")) x = wan_faltung(b, x, "conv2");
    x = wan_faltung(b, x, "decoder.conv1");
    x = wan_res(b, x, "decoder.middle.0");
    x = wan_aufmerksamkeit(b, x, "decoder.middle.1");
    x = wan_res(b, x, "decoder.middle.2");
    if (b.hat("decoder.upsamples.0.upsamples.0.residual.0.gamma")) {
        // Residualfassung (Wan 2.2, Qwen-Image 2.1): Block i mit Residualblöcken j und am Ende ggf. Hochstufen samt Abkürzung
        const int n_bl = anzahl(b.mo, "decoder.upsamples.", ".upsamples.0.residual.0.gamma");
        for (int i = 0; i < n_bl && x; ++i) {
            const std::string v = "decoder.upsamples." + std::to_string(i) + ".upsamples.";
            ggml_tensor * kopie = x;
            int j = 0;
            for (; b.hat(v + std::to_string(j) + ".residual.0.gamma"); ++j) x = wan_res(b, x, v + std::to_string(j));
            const std::string h = v + std::to_string(j);
            if (b.hat(h + ".resample.1.weight") && x) {
                const int64_t ft = b.hat(h + ".time_conv.weight") ? 2 : 1;
                x = wan_hoch(b, x, h);
                ggml_tensor * d = x ? wan_dup(b, kopie, x->ne[2], ft) : nullptr;
                x = (x && d) ? m.add(c, x, d) : nullptr;
            }
        }
    } else {
        // Wan 2.1: flache Folge aus Residualblöcken und Hochstufen
        int k = 0;
        for (; x; ++k) {
            const std::string v = "decoder.upsamples." + std::to_string(k);
            if (b.hat(v + ".residual.0.gamma")) x = wan_res(b, x, v);
            else if (b.hat(v + ".resample.1.weight")) x = wan_hoch(b, x, v);
            else break;
        }
        if (k == 0) b.fehlt.push_back("decoder.upsamples.0.residual.0.gamma");
    }
    x = wan_rms(b, x, "decoder.head.0.gamma", b.stoerung());   // Störung: Norm ohne sqrt(C)
    x = x ? wan_faltung(b, m.silu(c, x), "decoder.head.2") : nullptr;
    if (!x) return nullptr;
    x = m.clamp(c, x, -1.0f, 1.0f);
    return m.cont(c, m.permute(c, x, 0, 1, 3, 2));   // [W, H, T, C] = numpy [C, T, H, W]
}

// --- clip_vision: Bildkodierer Qwen3.5/3.6 (mmproj, Projektor qwen3vl_merger; transformers Qwen3_5VisionModel) ----------------------
// Eingabe: Bildfelder in der Folge des Prozessors (je 2x2-Merge-Fenster zusammenhängend), als [gh, gw, 3 * 2 * p * p] (numpy) = ne
// [3*2*p*p, gw, gh]; ein Bild (t = 1). Feldeinbettung (Conv3d mit Zeitkern 2 als zwei Matrizen, GGUF weight und weight.1), gelernte
// Position bilinear (align_corners) auf das Gitter, Blöcke mit LayerNorm, 2D-RoPE (axial, h und w je ein Viertel der Kopfbreite,
// rotate_half über die ganze Kopfbreite), GELU (tanh) im MLP; danach post_ln, je 4 Felder verbunden, mm.0, GELU (erf), mm.2.

ggml_tensor * gelu_tanh(Bau & b, ggml_tensor * x) {
    // 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), ohne die f16-Tabelle von ggml_gelu
    ggml_context * c = b.c;
    ggml_tensor * x3 = m.mul(c, m.sqr(c, x), x);
    ggml_tensor * innen = m.scale_bias(c, m.add(c, x, m.scale_bias(c, x3, 0.044715f, 0.0f)), 0.7978845608028654f, 0.0f);
    return m.mul(c, m.scale_bias(c, m.tanh(c, innen), 0.5f, 0.5f), x);
}

ggml_tensor * clip_vision_kodieren(Bau & b, ggml_tensor * ein) {
    ggml_context * c = b.c;
    const int64_t D = ein->ne[0], gw = ein->ne[1], gh = ein->ne[2], N = gw * gh;
    const int64_t H = int64_t(b.mo->p("n_kopf", 0));
    const float eps = float(b.mo->p("eps", 1e-6));
    const double theta = b.mo->p("rope_theta", 10000.0);
    const int64_t mg = int64_t(b.mo->p("merge", 2));
    ggml_tensor * w0 = b.w("v.patch_embd.weight");
    ggml_tensor * w1 = b.w("v.patch_embd.weight.1");
    ggml_tensor * tab = b.w("v.position_embd.weight");
    if (!w0 || !w1 || !tab || !b.w("v.patch_embd.bias")) return nullptr;
    const int64_t pp = w0->ne[0] * w0->ne[1], ic = w0->ne[2], d = w0->ne[3];
    if (D != ic * 2 * pp || gw % mg || gh % mg) {
        b.grund = "Bildfelder [gh, gw, " + std::to_string(ic * 2 * pp) + "] mit gh und gw durch " + std::to_string(mg) + " teilbar erwartet";
        return nullptr;
    }
    if (H <= 0 || d % H || (d / H) % 4) {
        b.grund = "Kopfzahl " + std::to_string(H) + " passt nicht zur Breite " + std::to_string(d);
        return nullptr;
    }
    const int64_t hd = d / H, seite = int64_t(std::lround(std::sqrt(double(tab->ne[1]))));
    // Feldeinbettung: Feld = c * 2pp + t * pp + (y p + x); je Zeitabgriff t eine Matrix [ic * pp, d]
    ggml_tensor * X = m.reshape_2d(c, ein, D, N);
    ggml_tensor * h = nullptr;
    for (int t = 0; t < (b.stoerung() ? 1 : 2); ++t) {   // Störung: ohne den zweiten Zeitabgriff (weight.1)
        ggml_tensor * P = m.cont(c, m.view_3d(c, X, pp, ic, N, size_t(2 * pp) * sizeof(float), X->nb[1], size_t(t * pp) * sizeof(float)));
        ggml_tensor * Wt = m.reshape_2d(c, t ? w1 : w0, ic * pp, d);
        ggml_tensor * y = m.mul_mat(c, Wt, m.reshape_2d(c, P, ic * pp, N));
        h = h ? m.add(c, h, y) : y;
    }
    h = m.add(c, h, b.w("v.patch_embd.bias"));   // [d, N]
    // Lage je Folgenplatz (Merge-Fenster-Folge) und bilineare Abgriffe der Positionstabelle
    std::vector<int32_t> zeile(N), spalte(N);
    const int64_t bw = gw / mg;
    for (int64_t i = 0; i < N; ++i) {
        const int64_t inc = i % mg, inr = (i / mg) % mg, bc = (i / (mg * mg)) % bw, br = i / (mg * mg * bw);
        zeile[i] = int32_t(br * mg + inr);
        spalte[i] = int32_t(bc * mg + inc);
    }
    auto abgriffe = [&](int32_t idx, int64_t groesse, int32_t * t, float * w) {
        const float src = float(idx) * float(seite - 1) / float(std::max<int64_t>(groesse - 1, 1));
        const float fl = std::floor(src);
        for (int o = 0; o < 2; ++o) {
            t[o] = int32_t(std::min<int64_t>(std::max<int64_t>(int64_t(fl) + o, 0), seite - 1));
            w[o] = std::max(0.0f, 1.0f - std::fabs(src - fl - float(o)));
        }
    };
    std::vector<uint8_t> roh_i(size_t(4 * N) * 4), roh_w(size_t(4 * N) * 4);
    int32_t * ii = reinterpret_cast<int32_t *>(roh_i.data());
    float * ww = reinterpret_cast<float *>(roh_w.data());
    for (int64_t i = 0; i < N; ++i) {
        int32_t th[2], tw[2];
        float wh[2], wv[2];
        abgriffe(zeile[i], gh, th, wh);
        abgriffe(spalte[i], gw, tw, wv);
        for (int a = 0; a < 2; ++a)
            for (int e = 0; e < 2; ++e) {
                ii[4 * i + 2 * a + e] = int32_t(th[a] * seite + tw[e]);
                ww[4 * i + 2 * a + e] = wh[a] * wv[e];
            }
    }
    const int64_t n4[1] = {4 * N};
    ggml_tensor * t_i = m.new_tensor(c, GGML_TYPE_I32, 1, n4);
    ggml_tensor * t_w = m.new_tensor(c, GGML_TYPE_F32, 1, n4);
    m.set_input(t_i);
    m.set_input(t_w);
    b.eingaben.emplace_back(t_i, roh_i);
    b.eingaben.emplace_back(t_w, roh_w);
    ggml_tensor * zeilen = m.get_rows(c, tab, t_i);   // [d, 4N]
    for (int k = 0; k < 4; ++k) {
        ggml_tensor * r = m.view_2d(c, zeilen, d, N, 4 * zeilen->nb[1], size_t(k) * zeilen->nb[1]);
        ggml_tensor * g = m.cont(c, m.view_2d(c, t_w, 1, N, 4 * sizeof(float), size_t(k) * sizeof(float)));
        h = m.add(c, h, m.mul(c, m.cont(c, r), g));
    }
    // RoPE-Tafeln [hd, N]: Frequenzen über hd/2 (Schritt 2), h und w je hd/4, verbunden und doppelt
    const int64_t nf = hd / 4;
    std::vector<uint8_t> roh_c(size_t(hd * N) * 4), roh_s(size_t(hd * N) * 4);
    float * fc = reinterpret_cast<float *>(roh_c.data());
    float * fs = reinterpret_cast<float *>(roh_s.data());
    for (int64_t i = 0; i < N; ++i)
        for (int64_t j = 0; j < hd; ++j) {
            const int64_t q = j % (2 * nf);
            const float inv = float(1.0 / std::pow(theta, double(2 * (q % nf)) / double(hd / 2)));
            const float f = float(q < nf ? zeile[i] : spalte[i]) * inv;
            fc[i * hd + j] = std::cos(f);
            fs[i * hd + j] = std::sin(f);
        }
    const int64_t nr[3] = {hd, 1, N};
    ggml_tensor * t_c = m.new_tensor(c, GGML_TYPE_F32, 3, nr);
    ggml_tensor * t_s = m.new_tensor(c, GGML_TYPE_F32, 3, nr);
    m.set_input(t_c);
    m.set_input(t_s);
    b.eingaben.emplace_back(t_c, roh_c);
    b.eingaben.emplace_back(t_s, roh_s);
    auto rope = [&](ggml_tensor * x) {   // x [d, N] -> [d, N]
        ggml_tensor * x3 = m.reshape_3d(c, m.cont(c, x), hd, H, N);
        ggml_tensor * a = m.cont(c, m.view_3d(c, x3, hd / 2, H, N, x3->nb[1], x3->nb[2], 0));
        ggml_tensor * z = m.cont(c, m.view_3d(c, x3, hd / 2, H, N, x3->nb[1], x3->nb[2], size_t(hd / 2) * sizeof(float)));
        ggml_tensor * rot = m.concat(c, m.scale_bias(c, z, -1.0f, 0.0f), a, 0);
        ggml_tensor * y = m.add(c, m.mul(c, x3, t_c), m.mul(c, rot, t_s));
        return m.reshape_2d(c, y, d, N);
    };
    const int L = anzahl(b.mo, "v.blk.", ".attn_qkv.weight");
    if (L == 0) b.fehlt.push_back("v.blk.0.attn_qkv.weight");
    for (int i = 0; i < L && h; ++i) {
        const std::string v = "v.blk." + std::to_string(i);
        ggml_tensor * qkv = linear(b, schicht_norm(b, h, v + ".ln1", eps), v + ".attn_qkv");   // [3d, N]
        if (!qkv) return nullptr;
        auto teil = [&](int64_t s) { return m.view_2d(c, qkv, d, N, qkv->nb[1], size_t(s * d) * qkv->nb[0]); };
        ggml_tensor * a = aufmerksamkeit(b, rope(teil(0)), rope(teil(1)), m.cont(c, teil(2)), H, nullptr);
        a = linear(b, a, v + ".attn_out");
        if (!a) return nullptr;
        h = m.add(c, h, a);
        ggml_tensor * f = linear(b, schicht_norm(b, h, v + ".ln2", eps), v + ".ffn_up");
        f = f ? linear(b, gelu_tanh(b, f), v + ".ffn_down") : nullptr;
        if (!f) return nullptr;
        h = m.add(c, h, f);
    }
    h = schicht_norm(b, h, "v.post_ln", eps);
    if (!h) return nullptr;
    h = m.reshape_2d(c, h, d * mg * mg, N / (mg * mg));   // je mg*mg Felder verbunden
    h = linear(b, h, "mm.0");
    return h ? linear(b, m.gelu_erf(c, h), "mm.2") : nullptr;   // [aus, N/4]
}

// --- Lader -------------------------------------------------------------------------------------------------------------------------

bool plan_lesen(Modell * mo, const char * text, std::vector<PlanT> & aus, std::string & grund) {
    std::istringstream ein(text ? text : "");
    std::string zeile;
    while (std::getline(ein, zeile)) {
        if (!zeile.empty() && zeile.back() == '\r') zeile.pop_back();
        if (zeile.empty()) continue;
        auto f = felder(zeile);
        if (f[0] == "F" && f.size() == 2) {
            mo->familie = f[1];
            continue;
        }
        if (f[0] == "P" && f.size() == 3) {
            char * ende = nullptr;
            const double v = std::strtod(f[2].c_str(), &ende);
            if (!ende || *ende != '\0') { grund = "Planzeile P " + f[1] + ": Zahl ungültig"; return false; }
            mo->par[f[1]] = v;
            continue;
        }
        if (f[0] != "W" || f.size() < 6) { grund = "Planzeile unbekannt: " + zeile.substr(0, 80); return false; }
        PlanT p;
        p.name = f[1];
        if (f[2] == "F16") p.q = Quelle::F16;
        else if (f[2] == "F32") p.q = Quelle::F32;
        else if (f[2] == "BF16") p.q = Quelle::BF16;
        else { grund = p.name + ": dtype " + f[2] + " (nur F16/F32/BF16)"; return false; }
        {
            const std::string & s = f[3];
            size_t a = 0;
            for (size_t e;; a = e + 1) {
                e = s.find(',', a);
                int64_t v = 0;
                if (!zahl(s.substr(a, e == std::string::npos ? std::string::npos : e - a), v) || v <= 0) {
                    grund = p.name + ": Form " + s + " ungültig";
                    return false;
                }
                p.ne.push_back(v);
                if (e == std::string::npos) break;
            }
            if (p.ne.size() > 4) {
                // ggml kennt höchstens 4 Achsen: nachfolgende Achsen der Länge 1 (torch-Ende vorn) dürfen entfallen, sonst die
                // letzten zusammenfassen (Faltungskerne 3D [KW, KH, KT, IC, OC] -> [KW, KH, KT, IC*OC], wie ggml_conv_3d_direct)
                int64_t rest = 1;
                for (size_t i = 3; i < p.ne.size(); ++i) rest *= p.ne[i];
                p.ne.resize(3);
                p.ne.push_back(rest);
            }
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
            int64_t bb = 0;
            t.archiv = f[6 + 3 * i];
            t.mitglied = f[7 + 3 * i];
            if (!zahl(f[8 + 3 * i], bb)) { grund = p.name + ": Teilbytes ungültig"; return false; }
            t.bytes = uint64_t(bb);
            summe += t.bytes;
            p.teile.push_back(t);
        }
        int64_t elemente = 1;
        for (int64_t v : p.ne) elemente *= v;
        const uint64_t soll = uint64_t(elemente) * (p.q == Quelle::F32 ? 4 : 2);
        if (summe != p.bytes || soll != p.bytes) {
            grund = p.name + ": Bytes " + std::to_string(p.bytes) + " passen nicht (Form " + std::to_string(soll) + ", Teile " +
                    std::to_string(summe) + ")";
            return false;
        }
        aus.push_back(std::move(p));
    }
    if (mo->familie.empty()) { grund = "Plan ohne Zeile F (Familie)"; return false; }
    static const char * bekannt[] = {"vae_kl", "clip_text", "oobleck_vae", "vae_wan", "clip_vision"};
    if (std::none_of(std::begin(bekannt), std::end(bekannt), [&](const char * x) { return mo->familie == x; })) {
        grund = "Familie " + mo->familie + " hat keinen Graphen (gebaut: vae_kl, clip_text, oobleck_vae, vae_wan, clip_vision)";
        return false;
    }
    return true;
}

ggml_backend_t backend_waehlen(int geraet, std::string & grund) {
    ggml_backend_dev_t dev = nullptr;
    if (geraet < 0) {
        dev = m.backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!dev) grund = "CPU-Backend nicht verfügbar (ggml-cpu im Ordner?)";
    } else {
        int n = 0;
        for (size_t i = 0; i < m.backend_dev_count(); ++i) {
            ggml_backend_dev_t d = m.backend_dev_get(i);
            if (m.backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
            if (n++ == geraet) { dev = d; break; }
        }
        if (!dev) grund = "Karte " + std::to_string(geraet) + " nicht gefunden (" + std::to_string(n) + " GPU-Geräte; ggml-cuda im Ordner?)";
    }
    return dev ? m.backend_dev_init(dev, nullptr) : nullptr;
}

// Zieltyp: BF16 immer F32; F16-Matrizen (2 Achsen) bleiben ohne f32 F16; sonst F32
ggml_type zieltyp(const Modell * mo, const PlanT & p) {
    if (p.q == Quelle::F16 && !mo->f32 && p.ne.size() == 2) return GGML_TYPE_F16;
    return GGML_TYPE_F32;
}

// weight_norm-Paare und die Rechnung der abgeleiteten Gewichte (einmal nach dem Laden)
bool vorbereiten(Modell * mo, const std::vector<std::string> & paare, std::string & grund) {
    if (paare.empty()) return true;
    const size_t n = m.tensor_overhead() * (paare.size() * 16 + 16) + m.graph_overhead_custom(KNOTEN, false);
    std::vector<uint8_t> meta(n);
    ggml_init_params ip = {n, meta.data(), true};
    ggml_context * c = m.init(ip);
    ggml_cgraph * gf = m.new_graph_custom(c, KNOTEN, false);
    for (const std::string & basis : paare) {
        ggml_tensor * v = mo->w(basis + ".weight_v");
        ggml_tensor * gg = mo->w(basis + ".weight_g");
        ggml_tensor * ziel = mo->w(basis + ".weight");
        const int64_t spalten = v->ne[int(std::max(0, [&] { int k = 3; while (k > 0 && v->ne[k] == 1) --k; return k; }()))];
        const int64_t zeilen = m.nelements(v) / spalten;
        ggml_tensor * v2 = m.reshape_2d(c, v, zeilen, spalten);
        ggml_tensor * norm = m.sqrt(c, m.sum_rows(c, m.sqr(c, v2)));          // [1, spalten]
        ggml_tensor * fak = m.div(c, m.reshape_2d(c, gg, 1, spalten), norm);       // g / ||v||
        ggml_tensor * w2 = m.mul(c, v2, fak);
        m.build_forward_expand(gf, m.cpy(c, w2, m.reshape_2d(c, ziel, zeilen, spalten)));
    }
    ggml_gallocr_t ga = m.gallocr_new(m.backend_get_default_buffer_type(mo->backend));
    bool gut = m.gallocr_alloc_graph(ga, gf);
    if (!gut) grund = "Rechenpuffer der Vorbereitung nicht belegbar";
    else if (m.backend_graph_compute(mo->backend, gf) != GGML_STATUS_SUCCESS) {
        grund = "Vorbereitung (weight_norm) nicht gerechnet";
        gut = false;
    }
    m.gallocr_free(ga);
    m.free(c);
    return gut;
}

}  // namespace

U7M_EXPORT int u7g_medien_fassung() { return MEDIEN_FASSUNG; }

// Laden: Plan (F, P, W), faeden (CPU), f32 (0: F16-Matrizen bleiben F16, 1: alles F32), geraet (< 0 CPU, sonst Karte); Handle > 0
U7M_EXPORT int64_t u7g_medien_laden(const char * plan, int faeden, int f32, int geraet) {
    std::string grund;
    if (!binden(grund)) {
        u7g_intern_fehler(grund);
        return -1;
    }
    const double t0 = jetzt();
    auto * mo = new Modell();
    mo->faeden = faeden > 0 ? faeden : 4;
    mo->f32 = f32 != 0;
    mo->geraet = geraet;
    std::vector<PlanT> plan_t;
    if (!plan_lesen(mo, plan, plan_t, grund)) {
        u7g_intern_fehler("Medien-Plan: " + grund);
        delete mo;
        return -2;
    }
    mo->backend = backend_waehlen(geraet, grund);
    if (!mo->backend) {
        u7g_intern_fehler("Medien: " + grund);
        delete mo;
        return -4;
    }
    if (geraet < 0) {
        ggml_backend_dev_t dev = m.backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (auto * reg = m.backend_dev_backend_reg(dev)) {
            auto setzen = reinterpret_cast<ggml_backend_set_n_threads_t>(m.backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
            if (setzen) setzen(mo->backend, mo->faeden);
        }
    }
    // weight_norm-Paare: <x>.weight_g + <x>.weight_v -> abgeleitetes <x>.weight (F32, Form von v)
    std::unordered_map<std::string, const PlanT *> nach_name;
    for (const auto & p : plan_t) nach_name[p.name] = &p;
    std::vector<std::string> paare;
    for (const auto & p : plan_t)
        if (endet(p.name, ".weight_v")) {
            const std::string basis = p.name.substr(0, p.name.size() - 9);
            if (nach_name.count(basis + ".weight_g")) paare.push_back(basis);
        }
    ggml_init_params ip = {m.tensor_overhead() * (plan_t.size() + paare.size() + 16), nullptr, true};
    mo->ctx_w = m.init(ip);
    std::vector<ggml_tensor *> ziel(plan_t.size());
    for (size_t i = 0; i < plan_t.size(); ++i) {
        const PlanT & p = plan_t[i];
        ziel[i] = m.new_tensor(mo->ctx_w, zieltyp(mo, p), int(p.ne.size()), p.ne.data());
        m.set_name(ziel[i], p.name.substr(0, GGML_MAX_NAME - 1).c_str());
        if (mo->t.count(p.name)) {
            u7g_intern_fehler("Medien-Plan: " + p.name + " doppelt");
            delete mo;
            return -3;
        }
        mo->t[p.name] = ziel[i];
    }
    for (const std::string & basis : paare) {
        const PlanT & v = *nach_name[basis + ".weight_v"];
        if (mo->t.count(basis + ".weight")) {
            u7g_intern_fehler("Medien-Plan: " + basis + ".weight neben weight_g/weight_v");
            delete mo;
            return -3;
        }
        ggml_tensor * t = m.new_tensor(mo->ctx_w, GGML_TYPE_F32, int(v.ne.size()), v.ne.data());
        m.set_name(t, (basis + ".weight").substr(0, GGML_MAX_NAME - 1).c_str());
        mo->t[basis + ".weight"] = t;
    }
    ggml_backend_buffer_type_t buft = m.backend_get_default_buffer_type(mo->backend);
    mo->puffer_w = m.backend_alloc_ctx_tensors_from_buft(mo->ctx_w, buft);
    if (!mo->puffer_w) {
        u7g_intern_fehler("Medien: Gewichtspuffer nicht belegbar");
        delete mo;
        return -6;
    }
    const double t_lesen = jetzt();
    std::atomic<size_t> naechster{0};
    std::atomic<uint64_t> gelesen{0};
    std::mutex fehler_sperre;
    std::string erster_fehler;
    const bool host = m.backend_buffer_is_host(mo->puffer_w);
    auto arbeit = [&]() {
        void * leser = u7g_intern_leser_neu();
        std::vector<uint8_t> roh;
        std::vector<float> f;
        for (size_t i; (i = naechster.fetch_add(1)) < plan_t.size();) {
            const PlanT & pt = plan_t[i];
            ggml_tensor * t = ziel[i];
            const bool gleich = (pt.q == Quelle::F16 && t->type == GGML_TYPE_F16) || (pt.q == Quelle::F32 && t->type == GGML_TYPE_F32);
            const bool direkt = host && gleich;
            uint8_t * z = direkt ? static_cast<uint8_t *>(t->data) : (roh.resize(pt.bytes), roh.data());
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
                if (gleich) {
                    m.backend_tensor_set(t, roh.data(), 0, pt.bytes);
                } else {
                    const int64_t n = int64_t(pt.bytes / 2);
                    f.resize(size_t(n));
                    if (pt.q == Quelle::F16) {
                        m.fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(roh.data()), f.data(), n);
                    } else {   // BF16 -> F32 exakt (obere 16 Bit)
                        const uint16_t * s = reinterpret_cast<const uint16_t *>(roh.data());
                        for (int64_t j = 0; j < n; ++j) {
                            const uint32_t u = uint32_t(s[j]) << 16;
                            std::memcpy(&f[size_t(j)], &u, 4);
                        }
                    }
                    m.backend_tensor_set(t, f.data(), 0, size_t(n) * 4);
                }
            }
            gelesen += pt.bytes;
        }
        u7g_intern_leser_frei(leser);
    };
    {
        const int n = std::max(1, std::min<int>(mo->faeden, int(plan_t.size())));
        std::vector<std::thread> fs;
        for (int i = 0; i < n; ++i) fs.emplace_back(arbeit);
        for (auto & x : fs) x.join();
    }
    if (!erster_fehler.empty()) {
        u7g_intern_fehler("Medien laden: " + erster_fehler);
        delete mo;
        return -7;
    }
    mo->lese_s = jetzt() - t_lesen;
    mo->bytes_gelesen = gelesen.load();
    const double t_vorb = jetzt();
    if (!vorbereiten(mo, paare, grund)) {
        u7g_intern_fehler("Medien laden: " + grund);
        delete mo;
        return -8;
    }
    mo->vorb_s = jetzt() - t_vorb;
    mo->galloc = m.gallocr_new(buft);
    mo->lade_s = jetzt() - t0;
    return reinterpret_cast<int64_t>(mo);
}

// Rechnen: was = Aufgabe der Familie ('dekodieren', 'kodieren'); ein = Eingabe (float32, bei clip_text int32) mit ein_ne[4] in
// ggml-Reihenfolge (numpy-Form umgekehrt); aus = nullptr: nur die Ausgabeform nach aus_ne[4] (kein Rechnen); sonst aus_n Werte. 0 = gut
U7M_EXPORT int u7g_medien_rechnen(int64_t h, const char * was, const void * ein, const int64_t * ein_ne, float * aus, int64_t aus_n,
                                  int64_t * aus_ne) {
    auto * mo = reinterpret_cast<Modell *>(h);
    const std::string aufgabe = was ? was : "";
    const std::string fam = mo->familie;
    const bool ids = fam == "clip_text";
    const char * soll = (fam == "clip_text" || fam == "clip_vision") ? "kodieren" : "dekodieren";
    if (aufgabe != soll) {
        u7g_intern_fehler("Medien " + fam + ": Aufgabe '" + aufgabe + "' (gebaut: " + soll + ")");
        return -1;
    }
    int64_t ne[4];
    for (int i = 0; i < 4; ++i) {
        ne[i] = ein_ne[i];
        if (ne[i] < 1) {
            u7g_intern_fehler("Medien " + fam + ": Eingabeform ungültig");
            return -1;
        }
    }
    const double t0 = jetzt();
    const size_t n_meta = m.tensor_overhead() * KNOTEN + m.graph_overhead_custom(KNOTEN, false);
    mo->meta.resize(n_meta);
    ggml_init_params ip = {n_meta, mo->meta.data(), true};
    Bau b{mo, m.init(ip), {}, {}, {}};
    ggml_cgraph * gf = m.new_graph_custom(b.c, KNOTEN, false);
    ggml_tensor * x = m.new_tensor(b.c, ids ? GGML_TYPE_I32 : GGML_TYPE_F32, ids ? 1 : 4, ne);
    m.set_name(x, "eingabe");
    m.set_input(x);
    ggml_tensor * y = nullptr;
    std::string formfehler;
    if (fam == "vae_kl") {
        ggml_tensor * k = mo->w("post_quant_conv.weight") ? mo->w("post_quant_conv.weight") : mo->w("decoder.conv_in.weight");
        if (ne[3] != 1 || (k && ne[2] != k->ne[2])) formfehler = "Latente [1, " + std::to_string(k ? k->ne[2] : 0) + ", h, w] erwartet";
        else y = vae_kl_dekodieren(b, x);
    } else if (fam == "clip_text") {
        if (ne[1] != 1 || ne[2] != 1 || ne[3] != 1) formfehler = "Token [n] erwartet";
        else {
            ggml_tensor * tok = mo->w("embeddings.token_embedding.weight");
            const int32_t * id = static_cast<const int32_t *>(ein);
            for (int64_t i = 0; tok && i < ne[0]; ++i)
                if (id[i] < 0 || id[i] >= tok->ne[1]) {
                    formfehler = "Token " + std::to_string(id[i]) + " außerhalb des Vokabulars";
                    break;
                }
            if (formfehler.empty()) y = clip_text_kodieren(b, x);
        }
    } else if (fam == "oobleck_vae") {
        ggml_tensor * k = mo->w("decoder.conv1.weight");
        if (ne[2] != 1 || ne[3] != 1 || (k && ne[1] != k->ne[1])) formfehler = "Latente [1, " + std::to_string(k ? k->ne[1] : 0) + ", L] erwartet";
        else y = oobleck_dekodieren(b, x);
    } else if (fam == "vae_wan") {
        ggml_tensor * k = mo->w("decoder.conv1.weight");
        ggml_tensor * kb = mo->w("decoder.conv1.bias");
        const int64_t zk = (k && kb) ? k->ne[3] / kb->ne[0] : 0;
        if (ne[3] != zk) formfehler = "Latente [1, " + std::to_string(zk) + ", T, h, w] erwartet (ohne Stapelachse als [" +
                                      std::to_string(zk) + ", T, h, w])";
        else y = vae_wan_dekodieren(b, x);
    } else if (fam == "clip_vision") {
        if (ne[3] != 1) formfehler = "Bildfelder [gh, gw, D] erwartet (ein Bild)";
        else y = clip_vision_kodieren(b, x);
    }
    int r = 0;
    std::string grund;
    if (!formfehler.empty()) {
        grund = formfehler;
        r = -1;
    } else if (!b.fehlt.empty()) {
        std::string t;
        for (size_t i = 0; i < b.fehlt.size() && i < 8; ++i) t += (i ? ", " : "") + b.fehlt[i];
        grund = std::to_string(b.fehlt.size()) + " Tensoren fehlen im Plan (" + t + ")";
        r = -5;
    } else if (!y) {
        grund = b.grund.empty() ? "Graph nicht gebaut" : b.grund;
        r = -5;
    }
    if (r == 0) {
        for (int i = 0; i < 4; ++i) aus_ne[i] = y->ne[i];
        if (aus) {
            if (aus_n != m.nelements(y)) {
                grund = "Ausgabe braucht " + std::to_string(m.nelements(y)) + " Werte";
                r = -1;
            }
        }
    }
    if (r == 0 && aus) {
        if (y->type != GGML_TYPE_F32) y = m.cpy(b.c, y, m.new_tensor(b.c, GGML_TYPE_F32, 4, y->ne));
        m.set_output(y);
        m.build_forward_expand(gf, y);
        if (mo->geraet >= 0) {
            for (int i = 0; i < m.graph_n_nodes(gf); ++i) {
                ggml_tensor * k = m.graph_node(gf, i);
                if (!m.backend_supports_op(mo->backend, k)) {
                    grund = std::string("Karte kann ") + m.op_desc(k) + " nicht rechnen (Knoten " + std::to_string(i) + ")";
                    r = -6;
                    break;
                }
            }
        }
        if (r == 0 && !m.gallocr_alloc_graph(mo->galloc, gf)) {
            grund = "Rechenpuffer nicht belegbar (ggml_gallocr_alloc_graph)";
            r = -2;
        }
        if (r == 0) {
            const size_t n_ein = size_t(ne[0] * ne[1] * ne[2] * ne[3]) * 4;
            m.backend_tensor_set(x, ein, 0, n_ein);
            for (auto & e : b.eingaben) m.backend_tensor_set(e.first, e.second.data(), 0, e.second.size());
            if (m.backend_graph_compute(mo->backend, gf) != GGML_STATUS_SUCCESS) {
                grund = "ggml_backend_graph_compute gescheitert";
                r = -3;
            } else {
                m.backend_tensor_get(y, aus, 0, size_t(aus_n) * 4);
                mo->rechenpuffer = std::max<uint64_t>(mo->rechenpuffer, m.gallocr_get_buffer_size(mo->galloc, 0));
                mo->rechnen_s = jetzt() - t0;
            }
        }
    }
    m.free(b.c);
    if (r) u7g_intern_fehler("Medien " + fam + " " + aufgabe + ": " + grund);
    return r;
}

// Zahlen: lade_s, lese_s, bytes_gelesen, gewichte_bytes, faeden, f32, vorbereiten_s, rechnen_s (letzte), rechenpuffer_bytes, geraet
U7M_EXPORT int u7g_medien_zahlen(int64_t h, double * aus, int n) {
    auto * mo = reinterpret_cast<Modell *>(h);
    uint64_t gw = 0;
    for (auto & kv : mo->t) gw += m.nbytes(kv.second);
    const double z[10] = {mo->lade_s, mo->lese_s, double(mo->bytes_gelesen), double(gw), double(mo->faeden), mo->f32 ? 1.0 : 0.0,
                          mo->vorb_s, mo->rechnen_s, double(mo->rechenpuffer), double(mo->geraet)};
    const int k = std::min(n, 10);
    for (int i = 0; i < k; ++i) aus[i] = z[i];
    return k;
}

U7M_EXPORT void u7g_medien_freigeben(int64_t h) { delete reinterpret_cast<Modell *>(h); }
