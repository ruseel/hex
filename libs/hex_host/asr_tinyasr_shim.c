// Thin synchronous C11 shim over dkaraush/tinyasr (macOS, Linux, Windows).
// Mirrors the hex_asr_shim_* ABI shape (see asr_shim.c) under hex_tinyasr_shim_*
// symbols so libs/hex_host/asr_tinyasr.blood can offer tinyasr as a selectable
// hex_asr.AsrEngine next to transcribe.cpp. Zero business logic: the Blood
// worker owns queues/cancellation; this file only adapts tinyasr's JSON
// word/event output to the shim's text + timing-row contract.
//
// Model selection: a ".tzf" model path selects this engine (see the dispatch
// layer in asr_tinyasr.blood). tinyasr also needs the Silero VAD model:
// $BLOOD_HEX_TINYASR_VAD, else "silero_vad.onnx" next to the .tzf file.
// Optional paragraph model: $BLOOD_HEX_TINYASR_PARA (.tpar file).
// Language: the run's language when set, else $BLOOD_HEX_TINYASR_LANG, else
// the model's first language. tinyasr recognizes exactly one language per
// session/file and never guesses, so an unsupported language is an error.
#include "hex_host.h"
#include "tinyasr.h"
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char *buf;
    size_t len;
    size_t cap;
} Buf;

typedef struct {
    char *text;
    int64_t t0_ms;
    int64_t t1_ms;
} Word;

typedef struct {
    tinyasr_models *models;
    tinyasr_session *session;
    atomic_bool abort_flag;
    char *last_text;
    size_t last_text_len;
    Buf committed;
    Buf partial;
    bool partial_join_first;
    Word *words;
    size_t n_words;
    size_t cap_words;
} HexTinyAsrShim;

static bool buf_reserve(Buf *b, size_t extra) {
    if (b->len + extra + 1u <= b->cap) return true;
    size_t cap = b->cap ? b->cap : 256u;
    while (cap < b->len + extra + 1u) cap *= 2u;
    char *next = (char *)realloc(b->buf, cap);
    if (!next) return false;
    b->buf = next;
    b->cap = cap;
    return true;
}

static bool buf_push(Buf *b, const char *s, size_t n) {
    if (!buf_reserve(b, n)) return false;
    memcpy(b->buf + b->len, s, n);
    b->len += n;
    b->buf[b->len] = '\0';
    return true;
}

static void buf_clear(Buf *b) {
    b->len = 0;
    if (b->buf) b->buf[0] = '\0';
}

// Appends one recognized word honoring tinyasr's join flag (no space before).
static bool buf_push_word(Buf *b, const char *text, size_t n, bool join) {
    if (n == 0) return true;
    if (b->len > 0 && !join && !buf_push(b, " ", 1u)) return false;
    return buf_push(b, text, n);
}

static char *dup_range(const char *s, size_t n) {
    char *out = (char *)malloc(n + 1u);
    if (!out) return NULL;
    memcpy(out, s, n);
    out[n] = '\0';
    return out;
}

static uint64_t put_err(uint8_t *out, size_t cap, const char *msg) {
    size_t len = msg ? strlen(msg) : 0u;
    uint64_t n = hex_utf8_safe_prefix(msg, len, cap);
    if (out && n > 0) memcpy(out, msg, (size_t)n);
    return n;
}

static int64_t fail_meta(uint64_t *meta, size_t mcap, uint8_t *out, size_t ocap, const char *msg) {
    uint64_t n = put_err(out, ocap, msg);
    if (meta && mcap >= 1u) meta[0] = n;
    return -1;
}

static int64_t stash_text(HexTinyAsrShim *s, const char *txt, size_t len, uint8_t *out, size_t out_cap) {
    free(s->last_text);
    s->last_text = dup_range(txt ? txt : "", len);
    s->last_text_len = s->last_text ? len : 0u;
    if (s->last_text_len > 0 && s->last_text_len <= out_cap && out) memcpy(out, txt, len);
    return (int64_t)s->last_text_len;
}

uint64_t hex_tinyasr_shim_copy_text(uint64_t handle, uint8_t *out, size_t out_cap) {
    HexTinyAsrShim *s = (HexTinyAsrShim *)(uintptr_t)handle;
    if (!s || !s->last_text || !out || out_cap == 0) return 0;
    uint64_t n = s->last_text_len < out_cap ? s->last_text_len : out_cap;
    memcpy(out, s->last_text, (size_t)n);
    return n;
}

// ---- tinyasr JSON word/event parsing ----
// Word objects: {"text":"...","start":0.60,"end":0.64} with optional
// ,"join":true. Session events wrap word arrays under "words" (commit /
// replace) or "open"+"tail" (partial); "eou" carries no words.

typedef struct {
    const char *p;
} Json;

static void json_ws(Json *j) {
    while (*j->p == ' ' || *j->p == '\n' || *j->p == '\r' || *j->p == '\t') j->p++;
}

static bool json_expect(Json *j, char c) {
    json_ws(j);
    if (*j->p != c) return false;
    j->p++;
    return true;
}

static bool buf_push_utf8(Buf *b, uint32_t cp) {
    char tmp[4];
    size_t n = 0;
    if (cp < 0x80u) {
        tmp[n++] = (char)cp;
    } else if (cp < 0x800u) {
        tmp[n++] = (char)(0xC0u | (cp >> 6));
        tmp[n++] = (char)(0x80u | (cp & 0x3Fu));
    } else if (cp < 0x10000u) {
        tmp[n++] = (char)(0xE0u | (cp >> 12));
        tmp[n++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        tmp[n++] = (char)(0x80u | (cp & 0x3Fu));
    } else {
        tmp[n++] = (char)(0xF0u | (cp >> 18));
        tmp[n++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        tmp[n++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        tmp[n++] = (char)(0x80u | (cp & 0x3Fu));
    }
    return buf_push(b, tmp, n);
}

static bool json_hex4(Json *j, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        char c = *j->p;
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        else return false;
        j->p++;
    }
    *out = v;
    return true;
}

// Parses a JSON string into out (cleared first). Cursor must sit on '"'.
static bool json_string(Json *j, Buf *out) {
    json_ws(j);
    if (*j->p != '"') return false;
    j->p++;
    buf_clear(out);
    while (*j->p && *j->p != '"') {
        unsigned char c = (unsigned char)*j->p++;
        if (c != '\\') {
            if (!buf_push(out, (const char *)&c, 1u)) return false;
            continue;
        }
        char e = *j->p++;
        switch (e) {
            case '"': case '\\': case '/':
                if (!buf_push(out, &e, 1u)) return false;
                break;
            case 'b': if (!buf_push(out, "\b", 1u)) return false; break;
            case 'f': if (!buf_push(out, "\f", 1u)) return false; break;
            case 'n': if (!buf_push(out, "\n", 1u)) return false; break;
            case 'r': if (!buf_push(out, "\r", 1u)) return false; break;
            case 't': if (!buf_push(out, "\t", 1u)) return false; break;
            case 'u': {
                uint32_t cp = 0;
                if (!json_hex4(j, &cp)) return false;
                if (cp >= 0xD800u && cp <= 0xDBFFu && j->p[0] == '\\' && j->p[1] == 'u') {
                    const char *save = j->p;
                    uint32_t lo = 0;
                    j->p += 2;
                    if (json_hex4(j, &lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                    } else {
                        j->p = save;
                    }
                }
                if (!buf_push_utf8(out, cp)) return false;
                break;
            }
            default: return false;
        }
    }
    if (*j->p != '"') return false;
    j->p++;
    return true;
}

static bool json_skip_value(Json *j) {
    json_ws(j);
    if (*j->p == '"') {
        Buf scratch = {0};
        bool ok = json_string(j, &scratch);
        free(scratch.buf);
        return ok;
    }
    if (*j->p == '{' || *j->p == '[') {
        char open = *j->p;
        char close = open == '{' ? '}' : ']';
        j->p++;
        json_ws(j);
        if (*j->p == close) { j->p++; return true; }
        for (;;) {
            if (open == '{') {
                Buf scratch = {0};
                bool ok = json_string(j, &scratch);
                free(scratch.buf);
                if (!ok || !json_expect(j, ':')) return false;
            }
            if (!json_skip_value(j)) return false;
            json_ws(j);
            if (*j->p == ',') { j->p++; continue; }
            if (*j->p == close) { j->p++; return true; }
            return false;
        }
    }
    // number / true / false / null
    while (*j->p && strchr("-+0123456789.eEtruefalsn", *j->p)) j->p++;
    return true;
}

typedef struct {
    Buf text;
    double start;
    double end;
    bool join;
} JsonWord;

static bool json_word(Json *j, JsonWord *w) {
    buf_clear(&w->text);
    w->start = 0;
    w->end = 0;
    w->join = false;
    if (!json_expect(j, '{')) return false;
    json_ws(j);
    if (*j->p == '}') { j->p++; return true; }
    for (;;) {
        Buf key = {0};
        bool ok = json_string(j, &key) && json_expect(j, ':');
        if (ok && key.buf && strcmp(key.buf, "text") == 0) {
            ok = json_string(j, &w->text);
        } else if (ok && key.buf && (strcmp(key.buf, "start") == 0 || strcmp(key.buf, "end") == 0)) {
            json_ws(j);
            char *endp = NULL;
            double v = strtod(j->p, &endp);
            ok = endp != j->p;
            if (ok) {
                if (key.buf[0] == 's') w->start = v; else w->end = v;
                j->p = endp;
            }
        } else if (ok && key.buf && strcmp(key.buf, "join") == 0) {
            json_ws(j);
            if (strncmp(j->p, "true", 4u) == 0) { w->join = true; j->p += 4; }
            else if (strncmp(j->p, "false", 5u) == 0) { j->p += 5; }
            else ok = false;
        } else if (ok) {
            ok = json_skip_value(j);
        }
        free(key.buf);
        if (!ok) return false;
        json_ws(j);
        if (*j->p == ',') { j->p++; continue; }
        if (*j->p == '}') { j->p++; return true; }
        return false;
    }
}

// Parses a word array, appending each word to text (join-aware) and, when
// keep_words is set, to the handle's timing rows.
static bool json_word_array(Json *j, HexTinyAsrShim *s, Buf *text, bool keep_words, bool *first_join) {
    if (!json_expect(j, '[')) return false;
    json_ws(j);
    if (*j->p == ']') { j->p++; return true; }
    bool first = true;
    for (;;) {
        JsonWord w = {{0}, 0, 0, false};
        bool ok = json_word(j, &w);
        if (ok && first && first_join) *first_join = w.join;
        if (ok) ok = buf_push_word(text, w.text.buf ? w.text.buf : "", w.text.len, w.join);
        if (ok && keep_words) {
            if (s->n_words == s->cap_words) {
                size_t cap = s->cap_words ? s->cap_words * 2u : 64u;
                Word *next = (Word *)realloc(s->words, cap * sizeof(Word));
                if (!next) ok = false;
                else { s->words = next; s->cap_words = cap; }
            }
            if (ok) {
                Word *row = &s->words[s->n_words];
                row->text = dup_range(w.text.buf ? w.text.buf : "", w.text.len);
                row->t0_ms = (int64_t)(w.start * 1000.0 + 0.5);
                row->t1_ms = (int64_t)(w.end * 1000.0 + 0.5);
                if (!row->text) ok = false;
                else s->n_words++;
            }
        }
        free(w.text.buf);
        if (!ok) return false;
        first = false;
        json_ws(j);
        if (*j->p == ',') { j->p++; continue; }
        if (*j->p == ']') { j->p++; return true; }
        return false;
    }
}

// Applies one session event array to committed/partial state.
static bool apply_events(HexTinyAsrShim *s, const char *json) {
    if (!json) return true;
    Json j = {json};
    if (!json_expect(&j, '[')) return false;
    json_ws(&j);
    if (*j.p == ']') return true;
    for (;;) {
        if (!json_expect(&j, '{')) return false;
        char type[16] = "";
        bool saw_partial = false;
        json_ws(&j);
        if (*j.p != '}') {
            for (;;) {
                Buf key = {0};
                bool ok = json_string(&j, &key) && json_expect(&j, ':');
                if (ok && key.buf && strcmp(key.buf, "type") == 0) {
                    Buf val = {0};
                    ok = json_string(&j, &val);
                    if (ok && val.buf) snprintf(type, sizeof(type), "%s", val.buf);
                    free(val.buf);
                } else if (ok && key.buf && strcmp(key.buf, "words") == 0) {
                    if (strcmp(type, "replace") == 0) buf_clear(&s->committed);
                    ok = json_word_array(&j, s, &s->committed, false, NULL);
                } else if (ok && key.buf && (strcmp(key.buf, "open") == 0 || strcmp(key.buf, "tail") == 0)) {
                    if (!saw_partial) {
                        buf_clear(&s->partial);
                        s->partial_join_first = false;
                        saw_partial = true;
                    }
                    bool first_join = false;
                    // tail words join onto open words inside the same buffer;
                    // only the very first partial word's join flag is kept.
                    bool track = key.buf[0] == 'o';
                    ok = json_word_array(&j, s, &s->partial, false, track ? &first_join : NULL);
                    if (track) s->partial_join_first = first_join;
                } else if (ok) {
                    ok = json_skip_value(&j);
                }
                free(key.buf);
                if (!ok) return false;
                json_ws(&j);
                if (*j.p == ',') { j.p++; continue; }
                break;
            }
        }
        if (!json_expect(&j, '}')) return false;
        json_ws(&j);
        if (*j.p == ',') { j.p++; continue; }
        if (*j.p == ']') return true;
        return false;
    }
}

static bool full_text(HexTinyAsrShim *s, Buf *out) {
    buf_clear(out);
    if (s->committed.len > 0 && !buf_push(out, s->committed.buf, s->committed.len)) return false;
    if (s->partial.len > 0) {
        if (out->len > 0 && !s->partial_join_first && !buf_push(out, " ", 1u)) return false;
        if (!buf_push(out, s->partial.buf, s->partial.len)) return false;
    }
    return true;
}

static void clear_words(HexTinyAsrShim *s) {
    for (size_t i = 0; i < s->n_words; i++) free(s->words[i].text);
    s->n_words = 0;
}

// ---- model load ----

static bool sibling_path(const char *model_path, const char *name, char *out, size_t cap) {
    const char *slash = strrchr(model_path, '/');
    const char *bslash = strrchr(model_path, '\\');
    if (bslash && (!slash || bslash > slash)) slash = bslash;
    size_t dir_len = slash ? (size_t)(slash - model_path + 1) : 0u;
    if (dir_len + strlen(name) + 1u > cap) return false;
    memcpy(out, model_path, dir_len);
    strcpy(out + dir_len, name);
    return true;
}

uint64_t hex_tinyasr_shim_load(const uint8_t *path, size_t path_len, uint64_t use_gpu, uint64_t n_threads,
                               uint64_t *out_caps, size_t caps_cap, uint8_t *out_err, size_t err_cap) {
    (void)use_gpu; // tinyasr is CPU-only
    if (!path || path_len == 0 || path_len > 4095u || memchr(path, '\0', path_len) != NULL) {
        uint64_t n = put_err(out_err, err_cap, "invalid model path");
        if (out_caps && caps_cap >= 1u) out_caps[0] = n;
        return 0;
    }
    char cpath[4096];
    memcpy(cpath, path, path_len);
    cpath[path_len] = '\0';

    char vad_path[4096];
    const char *vad_env = getenv("BLOOD_HEX_TINYASR_VAD");
    if (vad_env && vad_env[0] != '\0') {
        snprintf(vad_path, sizeof(vad_path), "%s", vad_env);
    } else if (!sibling_path(cpath, "silero_vad.onnx", vad_path, sizeof(vad_path))) {
        uint64_t n = put_err(out_err, err_cap, "tinyasr: model path too long");
        if (out_caps && caps_cap >= 1u) out_caps[0] = n;
        return 0;
    }

    char err[512] = "";
    tinyasr_models *models = tinyasr_load_file(cpath, vad_path, err, sizeof(err));
    if (!models) {
        char msg[640];
        snprintf(msg, sizeof(msg), "tinyasr_load_file: %s (vad: %s)", err[0] ? err : "unknown error", vad_path);
        uint64_t n = put_err(out_err, err_cap, msg);
        if (out_caps && caps_cap >= 1u) out_caps[0] = n;
        return 0;
    }
    const char *para = getenv("BLOOD_HEX_TINYASR_PARA");
    if (para && para[0] != '\0') {
        err[0] = '\0';
        if (!tinyasr_set_para_file(models, para, err, sizeof(err))) {
            char msg[640];
            snprintf(msg, sizeof(msg), "tinyasr_set_para_file: %s", err[0] ? err : "unknown error");
            tinyasr_free(models);
            uint64_t n = put_err(out_err, err_cap, msg);
            if (out_caps && caps_cap >= 1u) out_caps[0] = n;
            return 0;
        }
    }
    uint32_t threads = n_threads > 0 ? (n_threads > 64u ? 64u : (uint32_t)n_threads) : 4u;
    tinyasr_set_threads(models, threads);

    HexTinyAsrShim *h = (HexTinyAsrShim *)calloc(1, sizeof(*h));
    if (!h) {
        tinyasr_free(models);
        uint64_t n = put_err(out_err, err_cap, "out of memory");
        if (out_caps && caps_cap >= 1u) out_caps[0] = n;
        return 0;
    }
    h->models = models;
    atomic_init(&h->abort_flag, false);

    if (out_caps && caps_cap >= 6u) {
        out_caps[0] = 1u; // supports_streaming
        out_caps[1] = 0u; // supports_lang_detect (tinylid is a separate step)
        out_caps[2] = 0u; // max_audio_ms (unbounded; file API windows internally)
        out_caps[3] = tinyasr_lang_count(models);
        out_caps[4] = 0u; // vocab_support: none
        out_caps[5] = 0u; // accepts_parakeet_buffered_stream
        if (caps_cap >= 7u) out_caps[6] = 0u; // backend: cpu
    }
    return (uint64_t)(uintptr_t)h;
}

void hex_tinyasr_shim_free(uint64_t handle) {
    HexTinyAsrShim *s = (HexTinyAsrShim *)(uintptr_t)handle;
    if (!s) return;
    if (s->session) tinyasr_session_free(s->session);
    if (s->models) tinyasr_free(s->models);
    clear_words(s);
    free(s->words);
    free(s->committed.buf);
    free(s->partial.buf);
    free(s->last_text);
    free(s);
}

void hex_tinyasr_shim_set_abort(uint64_t handle, uint64_t aborted) {
    HexTinyAsrShim *s = (HexTinyAsrShim *)(uintptr_t)handle;
    if (s) atomic_store_explicit(&s->abort_flag, aborted != 0, memory_order_release);
}

static bool aborted(HexTinyAsrShim *s) {
    return atomic_load_explicit(&s->abort_flag, memory_order_acquire);
}

// Resolves the one language for a run; see the file header. Writes into buf.
static void resolve_lang(HexTinyAsrShim *s, const uint8_t *lang, size_t lang_len, char *buf, size_t cap) {
    if (lang && lang_len > 0) {
        uint64_t n = hex_utf8_safe_prefix((const char *)lang, lang_len, cap - 1u);
        memcpy(buf, lang, (size_t)n);
        buf[n] = '\0';
        return;
    }
    const char *env = getenv("BLOOD_HEX_TINYASR_LANG");
    if (env && env[0] != '\0') {
        snprintf(buf, cap, "%s", env);
        return;
    }
    const char *first = tinyasr_lang(s->models, 0);
    snprintf(buf, cap, "%s", first ? first : "");
}

// ---- offline transcription (tinyasr file API) ----

// Returns text_len (>= 0), -2 if aborted, or -1 on error (out_meta[0] = err_len).
// Vocabulary arguments are accepted for ABI parity and ignored (no vocab support).
int64_t hex_tinyasr_shim_transcribe(
    uint64_t handle, const float *pcm, size_t n_samples,
    const uint8_t *lang, size_t lang_len, uint32_t timed, uint32_t vocab_mode,
    const uint8_t *vb, size_t n_vb, const int32_t *to, size_t n_to,
    const int32_t *so, size_t n_so, const int32_t *st_idx, size_t n_st,
    const int32_t *ctx, size_t n_ctx,
    uint64_t *out_meta, size_t meta_cap, uint8_t *out, size_t out_cap
) {
    (void)timed; (void)vocab_mode; (void)vb; (void)n_vb; (void)to; (void)n_to;
    (void)so; (void)n_so; (void)st_idx; (void)n_st; (void)ctx; (void)n_ctx;
    HexTinyAsrShim *s = (HexTinyAsrShim *)(uintptr_t)handle;
    if (!s || !s->models || !pcm || n_samples == 0)
        return fail_meta(out_meta, meta_cap, out, out_cap, "invalid transcribe arguments");
    clear_words(s);

    char lang_buf[64];
    resolve_lang(s, lang, lang_len, lang_buf, sizeof(lang_buf));
    char err[512] = "";
    tinyasr_file *f = tinyasr_file_new(s->models, lang_buf, 0, err, sizeof(err));
    if (!f) {
        // Hex may pass a regional code ("ko-KR"); retry with the base language.
        char *dash = strchr(lang_buf, '-');
        if (dash) {
            *dash = '\0';
            err[0] = '\0';
            f = tinyasr_file_new(s->models, lang_buf, 0, err, sizeof(err));
        }
    }
    if (!f) {
        char msg[640];
        snprintf(msg, sizeof(msg), "tinyasr_file_new: %s", err[0] ? err : "unknown error");
        return fail_meta(out_meta, meta_cap, out, out_cap, msg);
    }

    Buf text = {0};
    bool ok = true;
    const size_t chunk = 16000u; // 1 s; abort is checked between chunks
    for (size_t i = 0; i < n_samples && ok; i += chunk) {
        if (aborted(s)) {
            tinyasr_file_free(f);
            free(text.buf);
            return -2;
        }
        size_t n = n_samples - i < chunk ? n_samples - i : chunk;
        tinyasr_file_push(f, pcm + i, n);
        const char *json;
        while (ok && (json = tinyasr_file_next(f)) != NULL) {
            Json j = {json};
            ok = json_word_array(&j, s, &text, true, NULL);
        }
    }
    if (ok) {
        tinyasr_file_finish(f);
        const char *json;
        while (ok && (json = tinyasr_file_next(f)) != NULL) {
            Json j = {json};
            ok = json_word_array(&j, s, &text, true, NULL);
        }
    }
    tinyasr_file_free(f);
    if (!ok) {
        free(text.buf);
        return fail_meta(out_meta, meta_cap, out, out_cap, "tinyasr: failed to parse word output");
    }
    if (aborted(s)) {
        free(text.buf);
        return -2;
    }
    int64_t rc = stash_text(s, text.buf ? text.buf : "", text.len, out, out_cap);
    free(text.buf);
    return rc;
}

void hex_tinyasr_shim_timing_counts(uint64_t handle, int32_t *out, size_t cap) {
    if (!out || cap < 3u) return;
    out[0] = out[1] = out[2] = 0;
    HexTinyAsrShim *s = (HexTinyAsrShim *)(uintptr_t)handle;
    if (!s || s->n_words == 0) return;
    out[0] = 3; // TimestampKind.Word
    out[2] = (int32_t)s->n_words;
}

int64_t hex_tinyasr_shim_timing_row(uint64_t handle, uint32_t is_word, int32_t idx,
                                    int64_t *out_ms, size_t ms_cap, uint8_t *out, size_t out_cap) {
    HexTinyAsrShim *s = (HexTinyAsrShim *)(uintptr_t)handle;
    if (!s || !is_word || !out_ms || ms_cap < 2u || idx < 0 || (size_t)idx >= s->n_words) return -1;
    Word *w = &s->words[idx];
    out_ms[0] = w->t0_ms;
    out_ms[1] = w->t1_ms;
    size_t len = strlen(w->text);
    if (len > 0 && len <= out_cap && out) memcpy(out, w->text, len);
    return (int64_t)len;
}

// ---- streaming (tinyasr session API) ----

// Returns 0 on OK, or -(err_len + 1) on error. Stream policy arguments are
// Parakeet geometry and do not apply to tinyasr.
int64_t hex_tinyasr_shim_stream_begin(
    uint64_t handle, const uint8_t *lang, size_t lang_len, uint32_t vocab_mode,
    const uint8_t *vb, size_t n_vb, const int32_t *to, size_t n_to,
    const int32_t *so, size_t n_so, const int32_t *st_idx, size_t n_st,
    const int32_t *ctx, size_t n_ctx,
    uint32_t policy, int32_t p0, int32_t p1, int32_t p2,
    uint8_t *out_err, size_t err_cap
) {
    (void)vocab_mode; (void)vb; (void)n_vb; (void)to; (void)n_to; (void)so; (void)n_so;
    (void)st_idx; (void)n_st; (void)ctx; (void)n_ctx; (void)policy; (void)p0; (void)p1; (void)p2;
    HexTinyAsrShim *s = (HexTinyAsrShim *)(uintptr_t)handle;
    if (!s || !s->models) return -(int64_t)(put_err(out_err, err_cap, "model not ready") + 1u);
    if (s->session) {
        tinyasr_session_free(s->session);
        s->session = NULL;
    }
    buf_clear(&s->committed);
    buf_clear(&s->partial);
    s->partial_join_first = false;

    char lang_buf[64];
    resolve_lang(s, lang, lang_len, lang_buf, sizeof(lang_buf));
    char err[512] = "";
    s->session = tinyasr_session_new(s->models, lang_buf, NULL, 0, 0, err, sizeof(err));
    if (!s->session) {
        char *dash = strchr(lang_buf, '-');
        if (dash) {
            *dash = '\0';
            err[0] = '\0';
            s->session = tinyasr_session_new(s->models, lang_buf, NULL, 0, 0, err, sizeof(err));
        }
    }
    if (!s->session) {
        char msg[640];
        snprintf(msg, sizeof(msg), "tinyasr_session_new: %s", err[0] ? err : "unknown error");
        return -(int64_t)(put_err(out_err, err_cap, msg) + 1u);
    }
    return 0;
}

// out_meta: [result_changed, has_text] on OK; [err_len, 0] on error (-1).
int64_t hex_tinyasr_shim_stream_feed(uint64_t handle, const float *pcm, size_t n_samples,
                                     uint64_t *out_meta, size_t meta_cap, uint8_t *out, size_t out_cap) {
    HexTinyAsrShim *s = (HexTinyAsrShim *)(uintptr_t)handle;
    if (!s || !s->session || !pcm || n_samples == 0)
        return fail_meta(out_meta, meta_cap, out, out_cap, "invalid stream feed arguments");
    Buf before = {0};
    if (!full_text(s, &before)) {
        free(before.buf);
        return fail_meta(out_meta, meta_cap, out, out_cap, "out of memory");
    }
    const char *json = tinyasr_session_push(s->session, pcm, n_samples);
    if (!apply_events(s, json)) {
        free(before.buf);
        return fail_meta(out_meta, meta_cap, out, out_cap, "tinyasr: failed to parse session events");
    }
    Buf after = {0};
    if (!full_text(s, &after)) {
        free(before.buf);
        free(after.buf);
        return fail_meta(out_meta, meta_cap, out, out_cap, "out of memory");
    }
    bool changed = before.len != after.len ||
                   (after.len > 0 && memcmp(before.buf, after.buf, after.len) != 0);
    free(before.buf);
    if (out_meta && meta_cap >= 2u) {
        out_meta[0] = changed ? 1u : 0u;
        out_meta[1] = 1u;
    }
    int64_t rc = stash_text(s, after.buf ? after.buf : "", after.len, out, out_cap);
    free(after.buf);
    return rc;
}

int64_t hex_tinyasr_shim_stream_finish(uint64_t handle, uint64_t *out_meta, size_t meta_cap,
                                       uint8_t *out, size_t out_cap) {
    HexTinyAsrShim *s = (HexTinyAsrShim *)(uintptr_t)handle;
    if (!s || !s->session) return fail_meta(out_meta, meta_cap, out, out_cap, "model not ready");
    const char *json = tinyasr_session_finish(s->session);
    bool ok = apply_events(s, json);
    tinyasr_session_free(s->session);
    s->session = NULL;
    if (!ok) return fail_meta(out_meta, meta_cap, out, out_cap, "tinyasr: failed to parse session events");
    Buf text = {0};
    if (!full_text(s, &text)) {
        free(text.buf);
        return fail_meta(out_meta, meta_cap, out, out_cap, "out of memory");
    }
    buf_clear(&s->partial);
    int64_t rc = stash_text(s, text.buf ? text.buf : "", text.len, out, out_cap);
    free(text.buf);
    return rc;
}

void hex_tinyasr_shim_stream_reset(uint64_t handle) {
    HexTinyAsrShim *s = (HexTinyAsrShim *)(uintptr_t)handle;
    if (!s) return;
    if (s->session) {
        tinyasr_session_free(s->session);
        s->session = NULL;
    }
    buf_clear(&s->committed);
    buf_clear(&s->partial);
    s->partial_join_first = false;
}

uint64_t hex_tinyasr_shim_stream_is_active(uint64_t handle) {
    HexTinyAsrShim *s = (HexTinyAsrShim *)(uintptr_t)handle;
    return (s && s->session) ? 1u : 0u;
}
