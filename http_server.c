/*
 * http_server.c — Bare-Metal C11 HTTP/1.1 + SSE OpenAI-Compatible Server for Qwen4-35B-A3B
 *                 Zero external dependencies (POSIX sockets + RFC-8259 JSON + Qwen4 Tool Calling)
 *                 Includes exact KV + DeltaNet prefix-cache reuse across multi-turn agent loops.
 */

#include "http_server.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static double h_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ============================================================================
 * 1. Dynamic String Builder (StrBuf)
 * ============================================================================ */
typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} StrBuf;

static void sb_init(StrBuf *sb, size_t init_cap) {
    sb->cap  = init_cap < 256 ? 256 : init_cap;
    sb->data = (char *)malloc(sb->cap);
    sb->len  = 0;
    if (sb->data) sb->data[0] = '\0';
}

static void sb_free(StrBuf *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len  = 0;
    sb->cap  = 0;
}

static bool sb_reserve(StrBuf *sb, size_t extra) {
    if (!sb->data) return false;
    size_t need = sb->len + extra + 1;
    if (need <= sb->cap) return true;
    size_t ncap = sb->cap;
    while (ncap < need) {
        if (ncap > ((size_t)1 << 30)) return false;
        ncap *= 2;
    }
    char *nd = (char *)realloc(sb->data, ncap);
    if (!nd) return false;
    sb->data = nd;
    sb->cap  = ncap;
    return true;
}

static void sb_append_n(StrBuf *sb, const char *s, size_t n) {
    if (n == 0 || !s || !sb_reserve(sb, n)) return;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void sb_append_cstr(StrBuf *sb, const char *s) {
    if (s) sb_append_n(sb, s, strlen(s));
}

static void sb_append_ch(StrBuf *sb, char c) {
    sb_append_n(sb, &c, 1);
}

static void sb_appendf(StrBuf *sb, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need > 0 && sb_reserve(sb, (size_t)need)) {
        vsnprintf(sb->data + sb->len, (size_t)need + 1, fmt, ap2);
        sb->len += (size_t)need;
    }
    va_end(ap2);
}

/* Append raw text as JSON-escaped string contents (without outer quotes) */
static void sb_append_json_str_inner(StrBuf *sb, const char *s, size_t len) {
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  sb_append_n(sb, "\\\"", 2); break;
            case '\\': sb_append_n(sb, "\\\\", 2); break;
            case '\b': sb_append_n(sb, "\\b", 2);  break;
            case '\f': sb_append_n(sb, "\\f", 2);  break;
            case '\n': sb_append_n(sb, "\\n", 2);  break;
            case '\r': sb_append_n(sb, "\\r", 2);  break;
            case '\t': sb_append_n(sb, "\\t", 2);  break;
            default:
                if (c < 0x20) sb_appendf(sb, "\\u%04x", (unsigned)c);
                else          sb_append_ch(sb, (char)c);
                break;
        }
    }
}

/* ============================================================================
 * 2. Minimal RFC-8259 JSON Parser & Serializer
 * ============================================================================ */
typedef enum {
    J_NULL = 0,
    J_BOOL,
    J_NUM,
    J_STR,
    J_ARR,
    J_OBJ
} JType;

typedef struct JsonVal JsonVal;
typedef struct {
    char    *key;
    JsonVal *val;
} JMember;

struct JsonVal {
    JType type;
    union {
        bool     b;
        double   num;
        struct { char *s; size_t len; } str;
        struct { JsonVal **items; size_t count; } arr;
        struct { JMember *members; size_t count; } obj;
    } u;
};

static void json_free(JsonVal *v) {
    if (!v) return;
    switch (v->type) {
        case J_STR:
            free(v->u.str.s);
            break;
        case J_ARR:
            for (size_t i = 0; i < v->u.arr.count; i++) json_free(v->u.arr.items[i]);
            free(v->u.arr.items);
            break;
        case J_OBJ:
            for (size_t i = 0; i < v->u.obj.count; i++) {
                free(v->u.obj.members[i].key);
                json_free(v->u.obj.members[i].val);
            }
            free(v->u.obj.members);
            break;
        default:
            break;
    }
    free(v);
}

static const char *j_skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    return p;
}

static int j_hex4(const char *p, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        unsigned char c = (unsigned char)p[i];
        v <<= 4;
        if (c >= '0' && c <= '9')      v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        else return -1;
    }
    *out = v;
    return 0;
}

static void sb_append_utf8_cp(StrBuf *sb, uint32_t cp) {
    char tmp[4];
    if (cp <= 0x7F) {
        tmp[0] = (char)cp;
        sb_append_n(sb, tmp, 1);
    } else if (cp <= 0x7FF) {
        tmp[0] = (char)(0xC0 | (cp >> 6));
        tmp[1] = (char)(0x80 | (cp & 0x3F));
        sb_append_n(sb, tmp, 2);
    } else if (cp <= 0xFFFF) {
        tmp[0] = (char)(0xE0 | (cp >> 12));
        tmp[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        tmp[2] = (char)(0x80 | (cp & 0x3F));
        sb_append_n(sb, tmp, 3);
    } else if (cp <= 0x10FFFF) {
        tmp[0] = (char)(0xF0 | (cp >> 18));
        tmp[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        tmp[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        tmp[3] = (char)(0x80 | (cp & 0x3F));
        sb_append_n(sb, tmp, 4);
    }
}

static bool j_parse_raw_str(const char **pp, char **out_s, size_t *out_len) {
    const char *p = *pp;
    if (*p != '"') return false;
    p++;
    StrBuf sb;
    sb_init(&sb, 64);
    while (*p && *p != '"') {
        if (*p == '\\') {
            p++;
            char esc = *p;
            if (!esc) { sb_free(&sb); return false; }
            p++;
            switch (esc) {
                case '"':  sb_append_ch(&sb, '"');  break;
                case '\\': sb_append_ch(&sb, '\\'); break;
                case '/':  sb_append_ch(&sb, '/');  break;
                case 'b':  sb_append_ch(&sb, '\b'); break;
                case 'f':  sb_append_ch(&sb, '\f'); break;
                case 'n':  sb_append_ch(&sb, '\n'); break;
                case 'r':  sb_append_ch(&sb, '\r'); break;
                case 't':  sb_append_ch(&sb, '\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (j_hex4(p, &cp) != 0) { sb_free(&sb); return false; }
                    p += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && p[0] == '\\' && p[1] == 'u') {
                        uint32_t lo = 0;
                        if (j_hex4(p + 2, &lo) == 0 && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            p += 6;
                        }
                    }
                    sb_append_utf8_cp(&sb, cp);
                    break;
                }
                default:
                    sb_free(&sb);
                    return false;
            }
        } else {
            const char *start = p;
            while (*p && *p != '"' && *p != '\\') p++;
            sb_append_n(&sb, start, (size_t)(p - start));
        }
    }
    if (*p != '"') { sb_free(&sb); return false; }
    *pp = p + 1;
    *out_s = sb.data;
    if (out_len) *out_len = sb.len;
    return true;
}

static JsonVal *j_parse_val(const char **pp, int depth) {
    if (depth > 64) return NULL;
    const char *p = j_skip_ws(*pp);
    if (!*p) return NULL;

    JsonVal *v = (JsonVal *)calloc(1, sizeof(JsonVal));
    if (!v) return NULL;

    if (strncmp(p, "null", 4) == 0) {
        v->type = J_NULL;
        *pp = p + 4;
        return v;
    }
    if (strncmp(p, "true", 4) == 0) {
        v->type = J_BOOL;
        v->u.b = true;
        *pp = p + 4;
        return v;
    }
    if (strncmp(p, "false", 5) == 0) {
        v->type = J_BOOL;
        v->u.b = false;
        *pp = p + 5;
        return v;
    }
    if (*p == '"') {
        v->type = J_STR;
        if (!j_parse_raw_str(&p, &v->u.str.s, &v->u.str.len)) {
            free(v);
            return NULL;
        }
        *pp = p;
        return v;
    }
    if (*p == '[') {
        v->type = J_ARR;
        p = j_skip_ws(p + 1);
        size_t cap = 0;
        if (*p != ']') {
            for (;;) {
                JsonVal *item = j_parse_val(&p, depth + 1);
                if (!item) { json_free(v); return NULL; }
                if (v->u.arr.count == cap) {
                    cap = cap ? cap * 2 : 8;
                    JsonVal **ni = (JsonVal **)realloc(v->u.arr.items, cap * sizeof(JsonVal *));
                    if (!ni) { json_free(item); json_free(v); return NULL; }
                    v->u.arr.items = ni;
                }
                v->u.arr.items[v->u.arr.count++] = item;
                p = j_skip_ws(p);
                if (*p == ',') { p = j_skip_ws(p + 1); continue; }
                if (*p == ']') break;
                json_free(v);
                return NULL;
            }
        }
        *pp = p + 1;
        return v;
    }
    if (*p == '{') {
        v->type = J_OBJ;
        p = j_skip_ws(p + 1);
        size_t cap = 0;
        if (*p != '}') {
            for (;;) {
                p = j_skip_ws(p);
                char *k = NULL;
                if (!j_parse_raw_str(&p, &k, NULL)) { json_free(v); return NULL; }
                p = j_skip_ws(p);
                if (*p != ':') { free(k); json_free(v); return NULL; }
                p++;
                JsonVal *val = j_parse_val(&p, depth + 1);
                if (!val) { free(k); json_free(v); return NULL; }
                if (v->u.obj.count == cap) {
                    cap = cap ? cap * 2 : 8;
                    JMember *nm = (JMember *)realloc(v->u.obj.members, cap * sizeof(JMember));
                    if (!nm) { free(k); json_free(val); json_free(v); return NULL; }
                    v->u.obj.members = nm;
                }
                v->u.obj.members[v->u.obj.count].key = k;
                v->u.obj.members[v->u.obj.count].val = val;
                v->u.obj.count++;
                p = j_skip_ws(p);
                if (*p == ',') { p = j_skip_ws(p + 1); continue; }
                if (*p == '}') break;
                json_free(v);
                return NULL;
            }
        }
        *pp = p + 1;
        return v;
    }
    if (*p == '-' || (*p >= '0' && *p <= '9')) {
        char *endp = NULL;
        double d = strtod(p, &endp);
        if (endp == p) { free(v); return NULL; }
        v->type = J_NUM;
        v->u.num = d;
        *pp = endp;
        return v;
    }

    free(v);
    return NULL;
}

static JsonVal *json_parse(const char *src) {
    if (!src) return NULL;
    const char *p = src;
    JsonVal *v = j_parse_val(&p, 0);
    if (!v) return NULL;
    p = j_skip_ws(p);
    if (*p != '\0') { json_free(v); return NULL; }
    return v;
}

static const JsonVal *json_get(const JsonVal *obj, const char *key) {
    if (!obj || obj->type != J_OBJ || !key) return NULL;
    for (size_t i = 0; i < obj->u.obj.count; i++) {
        if (strcmp(obj->u.obj.members[i].key, key) == 0) {
            return obj->u.obj.members[i].val;
        }
    }
    return NULL;
}

static const char *json_as_str(const JsonVal *v, size_t *out_len) {
    if (!v || v->type != J_STR) {
        if (out_len) *out_len = 0;
        return NULL;
    }
    if (out_len) *out_len = v->u.str.len;
    return v->u.str.s;
}

static void json_serialize(const JsonVal *v, StrBuf *sb) {
    if (!v) { sb_append_cstr(sb, "null"); return; }
    switch (v->type) {
        case J_NULL:
            sb_append_cstr(sb, "null");
            break;
        case J_BOOL:
            sb_append_cstr(sb, v->u.b ? "true" : "false");
            break;
        case J_NUM: {
            double x = v->u.num;
            if (x == (double)(int64_t)x && x >= -1e15 && x <= 1e15) {
                sb_appendf(sb, "%lld", (long long)(int64_t)x);
            } else {
                sb_appendf(sb, "%.15g", x);
            }
            break;
        }
        case J_STR:
            sb_append_ch(sb, '"');
            sb_append_json_str_inner(sb, v->u.str.s, v->u.str.len);
            sb_append_ch(sb, '"');
            break;
        case J_ARR:
            sb_append_ch(sb, '[');
            for (size_t i = 0; i < v->u.arr.count; i++) {
                if (i > 0) sb_append_ch(sb, ',');
                json_serialize(v->u.arr.items[i], sb);
            }
            sb_append_ch(sb, ']');
            break;
        case J_OBJ:
            sb_append_ch(sb, '{');
            for (size_t i = 0; i < v->u.obj.count; i++) {
                if (i > 0) sb_append_ch(sb, ',');
                sb_append_ch(sb, '"');
                sb_append_json_str_inner(sb, v->u.obj.members[i].key, strlen(v->u.obj.members[i].key));
                sb_append_n(sb, "\":", 2);
                json_serialize(v->u.obj.members[i].val, sb);
            }
            sb_append_ch(sb, '}');
            break;
    }
}

/* ============================================================================
 * 3. Socket & HTTP/1.1 Framing Helpers
 * ============================================================================ */
static bool sock_send_all(int fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static bool sock_send_cstr(int fd, const char *s) {
    return sock_send_all(fd, s, strlen(s));
}

static void send_http_json(int fd, int status, const char *status_text, const char *json_body) {
    size_t blen = strlen(json_body);
    StrBuf hdr;
    sb_init(&hdr, 512);
    sb_appendf(&hdr,
               "HTTP/1.1 %d %s\r\n"
               "Content-Type: application/json; charset=utf-8\r\n"
               "Content-Length: %zu\r\n"
               "Access-Control-Allow-Origin: *\r\n"
               "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
               "Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key, x-api-key\r\n"
               "Connection: close\r\n\r\n",
               status, status_text, blen);
    if (sock_send_all(fd, hdr.data, hdr.len)) {
        sock_send_all(fd, json_body, blen);
    }
    sb_free(&hdr);
}

static void send_http_error(int fd, int status, const char *status_text, const char *msg) {
    StrBuf body;
    sb_init(&body, 256);
    sb_append_cstr(&body, "{\"error\":{\"message\":\"");
    sb_append_json_str_inner(&body, msg, strlen(msg));
    sb_append_cstr(&body, "\",\"type\":\"invalid_request_error\"}}");
    send_http_json(fd, status, status_text, body.data);
    sb_free(&body);
}

static const char *find_hdr_ci(const char *hdrs, size_t hdr_len, const char *name) {
    size_t nlen = strlen(name);
    const char *p = hdrs;
    const char *end = hdrs + hdr_len;
    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        size_t llen = nl ? (size_t)(nl - p) : (size_t)(end - p);
        if (llen > nlen + 1 && strncasecmp(p, name, nlen) == 0 && p[nlen] == ':') {
            const char *val = p + nlen + 1;
            while (val < p + llen && (*val == ' ' || *val == '\t')) val++;
            return val;
        }
        if (!nl) break;
        p = nl + 1;
    }
    return NULL;
}

static int decode_chunked_body(const char *src, size_t src_len, StrBuf *out, bool *complete) {
    size_t pos = 0;
    *complete = false;
    while (pos < src_len) {
        const char *crlf = NULL;
        for (size_t i = pos; i + 1 < src_len; i++) {
            if (src[i] == '\r' && src[i + 1] == '\n') { crlf = src + i; break; }
        }
        if (!crlf) return 0; /* wait for more bytes */
        size_t hex_len = (size_t)(crlf - (src + pos));
        char hexbuf[32];
        size_t copy_n = hex_len < 31 ? hex_len : 31;
        memcpy(hexbuf, src + pos, copy_n);
        hexbuf[copy_n] = '\0';
        char *semi = strchr(hexbuf, ';');
        if (semi) *semi = '\0';
        unsigned long chunk_sz = strtoul(hexbuf, NULL, 16);
        pos = (size_t)(crlf - src) + 2;
        if (chunk_sz == 0) {
            *complete = true;
            return 1;
        }
        if (pos + chunk_sz + 2 > src_len) return 0; /* need more bytes */
        sb_append_n(out, src + pos, (size_t)chunk_sz);
        pos += (size_t)chunk_sz + 2;
    }
    return 0;
}

typedef struct {
    char   method[16];
    char   path[256];
    StrBuf body;
} HttpRequest;

static int read_http_request(int fd, HttpRequest *req) {
    memset(req, 0, sizeof(*req));
    sb_init(&req->body, 4096);

    StrBuf raw;
    sb_init(&raw, 8192);
    size_t hdr_end = 0;
    bool found_hdr = false;
    char tmp[8192];

    while (!found_hdr) {
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            sb_free(&raw);
            return -1;
        }
        if (n == 0) { sb_free(&raw); return -1; }
        sb_append_n(&raw, tmp, (size_t)n);
        if (raw.len > 65536 && !memmem(raw.data, raw.len, "\r\n\r\n", 4)) {
            sb_free(&raw);
            return -2;
        }
        const char *sep = (const char *)memmem(raw.data, raw.len, "\r\n\r\n", 4);
        if (sep) {
            found_hdr = true;
            hdr_end = (size_t)(sep - raw.data) + 4;
        }
    }

    /* Request line */
    const char *line_end = (const char *)memmem(raw.data, hdr_end, "\r\n", 2);
    if (!line_end) { sb_free(&raw); return -1; }
    size_t rlen = (size_t)(line_end - raw.data);
    const char *sp1 = (const char *)memchr(raw.data, ' ', rlen);
    if (!sp1) { sb_free(&raw); return -1; }
    size_t mlen = (size_t)(sp1 - raw.data);
    if (mlen >= sizeof(req->method)) mlen = sizeof(req->method) - 1;
    memcpy(req->method, raw.data, mlen);
    req->method[mlen] = '\0';

    const char *uri = sp1 + 1;
    const char *sp2 = (const char *)memchr(uri, ' ', (size_t)(line_end - uri));
    size_t ulen = sp2 ? (size_t)(sp2 - uri) : (size_t)(line_end - uri);
    const char *qm = (const char *)memchr(uri, '?', ulen);
    if (qm) ulen = (size_t)(qm - uri);
    if (ulen >= sizeof(req->path)) ulen = sizeof(req->path) - 1;
    memcpy(req->path, uri, ulen);
    req->path[ulen] = '\0';

    const char *te = find_hdr_ci(raw.data, hdr_end, "Transfer-Encoding");
    bool is_chunked = (te && strncasecmp(te, "chunked", 7) == 0);
    const char *cl = find_hdr_ci(raw.data, hdr_end, "Content-Length");
    size_t content_len = cl ? (size_t)strtoull(cl, NULL, 10) : 0;

    if (content_len > (32ULL << 20)) { sb_free(&raw); return -2; }

    size_t body_avail = raw.len - hdr_end;
    if (is_chunked) {
        StrBuf raw_body;
        sb_init(&raw_body, body_avail + 4096);
        sb_append_n(&raw_body, raw.data + hdr_end, body_avail);
        for (;;) {
            bool done = false;
            req->body.len = 0;
            if (req->body.data) req->body.data[0] = '\0';
            decode_chunked_body(raw_body.data, raw_body.len, &req->body, &done);
            if (done) break;
            if (raw_body.len > (32ULL << 20)) { sb_free(&raw_body); sb_free(&raw); return -2; }
            ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
            if (n < 0) { if (errno == EINTR) continue; sb_free(&raw_body); sb_free(&raw); return -1; }
            if (n == 0) break;
            sb_append_n(&raw_body, tmp, (size_t)n);
        }
        sb_free(&raw_body);
    } else if (content_len > 0) {
        sb_reserve(&req->body, content_len);
        if (body_avail > 0) {
            size_t take = body_avail > content_len ? content_len : body_avail;
            sb_append_n(&req->body, raw.data + hdr_end, take);
        }
        while (req->body.len < content_len) {
            size_t rem = content_len - req->body.len;
            size_t ask = rem > sizeof(tmp) ? sizeof(tmp) : rem;
            ssize_t n = recv(fd, tmp, ask, 0);
            if (n < 0) { if (errno == EINTR) continue; sb_free(&raw); return -1; }
            if (n == 0) { sb_free(&raw); return -1; }
            sb_append_n(&req->body, tmp, (size_t)n);
        }
    }

    sb_free(&raw);
    return 0;
}

/* ============================================================================
 * 4. Official Qwen4 ChatML + Tool-Calling Prompt Builder & Span Cache Types
 * ============================================================================ */
#define Q4_MAX_ASST_SPANS 64

typedef struct {
    char     call_id_prefix[64];
    uint64_t content_hash;
    int      start_pos;
    int      end_pos;
} AsstSpan;

typedef struct {
    Q4Model            *model;
    const Q4HttpConfig *cfg;
    pthread_mutex_t     mu;
    int32_t            *cached_tokens;
    int                 cached_len;
    AsstSpan            spans[Q4_MAX_ASST_SPANS];
    int                 n_spans;
    uint64_t            req_counter;
} ServerState;

typedef struct {
    int32_t *ids;
    int      len;
    int      cap;
} TokVec;

static void tv_init(TokVec *tv, int init_cap) {
    tv->cap = init_cap < 256 ? 256 : init_cap;
    tv->ids = (int32_t *)malloc((size_t)tv->cap * sizeof(int32_t));
    tv->len = 0;
}

static void tv_free(TokVec *tv) {
    free(tv->ids);
    tv->ids = NULL;
    tv->len = 0;
    tv->cap = 0;
}

static void tv_push(TokVec *tv, int32_t id) {
    if (tv->len >= tv->cap) {
        int ncap = tv->cap * 2;
        int32_t *ni = (int32_t *)realloc(tv->ids, (size_t)ncap * sizeof(int32_t));
        if (!ni) return;
        tv->ids = ni;
        tv->cap = ncap;
    }
    tv->ids[tv->len++] = id;
}

static void tv_append_text(TokVec *tv, const Q4Tokenizer *tok, const char *s, size_t len, bool parse_special) {
    if (!s || len == 0) return;
    int worst = (int)len + 16;
    if (tv->len + worst > tv->cap) {
        int ncap = tv->cap;
        while (ncap < tv->len + worst) ncap *= 2;
        int32_t *ni = (int32_t *)realloc(tv->ids, (size_t)ncap * sizeof(int32_t));
        if (!ni) return;
        tv->ids = ni;
        tv->cap = ncap;
    }
    int n = q4_tokenizer_encode(tok, s, len, tv->ids + tv->len, tv->cap - tv->len, parse_special);
    if (n > 0) tv->len += n;
}

static void tv_append_cstr(TokVec *tv, const Q4Tokenizer *tok, const char *s, bool parse_special) {
    if (s) tv_append_text(tv, tok, s, strlen(s), parse_special);
}

static void extract_content_str(const JsonVal *content, StrBuf *out) {
    out->len = 0;
    if (out->data) out->data[0] = '\0';
    if (!content || content->type == J_NULL) return;
    if (content->type == J_STR) {
        sb_append_n(out, content->u.str.s, content->u.str.len);
        return;
    }
    if (content->type == J_ARR) {
        for (size_t i = 0; i < content->u.arr.count; i++) {
            const JsonVal *it = content->u.arr.items[i];
            if (!it) continue;
            if (it->type == J_STR) {
                sb_append_n(out, it->u.str.s, it->u.str.len);
            } else if (it->type == J_OBJ) {
                const char *tp = json_as_str(json_get(it, "type"), NULL);
                if (tp && strcmp(tp, "text") == 0) {
                    size_t tlen = 0;
                    const char *tx = json_as_str(json_get(it, "text"), &tlen);
                    if (tx) sb_append_n(out, tx, tlen);
                }
            }
        }
        return;
    }
    json_serialize(content, out);
}

static void trim_inplace(StrBuf *sb) {
    if (!sb->data || sb->len == 0) return;
    size_t start = 0;
    while (start < sb->len && (unsigned char)sb->data[start] <= ' ' &&
           (sb->data[start] == ' ' || sb->data[start] == '\t' || sb->data[start] == '\n' || sb->data[start] == '\r')) {
        start++;
    }
    size_t end = sb->len;
    while (end > start &&
           (sb->data[end - 1] == ' ' || sb->data[end - 1] == '\t' || sb->data[end - 1] == '\n' || sb->data[end - 1] == '\r')) {
        end--;
    }
    if (start > 0 && end > start) memmove(sb->data, sb->data + start, end - start);
    sb->len = end - start;
    sb->data[sb->len] = '\0';
}

static void tv_append_tool_calls(TokVec *tv, const Q4Tokenizer *tok, const JsonVal *tool_calls) {
    if (!tool_calls || tool_calls->type != J_ARR) return;
    StrBuf xml_buf;
    sb_init(&xml_buf, 512);

    for (size_t i = 0; i < tool_calls->u.arr.count; i++) {
        const JsonVal *tc = tool_calls->u.arr.items[i];
        if (!tc || tc->type != J_OBJ) continue;
        const JsonVal *fn = json_get(tc, "function");
        const char *name = fn ? json_as_str(json_get(fn, "name"), NULL)
                              : json_as_str(json_get(tc, "name"), NULL);
        const JsonVal *args_val = fn ? json_get(fn, "arguments") : json_get(tc, "arguments");
        if (!name) name = "";

        JsonVal *parsed_args = NULL;
        const JsonVal *args_obj = NULL;
        if (args_val && args_val->type == J_OBJ) {
            args_obj = args_val;
        } else if (args_val && args_val->type == J_STR && args_val->u.str.len > 0) {
            parsed_args = json_parse(args_val->u.str.s);
            if (parsed_args && parsed_args->type == J_OBJ) args_obj = parsed_args;
        }

        xml_buf.len = 0;
        if (xml_buf.data) xml_buf.data[0] = '\0';
        sb_appendf(&xml_buf, "\n<function=%s>\n", name);

        if (args_obj) {
            for (size_t m = 0; m < args_obj->u.obj.count; m++) {
                const char *pk = args_obj->u.obj.members[m].key;
                const JsonVal *pv = args_obj->u.obj.members[m].val;
                sb_appendf(&xml_buf, "<parameter=%s>\n", pk);
                if (pv && pv->type == J_STR) {
                    sb_append_n(&xml_buf, pv->u.str.s, pv->u.str.len);
                } else {
                    json_serialize(pv, &xml_buf);
                }
                sb_append_cstr(&xml_buf, "\n</parameter>\n");
            }
        }
        sb_append_cstr(&xml_buf, "</function>\n");

        tv_push(tv, Q4_TOK_TOOL_CALL);
        tv_append_text(tv, tok, xml_buf.data, xml_buf.len, false);
        tv_push(tv, Q4_TOK_TOOL_CALL_END);

        json_free(parsed_args);
    }
    sb_free(&xml_buf);
}

static void build_qwen4_prompt_tokens(const Q4Tokenizer *tok, const JsonVal *req_json,
                                      Q4ThinkEffort effort, const ServerState *srv,
                                      TokVec *tv, int *out_asst_start) {
    /* 1. Initial Qwen4 System Block: Reasoning effort + optional <tools> XML declarations */
    tv_push(tv, Q4_TOK_IM_START);
    {
        StrBuf tb;
        sb_init(&tb, 1024);
        sb_appendf(&tb, "system\nReasoning effort is set to %s.", q4_think_effort_name(effort));

        const JsonVal *tools = json_get(req_json, "tools");
        if (tools && tools->type == J_ARR && tools->u.arr.count > 0) {
            sb_append_cstr(&tb,
                "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for (size_t i = 0; i < tools->u.arr.count; i++) {
                const JsonVal *tool = tools->u.arr.items[i];
                if (!tool || tool->type != J_OBJ) continue;
                if (json_get(tool, "type") && json_get(tool, "function")) {
                    json_serialize(tool, &tb);
                } else if (json_get(tool, "function")) {
                    sb_append_cstr(&tb, "{\"type\":\"function\",\"function\":");
                    json_serialize(json_get(tool, "function"), &tb);
                    sb_append_ch(&tb, '}');
                } else {
                    sb_append_cstr(&tb, "{\"type\":\"function\",\"function\":");
                    json_serialize(tool, &tb);
                    sb_append_ch(&tb, '}');
                }
                sb_append_ch(&tb, '\n');
            }
            sb_append_cstr(&tb,
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                "{parameter-value}\n</parameter>\n</function>\n</tool_call>");
        }
        tv_append_text(tv, tok, tb.data, tb.len, false);
        sb_free(&tb);
    }
    tv_push(tv, Q4_TOK_IM_END);
    tv_push(tv, 198); /* '\n' */

    /* 2. Conversation messages (parse_special=false inside user/system/tool payloads to avoid injection!) */
    const JsonVal *msgs = json_get(req_json, "messages");
    if (msgs && msgs->type == J_ARR) {
        StrBuf content_buf, reason_buf, msg_buf;
        sb_init(&content_buf, 1024);
        sb_init(&reason_buf, 256);
        sb_init(&msg_buf, 1024);

        for (size_t i = 0; i < msgs->u.arr.count; i++) {
            const JsonVal *msg = msgs->u.arr.items[i];
            if (!msg || msg->type != J_OBJ) continue;
            const char *role = json_as_str(json_get(msg, "role"), NULL);
            if (!role) continue;

            extract_content_str(json_get(msg, "content"), &content_buf);

            if (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0) {
                msg_buf.len = 0;
                sb_append_cstr(&msg_buf, "system\n");
                sb_append_n(&msg_buf, content_buf.data, content_buf.len);
                tv_push(tv, Q4_TOK_IM_START);
                tv_append_text(tv, tok, msg_buf.data, msg_buf.len, false);
                tv_push(tv, Q4_TOK_IM_END);
                tv_push(tv, 198);
            } else if (strcmp(role, "user") == 0) {
                msg_buf.len = 0;
                sb_append_cstr(&msg_buf, "user\n");
                sb_append_n(&msg_buf, content_buf.data, content_buf.len);
                tv_push(tv, Q4_TOK_IM_START);
                tv_append_text(tv, tok, msg_buf.data, msg_buf.len, false);
                tv_push(tv, Q4_TOK_IM_END);
                tv_push(tv, 198);
            } else if (strcmp(role, "assistant") == 0) {
                const JsonVal *rc = json_get(msg, "reasoning_content");
                if (!rc) rc = json_get(msg, "reasoning");
                extract_content_str(rc, &reason_buf);
                trim_inplace(&reason_buf);
                trim_inplace(&content_buf);

                const JsonVal *tcs = json_get(msg, "tool_calls");
                const char *first_tc_id = NULL;
                if (tcs && tcs->type == J_ARR && tcs->u.arr.count > 0) {
                    first_tc_id = json_as_str(json_get(tcs->u.arr.items[0], "id"), NULL);
                }

                /* Exact KV+DeltaNet assistant turn reuse if prefix up to tv->len matches cached_tokens */
                const AsstSpan *matched_span = NULL;
                if (srv && srv->cached_len > 0 && tv->len <= srv->cached_len &&
                    memcmp(tv->ids, srv->cached_tokens, (size_t)tv->len * sizeof(int32_t)) == 0) {
                    uint64_t chash = q4_fnv1a64(content_buf.data ? content_buf.data : "", content_buf.len);
                    for (int s = 0; s < srv->n_spans; s++) {
                        const AsstSpan *sp = &srv->spans[s];
                        if (sp->start_pos != tv->len || sp->end_pos > srv->cached_len) continue;
                        if (sp->call_id_prefix[0] != '\0') {
                            size_t plen = strlen(sp->call_id_prefix);
                            if (first_tc_id && strncmp(first_tc_id, sp->call_id_prefix, plen) == 0) {
                                matched_span = sp;
                                break;
                            }
                        } else if (!first_tc_id && sp->content_hash == chash) {
                            matched_span = sp;
                            break;
                        }
                    }
                }

                if (matched_span) {
                    int ncopy = matched_span->end_pos - matched_span->start_pos;
                    for (int k = 0; k < ncopy; k++) {
                        tv_push(tv, srv->cached_tokens[matched_span->start_pos + k]);
                    }
                } else {
                    tv_push(tv, Q4_TOK_IM_START);
                    tv_append_cstr(tv, tok, "assistant\n", false);
                    tv_push(tv, Q4_TOK_THINK_START);
                    if (reason_buf.len > 0) {
                        tv_append_text(tv, tok, reason_buf.data, reason_buf.len, false);
                    }
                    tv_push(tv, Q4_TOK_THINK_END);
                    if (content_buf.len > 0) {
                        tv_append_text(tv, tok, content_buf.data, content_buf.len, false);
                    }
                    if (tcs) tv_append_tool_calls(tv, tok, tcs);
                    tv_push(tv, Q4_TOK_IM_END);
                    tv_push(tv, 198);
                }
            } else if (strcmp(role, "tool") == 0) {
                msg_buf.len = 0;
                sb_append_cstr(&msg_buf, "tool\n");
                sb_append_n(&msg_buf, content_buf.data, content_buf.len);
                sb_append_ch(&msg_buf, '\n');
                tv_push(tv, Q4_TOK_IM_START);
                tv_append_text(tv, tok, msg_buf.data, msg_buf.len, false);
                tv_push(tv, Q4_TOK_IM_END);
                tv_push(tv, 198);
            }
        }
        sb_free(&content_buf);
        sb_free(&reason_buf);
        sb_free(&msg_buf);
    }

    /* 3. Assistant generation header */
    if (out_asst_start) *out_asst_start = tv->len;
    tv_push(tv, Q4_TOK_IM_START);
    tv_append_cstr(tv, tok, "assistant\n", false);
    tv_push(tv, Q4_TOK_THINK_START);
    if (effort == Q4_THINK_OFF) {
        tv_push(tv, Q4_TOK_THINK_END);
    }
}

/* ============================================================================
 * 5. Streaming Output & XML <tool_call> -> OpenAI JSON Converter
 * ============================================================================ */
typedef struct {
    char *name;
    char *args_json;
} ParsedToolCall;

static const JsonVal *find_tool_param_schema(const JsonVal *tools, const char *fn_name, const char *param_name) {
    if (!tools || tools->type != J_ARR || !fn_name || !param_name) return NULL;
    for (size_t i = 0; i < tools->u.arr.count; i++) {
        const JsonVal *t = tools->u.arr.items[i];
        const JsonVal *fn = json_get(t, "function");
        if (!fn) fn = t;
        const char *name = json_as_str(json_get(fn, "name"), NULL);
        if (!name || strcmp(name, fn_name) != 0) continue;
        const JsonVal *params = json_get(fn, "parameters");
        const JsonVal *props  = json_get(params, "properties");
        return json_get(props, param_name);
    }
    return NULL;
}

static bool schema_allows_type(const JsonVal *prop_schema, const char *target_type) {
    if (!prop_schema) return false;
    const char *tp = json_as_str(json_get(prop_schema, "type"), NULL);
    if (tp && strcmp(tp, target_type) == 0) return true;
    const JsonVal *tarr = json_get(prop_schema, "type");
    if (tarr && tarr->type == J_ARR) {
        for (size_t i = 0; i < tarr->u.arr.count; i++) {
            const char *s = json_as_str(tarr->u.arr.items[i], NULL);
            if (s && strcmp(s, target_type) == 0) return true;
        }
    }
    const JsonVal *anyof = json_get(prop_schema, "anyOf");
    if (anyof && anyof->type == J_ARR) {
        for (size_t i = 0; i < anyof->u.arr.count; i++) {
            if (schema_allows_type(anyof->u.arr.items[i], target_type)) return true;
        }
    }
    return false;
}

/* Parse Qwen4 XML tool_call inner body (<function=name><parameter=k>v</parameter></function>) into JSON args */
static bool parse_qwen4_tool_xml(const char *xml, size_t xml_len, const JsonVal *tools,
                                 char **out_name, char **out_args_json) {
    const char *fn_pos = (const char *)memmem(xml, xml_len, "<function=", 10);
    if (!fn_pos) return false;
    const char *name_start = fn_pos + 10;
    const char *gt = (const char *)memchr(name_start, '>', (size_t)(xml + xml_len - name_start));
    if (!gt) return false;

    size_t name_len = (size_t)(gt - name_start);
    while (name_len > 0 && (name_start[name_len - 1] == ' ' || name_start[name_len - 1] == '\r' || name_start[name_len - 1] == '\n')) {
        name_len--;
    }
    char *fn_name = (char *)malloc(name_len + 1);
    if (!fn_name) return false;
    memcpy(fn_name, name_start, name_len);
    fn_name[name_len] = '\0';

    StrBuf args;
    sb_init(&args, 256);
    sb_append_ch(&args, '{');
    int param_count = 0;

    const char *cur = gt + 1;
    const char *end = xml + xml_len;
    const char *fn_end = (const char *)memmem(cur, (size_t)(end - cur), "</function>", 11);
    if (fn_end) end = fn_end;

    while (cur < end) {
        const char *p_pos = (const char *)memmem(cur, (size_t)(end - cur), "<parameter=", 11);
        if (!p_pos) break;
        const char *pk_start = p_pos + 11;
        const char *pk_gt = (const char *)memchr(pk_start, '>', (size_t)(end - pk_start));
        if (!pk_gt) break;

        size_t pk_len = (size_t)(pk_gt - pk_start);
        char *pk = (char *)malloc(pk_len + 1);
        if (!pk) break;
        memcpy(pk, pk_start, pk_len);
        pk[pk_len] = '\0';

        const char *v_start = pk_gt + 1;
        /* Strip single leading CR/LF added by template after <parameter=...> */
        if (v_start < end && *v_start == '\r') v_start++;
        if (v_start < end && *v_start == '\n') v_start++;

        const char *v_end = (const char *)memmem(v_start, (size_t)(end - v_start), "</parameter>", 12);
        if (!v_end) v_end = end;

        size_t v_len = (size_t)(v_end - v_start);
        /* Strip single trailing LF or CRLF added by template before </parameter> */
        if (v_len > 0 && v_start[v_len - 1] == '\n') v_len--;
        if (v_len > 0 && v_start[v_len - 1] == '\r') v_len--;

        char *v_copy = (char *)malloc(v_len + 1);
        if (!v_copy) { free(pk); break; }
        memcpy(v_copy, v_start, v_len);
        v_copy[v_len] = '\0';

        if (param_count > 0) sb_append_ch(&args, ',');
        sb_append_ch(&args, '"');
        sb_append_json_str_inner(&args, pk, pk_len);
        sb_append_n(&args, "\":", 2);

        const JsonVal *pschema = find_tool_param_schema(tools, fn_name, pk);
        bool expect_str    = schema_allows_type(pschema, "string");
        bool expect_non_str = schema_allows_type(pschema, "integer") ||
                              schema_allows_type(pschema, "number")  ||
                              schema_allows_type(pschema, "boolean") ||
                              schema_allows_type(pschema, "array")   ||
                              schema_allows_type(pschema, "object");

        bool emit_raw = false;
        if (expect_non_str && !expect_str && v_len > 0) {
            JsonVal *pv_test = json_parse(v_copy);
            if (pv_test) {
                emit_raw = (pv_test->type != J_STR);
                json_free(pv_test);
            }
        }

        if (emit_raw) {
            sb_append_n(&args, v_copy, v_len);
        } else {
            sb_append_ch(&args, '"');
            sb_append_json_str_inner(&args, v_copy, v_len);
            sb_append_ch(&args, '"');
        }

        param_count++;
        free(pk);
        free(v_copy);
        cur = (v_end < end) ? (v_end + 12) : end;
    }

    sb_append_ch(&args, '}');
    *out_name = fn_name;
    *out_args_json = args.data;
    return true;
}

typedef struct {
    int             fd;
    bool            stream;
    bool            include_usage;
    bool            client_aborted;
    char            cmpl_id[48];
    long long       created_ts;
    const JsonVal  *tools;

    bool            in_think;
    bool            in_tool;
    int             think_tokens;
    int             think_budget;
    bool            forced_close;

    /* Partial UTF-8 holdback buffer so multi-byte Spanish chars / emojis never split mid-chunk */
    uint8_t         utf8_hold[4];
    int             utf8_hold_len;

    StrBuf          reason_acc;
    StrBuf          content_acc;
    StrBuf          tool_xml_acc;

    ParsedToolCall *calls;
    int             n_calls;
    int             cap_calls;

    /* Optional client stop sequences */
    const char    **stop_seqs;
    int             n_stop_seqs;
    bool            hit_stop_seq;
} HttpGenSink;

static int utf8_complete_prefix_len(const uint8_t *b, int len) {
    if (len <= 0) return 0;
    /* Scan backwards at most 3 bytes for an incomplete multi-byte leader */
    for (int back = 1; back <= 3 && back <= len; back++) {
        uint8_t lead = b[len - back];
        if ((lead & 0xC0) == 0x80) continue; /* continuation byte */
        int expected = 1;
        if ((lead & 0xE0) == 0xC0) expected = 2;
        else if ((lead & 0xF0) == 0xE0) expected = 3;
        else if ((lead & 0xF8) == 0xF0) expected = 4;
        if (back < expected) return len - back;
        return len;
    }
    return len;
}

static void sse_send_delta(HttpGenSink *s, const char *field, const char *text, size_t len) {
    if (len == 0 || s->client_aborted) return;
    if (s->stream) {
        StrBuf chunk;
        sb_init(&chunk, len + 256);
        sb_appendf(&chunk,
                   "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                   "\"created\":%lld,\"model\":\"qwen4-35b-a3b\","
                   "\"choices\":[{\"index\":0,\"delta\":{\"%s\":\"",
                   s->cmpl_id, s->created_ts, field);
        sb_append_json_str_inner(&chunk, text, len);
        sb_append_cstr(&chunk, "\"},\"finish_reason\":null}]}\n\n");
        if (!sock_send_all(s->fd, chunk.data, chunk.len)) {
            s->client_aborted = true;
        }
        sb_free(&chunk);
    }
}

static void sse_send_tool_call(HttpGenSink *s, int idx, const char *fn_name, const char *args_json) {
    if (!s->stream || s->client_aborted) return;
    StrBuf chunk;
    sb_init(&chunk, strlen(fn_name) + strlen(args_json) + 512);
    sb_appendf(&chunk,
               "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
               "\"created\":%lld,\"model\":\"qwen4-35b-a3b\","
               "\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,"
               "\"id\":\"call_%s_%d\",\"type\":\"function\",\"function\":{\"name\":\"",
               s->cmpl_id, s->created_ts, idx, s->cmpl_id, idx);
    sb_append_json_str_inner(&chunk, fn_name, strlen(fn_name));
    sb_append_cstr(&chunk, "\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n");

    sb_appendf(&chunk,
               "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
               "\"created\":%lld,\"model\":\"qwen4-35b-a3b\","
               "\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,"
               "\"function\":{\"arguments\":\"",
               s->cmpl_id, s->created_ts, idx);
    sb_append_json_str_inner(&chunk, args_json, strlen(args_json));
    sb_append_cstr(&chunk, "\"}}]},\"finish_reason\":null}]}\n\n");

    if (!sock_send_all(s->fd, chunk.data, chunk.len)) {
        s->client_aborted = true;
    }
    sb_free(&chunk);
}

static void sink_flush_utf8(HttpGenSink *s, bool force_all) {
    if (s->utf8_hold_len <= 0) return;
    int emit_n = force_all ? s->utf8_hold_len : utf8_complete_prefix_len(s->utf8_hold, s->utf8_hold_len);
    if (emit_n > 0) {
        if (s->in_think) {
            sb_append_n(&s->reason_acc, (const char *)s->utf8_hold, (size_t)emit_n);
            sse_send_delta(s, "reasoning_content", (const char *)s->utf8_hold, (size_t)emit_n);
        } else {
            size_t prev_len = s->content_acc.len;
            sb_append_n(&s->content_acc, (const char *)s->utf8_hold, (size_t)emit_n);
            /* Check optional client stop sequences */
            if (s->n_stop_seqs > 0) {
                for (int k = 0; k < s->n_stop_seqs; k++) {
                    const char *stop = s->stop_seqs[k];
                    size_t slen = strlen(stop);
                    if (slen == 0) continue;
                    size_t search_from = (prev_len > slen) ? (prev_len - slen) : 0;
                    const char *hit = (const char *)memmem(s->content_acc.data + search_from,
                                                           s->content_acc.len - search_from, stop, slen);
                    if (hit) {
                        size_t new_total = (size_t)(hit - s->content_acc.data);
                        if (new_total > prev_len) {
                            sse_send_delta(s, "content", s->content_acc.data + prev_len, new_total - prev_len);
                        }
                        s->content_acc.len = new_total;
                        s->content_acc.data[new_total] = '\0';
                        s->hit_stop_seq = true;
                        s->utf8_hold_len = 0;
                        return;
                    }
                }
            }
            sse_send_delta(s, "content", (const char *)s->utf8_hold, (size_t)emit_n);
        }
        int rem = s->utf8_hold_len - emit_n;
        if (rem > 0) memmove(s->utf8_hold, s->utf8_hold + emit_n, (size_t)rem);
        s->utf8_hold_len = rem;
    }
}

static void sink_emit_token(const Q4Model *m, int32_t id, HttpGenSink *s) {
    if (s->client_aborted || s->hit_stop_seq) return;

    if (id == Q4_TOK_THINK_END) {
        sink_flush_utf8(s, true);
        s->in_think = false;
        return;
    }
    if (id == Q4_TOK_TOOL_CALL) {
        sink_flush_utf8(s, true);
        s->in_think = false;
        s->in_tool  = true;
        s->tool_xml_acc.len = 0;
        if (s->tool_xml_acc.data) s->tool_xml_acc.data[0] = '\0';
        return;
    }
    if (id == Q4_TOK_TOOL_CALL_END) {
        if (s->in_tool) {
            s->in_tool = false;
            char *fn_name = NULL, *args_json = NULL;
            if (parse_qwen4_tool_xml(s->tool_xml_acc.data, s->tool_xml_acc.len, s->tools,
                                     &fn_name, &args_json)) {
                if (s->n_calls == s->cap_calls) {
                    int ncap = s->cap_calls ? s->cap_calls * 2 : 8;
                    ParsedToolCall *nc = (ParsedToolCall *)realloc(s->calls, (size_t)ncap * sizeof(ParsedToolCall));
                    if (nc) { s->calls = nc; s->cap_calls = ncap; }
                }
                if (s->n_calls < s->cap_calls) {
                    int idx = s->n_calls++;
                    s->calls[idx].name = fn_name;
                    s->calls[idx].args_json = args_json;
                    sse_send_tool_call(s, idx, fn_name, args_json);
                } else {
                    free(fn_name);
                    free(args_json);
                }
            } else {
                /* Fallback: emit malformed tool text as regular content so nothing is silently lost */
                sse_send_delta(s, "content", s->tool_xml_acc.data, s->tool_xml_acc.len);
                sb_append_n(&s->content_acc, s->tool_xml_acc.data, s->tool_xml_acc.len);
            }
            s->tool_xml_acc.len = 0;
            if (s->tool_xml_acc.data) s->tool_xml_acc.data[0] = '\0';
        }
        return;
    }

    char piece[256];
    int plen = q4_tokenizer_decode_piece(&m->tok, id, piece, (int)sizeof(piece));
    if (plen <= 0) return;

    if (s->in_tool) {
        sb_append_n(&s->tool_xml_acc, piece, (size_t)plen);
        return;
    }
    if (s->in_think) s->think_tokens++;

    /* Append piece bytes through small UTF-8 coalescer */
    int off = 0;
    while (off < plen && !s->hit_stop_seq && !s->client_aborted) {
        int space = (int)sizeof(s->utf8_hold) - s->utf8_hold_len;
        int take = (plen - off < space) ? (plen - off) : space;
        memcpy(s->utf8_hold + s->utf8_hold_len, piece + off, (size_t)take);
        s->utf8_hold_len += take;
        off += take;
        sink_flush_utf8(s, false);
        if (s->utf8_hold_len == (int)sizeof(s->utf8_hold)) {
            sink_flush_utf8(s, true);
        }
    }
}

static bool http_is_stop_token(const Q4Model *m, int32_t id) {
    return (id == (int32_t)m->weights.fhdr.eos_token_id ||
            id == Q4_TOK_IM_END ||
            id == Q4_TOK_PAD);
}

static bool http_try_force_close_think(Q4Model *m, int32_t *cur_tok, int32_t *gen_hist,
                                       int *n_gen, int eff_max_tokens, Q4SampleParams *sp,
                                       HttpGenSink *s, int32_t *all_gen_ids, int *n_all_gen) {
    if (!s->in_think || s->think_budget <= 0 || s->think_tokens < s->think_budget) {
        return false;
    }
    if (m->cur_pos + 2 >= m->max_ctx || *n_gen + 2 >= eff_max_tokens) {
        return false;
    }
    int32_t close_seq[2] = { *cur_tok, Q4_TOK_THINK_END };
    const float *logits = q4_model_prefill_chunk(m, close_seq, 2, true);
    s->forced_close = true;
    sink_emit_token(m, Q4_TOK_THINK_END, s);
    gen_hist[(*n_gen)++] = Q4_TOK_THINK_END;
    if (all_gen_ids && n_all_gen) all_gen_ids[(*n_all_gen)++] = Q4_TOK_THINK_END;

    if (!logits) return true;
    int32_t next_id = q4_sample_token(logits, Q4_VOCAB_SIZE, sp, gen_hist, *n_gen);
    if (http_is_stop_token(m, next_id)) {
        *cur_tok = next_id;
        return true;
    }
    sink_emit_token(m, next_id, s);
    gen_hist[(*n_gen)++] = next_id;
    if (all_gen_ids && n_all_gen) all_gen_ids[(*n_all_gen)++] = next_id;
    *cur_tok = next_id;
    return true;
}

/* ============================================================================
 * 6. Persistent Prefix Cache State & Request Handler
 * ============================================================================ */

static void handle_chat_completions(ServerState *srv, int fd, const HttpRequest *req) {
    JsonVal *rj = json_parse(req->body.data);
    if (!rj || rj->type != J_OBJ) {
        json_free(rj);
        send_http_error(fd, 400, "Bad Request", "Invalid JSON request body");
        return;
    }

    bool stream = false;
    const JsonVal *j_stream = json_get(rj, "stream");
    if (j_stream && j_stream->type == J_BOOL) stream = j_stream->u.b;

    bool include_usage = true;
    const JsonVal *j_so = json_get(rj, "stream_options");
    if (j_so && j_so->type == J_OBJ) {
        const JsonVal *iu = json_get(j_so, "include_usage");
        if (iu && iu->type == J_BOOL) include_usage = iu->u.b;
    }

    /* Sampling parameters */
    Q4SampleParams sp = srv->cfg->default_sp;
    const JsonVal *jv = json_get(rj, "temperature");
    if (jv && jv->type == J_NUM) sp.temperature = (float)jv->u.num;
    jv = json_get(rj, "top_p");
    if (jv && jv->type == J_NUM) sp.top_p = (float)jv->u.num;
    jv = json_get(rj, "top_k");
    if (jv && jv->type == J_NUM) sp.top_k = (int)jv->u.num;
    jv = json_get(rj, "seed");
    if (jv && jv->type == J_NUM) sp.rng_state = (uint64_t)jv->u.num;
    else                         sp.rng_state = srv->cfg->default_sp.rng_state + srv->req_counter * 1315423911ULL;

    int max_tokens = srv->cfg->default_max_tokens;
    jv = json_get(rj, "max_completion_tokens");
    if (!jv || jv->type != J_NUM) jv = json_get(rj, "max_tokens");
    if (jv && jv->type == J_NUM && (int)jv->u.num > 0) max_tokens = (int)jv->u.num;

    /* Reasoning effort resolution */
    Q4ThinkEffort effort = srv->cfg->default_effort;
    const char *re_str = json_as_str(json_get(rj, "reasoning_effort"), NULL);
    if (re_str) {
        Q4ThinkEffort parsed;
        if (q4_parse_think_effort(re_str, &parsed)) effort = parsed;
        else if (strcmp(re_str, "medium") == 0)     effort = Q4_THINK_HIGH;
    }
    const JsonVal *j_et_top = json_get(rj, "enable_thinking");
    if (j_et_top && j_et_top->type == J_BOOL) {
        if (!j_et_top->u.b) effort = Q4_THINK_OFF;
        else if (effort == Q4_THINK_OFF) effort = Q4_THINK_HIGH;
    }
    const JsonVal *j_ctk = json_get(rj, "chat_template_kwargs");
    if (j_ctk && j_ctk->type == J_OBJ) {
        const JsonVal *et = json_get(j_ctk, "enable_thinking");
        if (et && et->type == J_BOOL) {
            if (!et->u.b) effort = Q4_THINK_OFF;
            else if (effort == Q4_THINK_OFF) effort = Q4_THINK_HIGH;
        }
    }

    /* Stop sequences */
    const char *stop_arr[16];
    int n_stops = 0;
    const JsonVal *j_stop = json_get(rj, "stop");
    if (j_stop && j_stop->type == J_STR && j_stop->u.str.len > 0) {
        stop_arr[n_stops++] = j_stop->u.str.s;
    } else if (j_stop && j_stop->type == J_ARR) {
        for (size_t i = 0; i < j_stop->u.arr.count && n_stops < 16; i++) {
            const char *ss = json_as_str(j_stop->u.arr.items[i], NULL);
            if (ss && ss[0]) stop_arr[n_stops++] = ss;
        }
    }

    pthread_mutex_lock(&srv->mu);
    srv->req_counter++;
    uint64_t req_id = srv->req_counter;
    Q4Model *m = srv->model;

    /* Build official Qwen4 prompt tokens */
    TokVec prompt_tv;
    tv_init(&prompt_tv, 4096);
    int turn_asst_start = 0;
    build_qwen4_prompt_tokens(&m->tok, rj, effort, srv, &prompt_tv, &turn_asst_start);

    if (prompt_tv.len <= 0 || prompt_tv.len >= m->max_ctx - 8) {
        int plen = prompt_tv.len;
        tv_free(&prompt_tv);
        pthread_mutex_unlock(&srv->mu);
        json_free(rj);
        char errbuf[160];
        snprintf(errbuf, sizeof(errbuf), "Prompt length (%d tokens) exceeds model max_ctx (%d)", plen, m->max_ctx);
        send_http_error(fd, 400, "Bad Request", errbuf);
        return;
    }

    /* Longest Common Prefix (KV + DeltaNet + PLE state reuse!) */
    int lcp = 0;
    int max_cmp = (prompt_tv.len < srv->cached_len) ? prompt_tv.len : srv->cached_len;
    while (lcp < max_cmp && prompt_tv.ids[lcp] == srv->cached_tokens[lcp]) {
        lcp++;
    }
    int lcp_raw = lcp;
    if (lcp < srv->cached_len && srv->cached_len > 0) {
        char p_old[64] = "", p_new[64] = "";
        if (lcp < srv->cached_len) {
            int n1 = q4_tokenizer_decode_piece(&m->tok, srv->cached_tokens[lcp], p_old, 63);
            p_old[n1 > 0 ? n1 : 0] = '\0';
        }
        if (lcp < prompt_tv.len) {
            int n2 = q4_tokenizer_decode_piece(&m->tok, prompt_tv.ids[lcp], p_new, 63);
            p_new[n2 > 0 ? n2 : 0] = '\0';
        }
        printf("[HTTP #%llu] PREFIX MISS at %d/%d (prompt_len=%d): cached=%d(%s) vs req=%d(%s)\n",
               (unsigned long long)req_id, lcp, srv->cached_len, prompt_tv.len,
               srv->cached_tokens[lcp], p_old,
               (lcp < prompt_tv.len) ? prompt_tv.ids[lcp] : -1, p_new);
    }

    /* DeltaNet/PLE cannot rewind backwards in time without checkpoints; if prefix diverges, reset cleanly.
     * Note: if exact full prefix matches (lcp == cached_len) AND lcp == prompt_tv.len, rewind 1 token?
     * Normally prompt_tv has assistant suffix appended, so lcp <= cached_len < prompt_tv.len when hitting. */
    int eval_start = 0;
    if (lcp == srv->cached_len && srv->cached_len > 0 && lcp < prompt_tv.len && m->cur_pos == srv->cached_len) {
        eval_start = lcp;
    } else {
        if (m->cur_pos > 0 || srv->cached_len > 0) {
            q4_model_reset_state(m);
            srv->cached_len = 0;
            srv->n_spans = 0;
        }
        eval_start = 0;
        lcp = 0;
    }

    if (stream) {
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key, x-api-key\r\n"
            "Connection: close\r\n\r\n";
        if (!sock_send_cstr(fd, sse_hdr)) {
            tv_free(&prompt_tv);
            pthread_mutex_unlock(&srv->mu);
            json_free(rj);
            return;
        }
    }

    q4_nvme_reset_stats(&m->nvme);
    double t_req0 = h_now_sec();
    double tp0 = h_now_sec();

    int n_eval = prompt_tv.len - eval_start;
    const float *logits = NULL;
    for (int off = eval_start; off < prompt_tv.len; off += m->prefill_batch) {
        int ch = (prompt_tv.len - off > m->prefill_batch) ? m->prefill_batch : (prompt_tv.len - off);
        bool is_last = (off + ch == prompt_tv.len);
        logits = q4_model_prefill_chunk(m, prompt_tv.ids + off, ch, is_last);
        if (!logits && is_last) break;
    }
    double tp_dt = h_now_sec() - tp0;

    /* Update cached_tokens with the evaluated prompt prefix */
    memcpy(srv->cached_tokens, prompt_tv.ids, (size_t)prompt_tv.len * sizeof(int32_t));
    srv->cached_len = prompt_tv.len;

    int avail_ctx = m->max_ctx - m->cur_pos - 2;
    int eff_max_tokens = (max_tokens > 0 && max_tokens < avail_ctx) ? max_tokens : avail_ctx;
    if (eff_max_tokens < 0) eff_max_tokens = 0;

    int32_t *gen_hist    = (int32_t *)malloc((size_t)(eff_max_tokens + 16) * sizeof(int32_t));
    int32_t *all_gen_ids = (int32_t *)malloc((size_t)(eff_max_tokens + 16) * sizeof(int32_t));

    HttpGenSink sink;
    memset(&sink, 0, sizeof(sink));
    sink.fd            = fd;
    sink.stream        = stream;
    sink.include_usage = include_usage;
    snprintf(sink.cmpl_id, sizeof(sink.cmpl_id), "chatcmpl-q4-%llu", (unsigned long long)req_id);
    sink.created_ts    = (long long)time(NULL);
    sink.tools         = json_get(rj, "tools");
    sink.in_think      = (effort != Q4_THINK_OFF);
    sink.think_budget  = srv->cfg->default_think_budget;
    sink.stop_seqs     = stop_arr;
    sink.n_stop_seqs   = n_stops;
    sb_init(&sink.reason_acc, 512);
    sb_init(&sink.content_acc, 1024);
    sb_init(&sink.tool_xml_acc, 512);

    if (stream) {
        char init_ev[256];
        snprintf(init_ev, sizeof(init_ev),
                 "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                 "\"created\":%lld,\"model\":\"qwen4-35b-a3b\","
                 "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n",
                 sink.cmpl_id, sink.created_ts);
        if (!sock_send_cstr(fd, init_ev)) sink.client_aborted = true;
    }

    double td0 = h_now_sec();
    int n_gen = 0;
    int n_all_gen = 0;
    bool hit_eos = false;
    Q4Telemetry http_tel;
    memset(&http_tel, 0, sizeof(http_tel));

    if (logits && eff_max_tokens > 0 && gen_hist && all_gen_ids && !sink.client_aborted) {
        int32_t cur_tok = q4_sample_token(logits, Q4_VOCAB_SIZE, &sp, gen_hist, n_gen);
        if (http_is_stop_token(m, cur_tok)) {
            hit_eos = true;
        } else {
            sink_emit_token(m, cur_tok, &sink);
            gen_hist[n_gen++] = cur_tok;
            all_gen_ids[n_all_gen++] = cur_tok;

            while (n_gen < eff_max_tokens && !sink.client_aborted && !sink.hit_stop_seq) {
                if (http_try_force_close_think(m, &cur_tok, gen_hist, &n_gen, eff_max_tokens, &sp,
                                               &sink, all_gen_ids, &n_all_gen)) {
                    if (http_is_stop_token(m, cur_tok)) { hit_eos = true; break; }
                    continue;
                }
                int32_t emitted[3];
                int     n_out      = 0;
                bool    step_eos   = false;
                if (q4_model_decode_step(m, &cur_tok, &sp, gen_hist, n_gen,
                                         eff_max_tokens - n_gen, &http_tel,
                                         emitted, &n_out, &step_eos) != 0) {
                    break;
                }
                for (int i = 0; i < n_out; i++) {
                    if (sink.client_aborted || sink.hit_stop_seq) break;
                    sink_emit_token(m, emitted[i], &sink);
                    gen_hist[n_gen++] = emitted[i];
                    all_gen_ids[n_all_gen++] = emitted[i];
                }
                if (step_eos) { hit_eos = true; break; }
            }
        }
    }
    sink_flush_utf8(&sink, true);
    double td_dt = h_now_sec() - td0;

    /* Feed closing <|im_end|>\n only if request completed normally (not aborted mid-generation) */
    if (!sink.client_aborted && m->cur_pos == srv->cached_len + n_all_gen && m->cur_pos + 2 < m->max_ctx) {
        if (n_all_gen > 0) {
            memcpy(srv->cached_tokens + srv->cached_len, all_gen_ids, (size_t)n_all_gen * sizeof(int32_t));
            srv->cached_len += n_all_gen;
        }
        int32_t close_toks[2] = { Q4_TOK_IM_END, 198 };
        q4_model_prefill_chunk(m, close_toks, 2, false);
        srv->cached_tokens[srv->cached_len++] = Q4_TOK_IM_END;
        srv->cached_tokens[srv->cached_len++] = 198;

        /* Trim stale spans past lcp and record this assistant turn span */
        int valid_spans = 0;
        for (int s = 0; s < srv->n_spans; s++) {
            if (srv->spans[s].end_pos <= lcp) srv->spans[valid_spans++] = srv->spans[s];
        }
        srv->n_spans = valid_spans;
        if (srv->n_spans >= Q4_MAX_ASST_SPANS) {
            memmove(&srv->spans[0], &srv->spans[1], (Q4_MAX_ASST_SPANS - 1) * sizeof(AsstSpan));
            srv->n_spans = Q4_MAX_ASST_SPANS - 1;
        }
        AsstSpan *nsp = &srv->spans[srv->n_spans++];
        memset(nsp, 0, sizeof(*nsp));
        nsp->start_pos = turn_asst_start;
        nsp->end_pos   = srv->cached_len;
        if (sink.n_calls > 0) {
            snprintf(nsp->call_id_prefix, sizeof(nsp->call_id_prefix), "call_%s_", sink.cmpl_id);
        }
        const char *cs = sink.content_acc.data ? sink.content_acc.data : "";
        size_t cl = sink.content_acc.len;
        while (cl > 0 && (*cs == ' ' || *cs == '\t' || *cs == '\n' || *cs == '\r')) { cs++; cl--; }
        while (cl > 0 && (cs[cl - 1] == ' ' || cs[cl - 1] == '\t' || cs[cl - 1] == '\n' || cs[cl - 1] == '\r')) cl--;
        nsp->content_hash = q4_fnv1a64(cs, cl);
    } else if (sink.client_aborted) {
        /* Aborted mid-stream: reset so partial unfinished turn doesn't poison next request */
        q4_model_reset_state(m);
        srv->cached_len = 0;
        srv->n_spans = 0;
    }

    const char *finish_reason = (sink.n_calls > 0) ? "tool_calls"
                              : (hit_eos || sink.hit_stop_seq) ? "stop"
                              : "length";

    if (stream) {
        if (!sink.client_aborted) {
            StrBuf tail;
            sb_init(&tail, 512);
            sb_appendf(&tail,
                       "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                       "\"created\":%lld,\"model\":\"qwen4-35b-a3b\","
                       "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}\n\n",
                       sink.cmpl_id, sink.created_ts, finish_reason);
            if (sink.include_usage) {
                sb_appendf(&tail,
                           "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                           "\"created\":%lld,\"model\":\"qwen4-35b-a3b\",\"choices\":[],"
                           "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                           "\"prompt_tokens_details\":{\"cached_tokens\":%d}}}\n\n",
                           sink.cmpl_id, sink.created_ts,
                           prompt_tv.len, n_gen, prompt_tv.len + n_gen, lcp);
            }
            sb_append_cstr(&tail, "data: [DONE]\n\n");
            sock_send_all(fd, tail.data, tail.len);
            sb_free(&tail);
        }
    } else {
        StrBuf resp;
        sb_init(&resp, sink.content_acc.len + sink.reason_acc.len + 1024);
        sb_appendf(&resp,
                   "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%lld,"
                   "\"model\":\"qwen4-35b-a3b\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",",
                   sink.cmpl_id, sink.created_ts);
        if (sink.n_calls > 0 && sink.content_acc.len == 0) {
            sb_append_cstr(&resp, "\"content\":null");
        } else {
            sb_append_cstr(&resp, "\"content\":\"");
            sb_append_json_str_inner(&resp, sink.content_acc.data, sink.content_acc.len);
            sb_append_ch(&resp, '"');
        }
        if (sink.reason_acc.len > 0) {
            sb_append_cstr(&resp, ",\"reasoning_content\":\"");
            sb_append_json_str_inner(&resp, sink.reason_acc.data, sink.reason_acc.len);
            sb_append_ch(&resp, '"');
        }
        if (sink.n_calls > 0) {
            sb_append_cstr(&resp, ",\"tool_calls\":[");
            for (int c = 0; c < sink.n_calls; c++) {
                if (c > 0) sb_append_ch(&resp, ',');
                sb_appendf(&resp, "{\"id\":\"call_%s_%d\",\"type\":\"function\",\"function\":{\"name\":\"",
                           sink.cmpl_id, c);
                sb_append_json_str_inner(&resp, sink.calls[c].name, strlen(sink.calls[c].name));
                sb_append_cstr(&resp, "\",\"arguments\":\"");
                sb_append_json_str_inner(&resp, sink.calls[c].args_json, strlen(sink.calls[c].args_json));
                sb_append_cstr(&resp, "\"}}");
            }
            sb_append_ch(&resp, ']');
        }
        sb_appendf(&resp,
                   "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,"
                   "\"completion_tokens\":%d,\"total_tokens\":%d,"
                   "\"prompt_tokens_details\":{\"cached_tokens\":%d}}}",
                   finish_reason, prompt_tv.len, n_gen, prompt_tv.len + n_gen, lcp);
        send_http_json(fd, 200, "OK", resp.data);
        sb_free(&resp);
    }

    double total_dt = h_now_sec() - t_req0;
    double p_tps = (n_eval > 0 && tp_dt > 1e-6) ? ((double)n_eval / tp_dt) : 0.0;
    double d_tps = (n_gen  > 0 && td_dt > 1e-6) ? ((double)n_gen  / td_dt) : 0.0;
    (void)lcp_raw;
    printf("[HTTP #%llu] %s | ctx=%d/%d | prompt=%d (hit=%d, eval=%d @ %.1f tok/s) | gen=%d @ %.1f tok/s | tools=%d | %.2fs%s\n",
           (unsigned long long)req_id, stream ? "SSE" : "JSON",
           m->cur_pos, m->max_ctx, prompt_tv.len, lcp, n_eval, p_tps,
           n_gen, d_tps, sink.n_calls, total_dt,
           sink.client_aborted ? " [ABORTED]" : "");
    fflush(stdout);

    for (int c = 0; c < sink.n_calls; c++) {
        free(sink.calls[c].name);
        free(sink.calls[c].args_json);
    }
    free(sink.calls);
    sb_free(&sink.reason_acc);
    sb_free(&sink.content_acc);
    sb_free(&sink.tool_xml_acc);
    free(gen_hist);
    free(all_gen_ids);
    tv_free(&prompt_tv);
    pthread_mutex_unlock(&srv->mu);
    json_free(rj);
}

static void handle_client(ServerState *srv, int cfd) {
    HttpRequest req;
    int rc = read_http_request(cfd, &req);
    if (rc != 0) {
        if (rc == -2) send_http_error(cfd, 413, "Payload Too Large", "Request exceeds 32 MiB limit");
        sb_free(&req.body);
        return;
    }

    if (strcmp(req.method, "OPTIONS") == 0) {
        sock_send_cstr(cfd,
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key, x-api-key\r\n"
            "Content-Length: 0\r\nConnection: close\r\n\r\n");
    } else if (strcmp(req.method, "GET") == 0 &&
               (strcmp(req.path, "/health") == 0 || strcmp(req.path, "/v1/health") == 0)) {
        char hbuf[256];
        snprintf(hbuf, sizeof(hbuf),
                 "{\"status\":\"ok\",\"model\":\"qwen4-35b-a3b\",\"ctx\":%d,\"cur_pos\":%d,\"kv\":\"%s\"}",
                 srv->model->max_ctx, srv->model->cur_pos,
                 srv->model->kv_type == Q4_TYPE_Q8_0 ? "q8" : "fp16");
        send_http_json(cfd, 200, "OK", hbuf);
    } else if (strcmp(req.method, "GET") == 0 &&
               (strcmp(req.path, "/v1/models") == 0 || strcmp(req.path, "/models") == 0)) {
        char mbuf[512];
        snprintf(mbuf, sizeof(mbuf),
                 "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\","
                 "\"created\":1700000000,\"owned_by\":\"jetson-orin-nano-sm87\",\"context_window\":%d}]}",
                 srv->model->max_ctx);
        send_http_json(cfd, 200, "OK", mbuf);
    } else if (strcmp(req.method, "POST") == 0 &&
               (strcmp(req.path, "/v1/chat/completions") == 0 || strcmp(req.path, "/chat/completions") == 0)) {
        handle_chat_completions(srv, cfd, &req);
    } else {
        send_http_error(cfd, 404, "Not Found", "Unsupported endpoint (use GET /v1/models or POST /v1/chat/completions)");
    }

    sb_free(&req.body);
}

int q4_http_serve(Q4Model *m, const Q4HttpConfig *cfg) {
    if (!m || !cfg) return -1;
    signal(SIGPIPE, SIG_IGN);

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        perror("socket");
        return -1;
    }

    int yes = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)cfg->port);
    if (!cfg->host || strcmp(cfg->host, "0.0.0.0") == 0 || strcmp(cfg->host, "*") == 0) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (inet_pton(AF_INET, cfg->host, &addr.sin_addr) != 1) {
        fprintf(stderr, "[HTTP] Invalid host: %s\n", cfg->host);
        close(lfd);
        return -1;
    }

    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        close(lfd);
        return -1;
    }
    if (listen(lfd, 16) != 0) {
        perror("listen");
        close(lfd);
        return -1;
    }

    ServerState srv;
    memset(&srv, 0, sizeof(srv));
    srv.model = m;
    srv.cfg   = cfg;
    pthread_mutex_init(&srv.mu, NULL);
    srv.cached_tokens = (int32_t *)malloc((size_t)m->max_ctx * sizeof(int32_t));
    if (!srv.cached_tokens) {
        fprintf(stderr, "[HTTP] OOM allocating cached_tokens\n");
        close(lfd);
        return -1;
    }

    printf("\n==========================================================================\n");
    printf("  QWEN4-35B-A3B — BARE-METAL OPENAI HTTP SERVER (Jetson Orin Nano sm_87)\n");
    printf("  URL       : http://%s:%d/v1\n", cfg->host ? cfg->host : "0.0.0.0", cfg->port);
    printf("  Endpoints : GET /health | GET /v1/models | POST /v1/chat/completions\n");
    printf("  Config    : ctx=%d | kv=%s | batch=%d | MTP K=%d | think=%s | max_tok=%d\n",
           m->max_ctx, m->kv_type == Q4_TYPE_Q8_0 ? "q8" : "fp16",
           m->prefill_batch, m->mtp_draft_k,
           q4_think_effort_name(cfg->default_effort), cfg->default_max_tokens);
    printf("==========================================================================\n");
    fflush(stdout);

    for (;;) {
        struct sockaddr_in cli_addr;
        socklen_t cli_len = sizeof(cli_addr);
        int cfd = accept(lfd, (struct sockaddr *)&cli_addr, &cli_len);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            perror("accept");
            break;
        }
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        handle_client(&srv, cfd);
        close(cfd);
    }

    free(srv.cached_tokens);
    pthread_mutex_destroy(&srv.mu);
    close(lfd);
    return 0;
}
