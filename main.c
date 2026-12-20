/*
 * main.c — Bare-Metal CLI & Interactive Chat Engine for Qwen4-35B-A3B on Jetson Orin Nano (sm_87)
 *          Batched Prefill (--batch 64), 32K Context (--ctx 32768), MTP B=2 / B=3 (--mtp 0|1|2)
 */

#include "qwen4_model.h"
#include "http_server.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define QWEN4_HF_URL_SHARD1 "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
#define QWEN4_HF_URL_SHARD2 "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf"
#define QWEN4_GGUF_NAME1    "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
#define QWEN4_GGUF_NAME2    "Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf"
#define QWEN4_SHARD1_BYTES  19360743520ULL
#define QWEN4_SHARD2_BYTES  11520258240ULL

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static bool is_stop_token(const Q4Model *m, int32_t id) {
    return (id == (int32_t)m->weights.fhdr.eos_token_id ||
            id == Q4_TOK_IM_END ||
            id == Q4_TOK_PAD);
}

typedef struct {
    bool in_think;
    bool use_ansi;
    int  think_tokens;
    int  think_budget;
    bool forced_close;
} ThinkStreamState;

static void emit_token(const Q4Model *m, int32_t id, ThinkStreamState *ts) {
    if (id == Q4_TOK_THINK_END) {
        if (ts->in_think) {
            ts->in_think = false;
            fputs(ts->use_ansi ? "\n</think>\033[0m\n\n" : "\n</think>\n\n", stdout);
            fflush(stdout);
        }
        return;
    }
    char piece_buf[256];
    int plen = q4_tokenizer_decode_piece(&m->tok, id, piece_buf, (int)sizeof(piece_buf));
    if (plen > 0) {
        fwrite(piece_buf, 1, (size_t)plen, stdout);
        fflush(stdout);
    }
    if (ts->in_think) ts->think_tokens++;
}

/* Gracefully inject </think> when optional --think-budget is reached (works with MTP 0/1/2!) */
static bool try_force_close_think(Q4Model *m, int32_t *cur_tok, int32_t *gen_hist,
                                  int *n_gen, int eff_max_tokens, Q4SampleParams *sp,
                                  ThinkStreamState *ts) {
    if (!ts->in_think || ts->think_budget <= 0 || ts->think_tokens < ts->think_budget) {
        return false;
    }
    if (m->cur_pos + 2 >= m->max_ctx || *n_gen + 2 >= eff_max_tokens) {
        return false;
    }

    int32_t close_seq[2] = { *cur_tok, Q4_TOK_THINK_END };
    const float *logits = q4_model_prefill_chunk(m, close_seq, 2, true);
    ts->forced_close = true;
    emit_token(m, Q4_TOK_THINK_END, ts);
    gen_hist[(*n_gen)++] = Q4_TOK_THINK_END;

    if (!logits) return true;
    int32_t next_id = q4_sample_token(logits, Q4_VOCAB_SIZE, sp, gen_hist, *n_gen);
    if (is_stop_token(m, next_id)) {
        *cur_tok = next_id;
        return true;
    }
    emit_token(m, next_id, ts);
    gen_hist[(*n_gen)++] = next_id;
    *cur_tok = next_id;
    return true;
}

static void print_usage(const char *prog) {
    printf("Usage: %s [options]\n"
           "  --pull               Download Qwen4-35B-A3B-UD-Q3_K_XL GGUF shards from Hugging Face & pack for NVMe\n"
           "  --gguf-dir <dir>     Directory for downloaded GGUF shards (default: $HOME/Downloads)\n"
           "  --variant <V>        Packed variant: q3 (UD-Q3_K_XL, default) or ternary (T-Qwen4 2.1 bpw)\n"
           "  --model-dir <dir>    Directory containing qwen4_fixed.bin & qwen4_experts.bin (overrides --variant)\n"
           "  --cache-mb <MB>      Hot expert cache size in LPDDR5 (default: 0 = auto <6.2 GiB)\n"
           "  --no-stream-embd     Load full token_embd into RAM (default streams via O_DIRECT = 0 MiB RAM)\n"
           "  --lookahead <0|1|2>  Inter-layer prefetch (L->L+1): 0=OFF, 1=fast(d_cur), 2=HC_ffn+router (default: auto)\n"
           "  --lookahead-max <N>  Max lookahead misses prefetched per layer (default: 6)\n"
           "  --down-bits <4|3|2>  Bit-planes for cached down_exps Q4_K: 4=lossless (default), 3=P3(3.5bpw), 2=P2(2.5bpw)\n"
           "  --cache-policy <P>   Cache policy: slru (SLRU+LFU anti-thrashing, default) or lru (classic LRU)\n"
           "  --no-prewarm         Disable startup expert pre-warming from expert-profile.bin\n"
           "  --no-graphs          Disable Sub-block CUDA Graphs during decode (default: enabled)\n"
           "  --mtp <0|1|2>        Multi-Token Prediction blk.40: 0=OFF, 1=B=2 (1 draft), 2=B=3 (2 drafts) (default: 0)\n"
           "  --experts <1..8>     Max active routed experts per layer (default: 8)\n"
           "  --exp-min-ratio <R>  Dynamic pruning: drop experts with weight < R * top1_weight (default: 0.0 = off)\n"
           "  --batch <1..1024>    Chunk size for Batched Prefill (default: 512)\n"
           "  --kv <q8|fp16>       KV Cache format: q8 (INT8 272B/vec, default) or fp16 (512B/vec)\n"
           "  --ctx <tokens>       KV Cache context window (default: 4096, max: 65536)\n"
           "  --io <pinned|uring>  NVMe backend: pinned (6-CPU 128KiB, 0 stalls) or uring (io_uring IOPOLL)\n"
           "  --max-tokens <N>     Max tokens per reply (default: 1024; 0 = unlimited up to --ctx)\n"
           "  --think [level]      Qwen 4 native reasoning: off, low, high, xhigh (default: off; --think alone = high)\n"
           "  --think-budget <N>   Optional token cap inside <think> before forcing </think> (default: 0 = native)\n"
           "  --temp <val>         Temperature (0 = deterministic greedy, default: 0.7)\n"
           "  --top-k <K>          Top-K sampling (default: 20)\n"
           "  --top-p <P>          Top-P nucleus sampling (default: 0.95)\n"
           "  --rep-pen <R>        Repetition penalty (default: 1.05)\n"
           "  --system <text>      Initial system prompt\n"
           "  --prompt <text>      Single-shot prompt mode (omit for interactive CLI chat)\n"
           "  --prompt-file <path> Read single-shot prompt from file (useful for long-context benchmarks)\n"
           "  --seed <N>           PRNG seed (default: 42)\n"
           "  --serve              Start OpenAI-compatible HTTP/SSE server (/v1/chat/completions, /v1/models)\n"
           "  --host <ip>          Listen IP for --serve (default: 0.0.0.0)\n"
           "  --port <N>           TCP port for --serve (default: 8080)\n", prog);
}

static void run_turn(Q4Model *m, const char *formatted_segment, int max_tokens,
                     Q4ThinkEffort effort, int think_budget,
                     Q4SampleParams *sp, Q4Telemetry *tel) {
    int32_t *prompt_ids = (int32_t *)malloc((size_t)m->max_ctx * sizeof(int32_t));
    if (!prompt_ids) {
        fprintf(stderr, "OOM allocating prompt buffer\n");
        return;
    }

    int n_prompt = q4_tokenizer_encode(&m->tok, formatted_segment, strlen(formatted_segment),
                                       prompt_ids, m->max_ctx, true);
    if (n_prompt <= 0) { free(prompt_ids); return; }

    q4_nvme_reset_stats(&m->nvme);
    m->stat_exp_kept    = 0;
    m->stat_exp_calls   = 0;
    m->stat_embd_hits   = 0;
    m->stat_embd_misses = 0;
    m->stat_embd_io_s   = 0.0;

    /* 1. Batched Prefill in chunks of m->prefill_batch (up to 64 tokens per pass!) */
    double tp0 = now_sec();
    const float *logits = NULL;
    for (int off = 0; off < n_prompt; off += m->prefill_batch) {
        int ch = (n_prompt - off > m->prefill_batch) ? m->prefill_batch : (n_prompt - off);
        bool is_last = (off + ch == n_prompt);
        logits = q4_model_prefill_chunk(m, prompt_ids + off, ch, is_last);
        if (!logits && is_last) {
            fprintf(stderr, "\n[Error] Context limit reached during prompt eval (%d/%d).\n", m->cur_pos, m->max_ctx);
            free(prompt_ids);
            return;
        }
    }
    double tp_dt = now_sec() - tp0;

    int avail_ctx = m->max_ctx - m->cur_pos;
    int eff_max_tokens = (max_tokens > 0 && max_tokens < avail_ctx) ? max_tokens : avail_ctx;
    if (eff_max_tokens < 0) eff_max_tokens = 0;

    int32_t *gen_hist = (int32_t *)malloc((size_t)(eff_max_tokens + 16) * sizeof(int32_t));
    if (!gen_hist) {
        fprintf(stderr, "OOM allocating gen_hist buffer\n");
        free(prompt_ids);
        return;
    }

    ThinkStreamState ts;
    ts.in_think     = (effort != Q4_THINK_OFF);
    ts.use_ansi     = (isatty(STDOUT_FILENO) != 0);
    ts.think_tokens = 0;
    ts.think_budget = think_budget;
    ts.forced_close = false;

    if (ts.in_think) {
        fputs(ts.use_ansi ? "\033[2m<think>\n" : "<think>\n", stdout);
        fflush(stdout);
    }

    /* 2. Decode Loop: Unified B=1 (--mtp 0), B=2 (--mtp 1), or B=3 (--mtp 2) */
    double td0 = now_sec();
    int n_gen = 0;

    memset(tel, 0, sizeof(*tel));

    if (logits && eff_max_tokens > 0) {
        int32_t cur_tok = q4_sample_token(logits, Q4_VOCAB_SIZE, sp, gen_hist, n_gen);
        if (!is_stop_token(m, cur_tok)) {
            emit_token(m, cur_tok, &ts);
            gen_hist[n_gen++] = cur_tok;

            while (n_gen < eff_max_tokens) {
                if (try_force_close_think(m, &cur_tok, gen_hist, &n_gen, eff_max_tokens, sp, &ts)) {
                    if (is_stop_token(m, cur_tok)) break;
                    continue;
                }
                int32_t emitted[3];
                int     n_out   = 0;
                bool    hit_eos = false;
                if (q4_model_decode_step(m, &cur_tok, sp, gen_hist, n_gen,
                                         eff_max_tokens - n_gen, tel,
                                         emitted, &n_out, &hit_eos) != 0) {
                    break;
                }
                for (int i = 0; i < n_out; i++) {
                    emit_token(m, emitted[i], &ts);
                    gen_hist[n_gen++] = emitted[i];
                }
                if (hit_eos) break;
            }
        }
    }
    double td_dt = now_sec() - td0;
    if (ts.in_think && ts.use_ansi) fputs("\033[0m", stdout);
    printf("\n");
    if (effort != Q4_THINK_OFF) {
        if (max_tokens > 0) {
            printf("[Reasoning: %s | <think> tokens: %d%s | max_tokens: %d]\n",
                   q4_think_effort_name(effort), ts.think_tokens,
                   ts.forced_close ? " (limit reached)" : "", max_tokens);
        } else {
            printf("[Reasoning: %s | <think> tokens: %d%s | max_tokens: unlimited]\n",
                   q4_think_effort_name(effort), ts.think_tokens,
                   ts.forced_close ? " (limit reached)" : "");
        }
    }

    /* Feed closing <|im_end|>\n into KV/DeltaNet/MTP state for multi-turn continuity */
    if (m->cur_pos + 2 < m->max_ctx) {
        int32_t close_toks[2] = { Q4_TOK_IM_END, 198 };
        q4_model_prefill_chunk(m, close_toks, 2, false);
    }

    tel->prompt_tokens     = n_prompt;
    tel->prompt_sec        = tp_dt;
    tel->decode_tokens     = n_gen;
    tel->decode_sec        = td_dt;
    tel->nvme_hits         = m->nvme.stat_hits;
    tel->nvme_misses       = m->nvme.stat_misses;
    tel->nvme_bytes        = m->nvme.stat_bytes_read;
    tel->nvme_io_sum_s     = m->nvme.stat_io_time_sum_s;
    tel->nvme_wait_s       = m->nvme.stat_wait_time_s;
    tel->nvme_max_batch_ms = m->nvme.stat_max_batch_ms;
    tel->ple_io_sum_s      = m->nvme.stat_ple_time_sum_s;
    tel->ple_batches       = m->nvme.stat_ple_batches;
    tel->mtp_draft_k       = m->mtp_draft_k;
    tel->exp_kept_total    = m->stat_exp_kept;
    tel->exp_calls_total   = m->stat_exp_calls;
    tel->embd_hits         = m->stat_embd_hits;
    tel->embd_misses       = m->stat_embd_misses;
    tel->embd_io_s         = m->stat_embd_io_s;
    tel->pf_issued         = m->nvme.stat_pf_issued;
    tel->pf_used           = m->nvme.stat_pf_used;
    tel->pf_ready_hits     = m->nvme.stat_pf_ready_hits;
    tel->pf_joined         = m->nvme.stat_pf_joined;
    tel->pf_cancelled      = m->nvme.stat_pf_cancelled;

    free(prompt_ids);
    free(gen_hist);
}

static char *read_file_text(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0) { fclose(fp); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return NULL; }
    size_t nr = fread(buf, 1, (size_t)sz, fp);
    buf[nr] = '\0';
    fclose(fp);
    return buf;
}

static int ensure_dir_p(const char *dir) {
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", dir);
    size_t n = strlen(tmp);
    while (n > 1 && tmp[n - 1] == '/') tmp[--n] = '\0';
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int run_subproc(const char *file, char *const argv[]) {
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); return -1; }
    if (pid == 0) {
        execvp(file, argv);
        perror(file);
        _exit(127);
    }
    int st = 0;
    if (waitpid(pid, &st, 0) < 0) return -1;
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

static int pull_and_pack_qwen4(const char *prog_path, const char *gguf_dir, const char *model_dir) {
    if (ensure_dir_p(gguf_dir) != 0 || ensure_dir_p(model_dir) != 0) {
        fprintf(stderr, "FATAL: Failed to create target directories (%s / %s)\n", gguf_dir, model_dir);
        return -1;
    }

    char shard1[2048], shard2[2048];
    snprintf(shard1, sizeof(shard1), "%s/%s", gguf_dir, QWEN4_GGUF_NAME1);
    snprintf(shard2, sizeof(shard2), "%s/%s", gguf_dir, QWEN4_GGUF_NAME2);

    const char *urls[2]  = { QWEN4_HF_URL_SHARD1, QWEN4_HF_URL_SHARD2 };
    const char *paths[2] = { shard1, shard2 };
    const uint64_t expected_sz[2] = { QWEN4_SHARD1_BYTES, QWEN4_SHARD2_BYTES };

    for (int k = 0; k < 2; k++) {
        struct stat st;
        if (stat(paths[k], &st) == 0 && (uint64_t)st.st_size == expected_sz[k]) {
            printf("[Pull] Shard %d/2 already complete: %s (%.2f GiB)\n",
                   k + 1, paths[k], (double)st.st_size / (1024.0 * 1024.0 * 1024.0));
            continue;
        }
        printf("[Pull] Downloading shard %d/2 from Hugging Face -> %s\n", k + 1, paths[k]);
        fflush(stdout);
        char *cargv[] = { "curl", "-L", "--fail", "--retry", "3", "-C", "-", "-o",
                          (char *)paths[k], (char *)urls[k], NULL };
        if (run_subproc("curl", cargv) != 0) {
            fprintf(stderr, "FATAL: curl failed downloading %s\n", urls[k]);
            return -1;
        }
    }

    char fixed_p[2048], exp_p[2048];
    snprintf(fixed_p, sizeof(fixed_p), "%s/qwen4_fixed.bin", model_dir);
    snprintf(exp_p, sizeof(exp_p), "%s/qwen4_experts.bin", model_dir);
    struct stat st_f, st_e;
    if (stat(fixed_p, &st_f) == 0 && st_f.st_size > 0 &&
        stat(exp_p, &st_e) == 0 && st_e.st_size > 0) {
        printf("[Pull] Packed model already ready in %s (skipping repack).\n", model_dir);
        return 0;
    }

    char packer_bin[1024];
    const char *slash = strrchr(prog_path, '/');
    if (slash) {
        size_t dlen = (size_t)(slash - prog_path);
        if (dlen >= sizeof(packer_bin) - 16) dlen = sizeof(packer_bin) - 16;
        memcpy(packer_bin, prog_path, dlen);
        packer_bin[dlen] = '\0';
        strcat(packer_bin, "/qwen4_packer");
    } else {
        snprintf(packer_bin, sizeof(packer_bin), "./qwen4_packer");
    }
    if (access(packer_bin, X_OK) != 0) snprintf(packer_bin, sizeof(packer_bin), "qwen4_packer");

    printf("[Pull] Packing GGUF shards for 4KB O_DIRECT NVMe streaming -> %s\n", model_dir);
    fflush(stdout);
    char *pargv[] = { packer_bin, shard1, shard2, (char *)model_dir, NULL };
    if (run_subproc(packer_bin, pargv) != 0) {
        fprintf(stderr, "FATAL: qwen4_packer failed.\n");
        return -1;
    }
    printf("[Pull] Done! Ready to run: %s --ctx 65536 --kv q8 --batch 1024 --mtp 1\n", prog_path);
    return 0;
}

int main(int argc, char **argv) {
    const char *variant_name  = "q3";
    const char *model_dir     = NULL;
    const char *gguf_dir      = NULL;
    bool        do_pull       = false;
    const char *system_prompt = "You are Qwen 4, a helpful, accurate, and concise assistant.";
    const char *single_prompt = NULL;
    const char *prompt_file   = NULL;
    bool        serve_http    = false;
    const char *http_host     = "0.0.0.0";
    int         http_port     = 8080;
    int   cache_mb      = 0;
    int   max_ctx       = 4096;
    int   prefill_batch = 512;
    int   max_tokens    = 1024;
    int   think_budget  = 0;
    int   mtp_draft_k    = 0;
    int   active_experts = 8;
    float exp_min_ratio  = 0.0f;
    bool  prefer_uring   = false;
    bool  use_slru       = true;
    bool  prewarm        = true;
    bool  use_graphs     = true;
    bool  stream_embd    = true;
    int   lookahead_mode = -1; /* -1 = auto (2 para Q3 / cache ajustada; 0 para ternary con >=40% en RAM) */
    int   lookahead_max  = 6;
    int   down_bits      = 4;
    uint16_t kv_type     = Q4_TYPE_Q8_0;
    Q4ThinkEffort think_effort = Q4_THINK_OFF;

    Q4SampleParams sp;
    sp.temperature    = 0.7f;
    sp.top_k          = 20;
    sp.top_p          = 0.95f;
    sp.repeat_penalty = 1.05f;
    sp.rng_state      = 42ULL;

    for (int i = 1; i < argc; i++) {
        if      (strcmp(argv[i], "--pull")          == 0) do_pull = true;
        else if (strcmp(argv[i], "--gguf-dir")      == 0 && i + 1 < argc) gguf_dir       = argv[++i];
        else if (strcmp(argv[i], "--variant")       == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if      (strcmp(v, "q3") == 0) variant_name = "q3";
            else if (strcmp(v, "ternary") == 0 || strcmp(v, "ternario") == 0 || strcmp(v, "t-qwen4") == 0) variant_name = "ternary";
            else { fprintf(stderr, "Invalid --variant: '%s' (use: q3 or ternary)\n", v); return 1; }
        }
        else if (strcmp(argv[i], "--model-dir")     == 0 && i + 1 < argc) model_dir      = argv[++i];
        else if (strcmp(argv[i], "--cache-mb")      == 0 && i + 1 < argc) cache_mb       = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cache-policy")  == 0 && i + 1 < argc) {
            const char *pol = argv[++i];
            if      (strcmp(pol, "slru") == 0) use_slru = true;
            else if (strcmp(pol, "lru")  == 0) use_slru = false;
            else { fprintf(stderr, "Invalid --cache-policy: '%s' (use: slru or lru)\n", pol); return 1; }
        }
        else if (strcmp(argv[i], "--no-prewarm")    == 0) prewarm = false;
        else if (strcmp(argv[i], "--no-graphs")     == 0) use_graphs = false;
        else if (strcmp(argv[i], "--no-stream-embd")== 0) stream_embd = false;
        else if (strcmp(argv[i], "--stream-embd")   == 0) stream_embd = true;
        else if (strcmp(argv[i], "--lookahead")     == 0 && i + 1 < argc) lookahead_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lookahead-max") == 0 && i + 1 < argc) lookahead_max  = atoi(argv[++i]);
        else if (strcmp(argv[i], "--down-bits")     == 0 && i + 1 < argc) down_bits      = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mtp")           == 0 && i + 1 < argc) mtp_draft_k    = atoi(argv[++i]);
        else if (strcmp(argv[i], "--experts")       == 0 && i + 1 < argc) active_experts = atoi(argv[++i]);
        else if (strcmp(argv[i], "--exp-min-ratio") == 0 && i + 1 < argc) exp_min_ratio  = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--batch")         == 0 && i + 1 < argc) prefill_batch  = atoi(argv[++i]);
        else if (strcmp(argv[i], "--kv")            == 0 && i + 1 < argc) {
            const char *kv = argv[++i];
            if      (strcmp(kv, "q8") == 0 || strcmp(kv, "q8_0") == 0 || strcmp(kv, "int8") == 0) kv_type = Q4_TYPE_Q8_0;
            else if (strcmp(kv, "fp16") == 0 || strcmp(kv, "f16") == 0) kv_type = Q4_TYPE_F16;
            else { fprintf(stderr, "Invalid --kv format: '%s' (use: q8 or fp16)\n", kv); return 1; }
        }
        else if (strcmp(argv[i], "--io")            == 0 && i + 1 < argc) prefer_uring   = (strcmp(argv[++i], "uring") == 0);
        else if (strcmp(argv[i], "--ctx")           == 0 && i + 1 < argc) max_ctx        = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-tokens")    == 0 && i + 1 < argc) max_tokens     = atoi(argv[++i]);
        else if (strcmp(argv[i], "--think-budget")  == 0 && i + 1 < argc) think_budget   = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp")          == 0 && i + 1 < argc) sp.temperature = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-k")         == 0 && i + 1 < argc) sp.top_k       = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-p")         == 0 && i + 1 < argc) sp.top_p       = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--rep-pen")       == 0 && i + 1 < argc) sp.repeat_penalty = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--seed")          == 0 && i + 1 < argc) sp.rng_state   = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--system")        == 0 && i + 1 < argc) system_prompt  = argv[++i];
        else if (strcmp(argv[i], "--prompt")        == 0 && i + 1 < argc) single_prompt  = argv[++i];
        else if (strcmp(argv[i], "--prompt-file")   == 0 && i + 1 < argc) prompt_file    = argv[++i];
        else if (strcmp(argv[i], "--serve")         == 0) serve_http = true;
        else if (strcmp(argv[i], "--host")          == 0 && i + 1 < argc) http_host      = argv[++i];
        else if (strcmp(argv[i], "--port")          == 0 && i + 1 < argc) { serve_http = true; http_port = atoi(argv[++i]); }
        else if (strcmp(argv[i], "--think")         == 0) {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                Q4ThinkEffort parsed;
                if (!q4_parse_think_effort(argv[i + 1], &parsed)) {
                    fprintf(stderr, "Invalid --think level: '%s' (use: off, low, high, xhigh)\n", argv[i + 1]);
                    return 1;
                }
                think_effort = parsed;
                i++;
            } else {
                think_effort = Q4_THINK_HIGH;
            }
        }
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { print_usage(argv[0]); return 0; }
        else { fprintf(stderr, "Unknown argument: %s\n", argv[i]); print_usage(argv[0]); return 1; }
    }

    const char *home_env = getenv("HOME");
    char default_model_dir[1024], default_gguf_dir[1024];
    if (!model_dir) {
        if (home_env && home_env[0]) {
            snprintf(default_model_dir, sizeof(default_model_dir), "%s/models/%s",
                     home_env, (strcmp(variant_name, "ternary") == 0) ? "qwen4_ternary" : "qwen4");
        } else {
            snprintf(default_model_dir, sizeof(default_model_dir), "./models/%s",
                     (strcmp(variant_name, "ternary") == 0) ? "qwen4_ternary" : "qwen4");
        }
        model_dir = default_model_dir;
    }
    if (!gguf_dir) {
        if (home_env && home_env[0]) snprintf(default_gguf_dir, sizeof(default_gguf_dir), "%s/Downloads", home_env);
        else                         snprintf(default_gguf_dir, sizeof(default_gguf_dir), "./gguf");
        gguf_dir = default_gguf_dir;
    }

    if (do_pull) {
        if (pull_and_pack_qwen4(argv[0], gguf_dir, model_dir) != 0) return 1;
        if (!serve_http && !single_prompt && !prompt_file) return 0;
    }

    char *file_prompt_buf = NULL;
    if (prompt_file) {
        file_prompt_buf = read_file_text(prompt_file);
        if (!file_prompt_buf) { fprintf(stderr, "Failed to read %s\n", prompt_file); return 1; }
        single_prompt = file_prompt_buf;
    }

    Q4Model model;
    if (q4_model_init(&model, model_dir, max_ctx, cache_mb, mtp_draft_k, prefill_batch,
                      active_experts, exp_min_ratio, prefer_uring, use_slru, prewarm, stream_embd, down_bits,
                      kv_type) != 0) {
        fprintf(stderr, "FATAL: Failed to initialize Qwen4 engine.\n");
        free(file_prompt_buf);
        return 1;
    }
    if (lookahead_mode < 0) {
        /* Auto-select: enable lookahead when NVMe-bound (Q3 or high ctx); skip when GPU-bound (ternary >=40% cached) */
        lookahead_mode = (model.weights.has_hadamard && model.nvme.n_main_slots >= 4000) ? 0 : 2;
    }
    if (lookahead_mode > 2) lookahead_mode = 2;
    if (lookahead_max < 1)  lookahead_max  = 1;
    if (lookahead_max > Q4_MAX_BATCH_EXPERTS) lookahead_max = Q4_MAX_BATCH_EXPERTS;
    model.lookahead_mode  = lookahead_mode;
    model.lookahead_max   = lookahead_max;
    model.use_cuda_graphs = use_graphs;

    if (serve_http) {
        Q4HttpConfig hcfg;
        hcfg.host                 = http_host;
        hcfg.port                 = http_port;
        hcfg.default_max_tokens   = max_tokens;
        hcfg.default_effort       = think_effort;
        hcfg.default_think_budget = think_budget;
        hcfg.default_sp           = sp;
        int rc = q4_http_serve(&model, &hcfg);
        free(file_prompt_buf);
        q4_model_free(&model);
        return rc == 0 ? 0 : 1;
    }

    size_t fmt_cap = (size_t)model.max_ctx * 8ULL + 4096ULL;
    char *formatted = (char *)malloc(fmt_cap);
    if (!formatted) { q4_model_free(&model); free(file_prompt_buf); return 1; }

    Q4Telemetry tel;

    if (single_prompt) {
        q4_format_chat_prompt(system_prompt, single_prompt, think_effort, true, formatted, fmt_cap);
        if (strlen(single_prompt) <= 220) {
            printf("\n>>> Prompt: %s\n>>> Qwen4: ", single_prompt);
        } else {
            printf("\n>>> Prompt: (%zu bytes from file/CLI)\n>>> Qwen4: ", strlen(single_prompt));
        }
        fflush(stdout);
        run_turn(&model, formatted, max_tokens, think_effort, think_budget, &sp, &tel);
        q4_print_telemetry(&model, &tel);
        free(formatted);
        free(file_prompt_buf);
        q4_model_free(&model);
        return 0;
    }

    /* Interactive Multi-Turn Console Chat */
    const char *model_tag = model.weights.has_hadamard ? "T-QWEN4-35B-A3B TERNARY (2.1 bpw)" : "QWEN4-35B-A3B (UD-Q3_K_XL)";
    printf("\n==========================================================================\n");
    printf("  %s — BARE-METAL ENGINE (Jetson Orin Nano sm_87)\n", model_tag);
    printf("  dir=%s | ctx=%d | kv=%s | batch=%d | MTP K=%d | think=%s | max_tokens=%d%s\n",
           model_dir, model.max_ctx, model.kv_type == Q4_TYPE_Q8_0 ? "q8" : "fp16",
           model.prefill_batch, model.mtp_draft_k,
           q4_think_effort_name(think_effort), max_tokens,
           max_tokens == 0 ? " (unlimited)" : "");
    printf("  Commands: /think [off|low|high|xhigh], /max <N|0>, /reset, /quit\n");
    printf("==========================================================================\n");

    char *line = (char *)malloc(65536);
    bool first_turn = true;
    Q4ThinkEffort last_sent_effort = think_effort;
    for (;;) {
        printf("\n[ctx %d/%d | think:%s] You > ", model.cur_pos, model.max_ctx, q4_think_effort_name(think_effort));
        fflush(stdout);
        if (!fgets(line, 65536, stdin)) break;
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;

        if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) break;
        if (strcmp(line, "/reset") == 0) {
            q4_model_reset_state(&model);
            first_turn = true;
            printf("[KV + DeltaNet + PLE + MTP state reset]\n");
            continue;
        }
        if (strcmp(line, "/think") == 0) {
            think_effort = (think_effort == Q4_THINK_OFF) ? Q4_THINK_HIGH : Q4_THINK_OFF;
            printf("[Qwen4 native reasoning: %s (use /think off|low|high|xhigh)]\n",
                   q4_think_effort_name(think_effort));
            continue;
        }
        if (strncmp(line, "/think ", 7) == 0) {
            Q4ThinkEffort parsed;
            if (q4_parse_think_effort(line + 7, &parsed)) {
                think_effort = parsed;
                printf("[Qwen4 native reasoning: %s]\n", q4_think_effort_name(think_effort));
            } else {
                printf("[Invalid level. Native Qwen4 values: off, low, high, xhigh]\n");
            }
            continue;
        }
        if (strncmp(line, "/max ", 5) == 0) {
            int nm = atoi(line + 5);
            if (nm < 0) nm = 0;
            max_tokens = nm;
            if (max_tokens == 0) printf("[max_tokens = unlimited (up to --ctx=%d)]\n", model.max_ctx);
            else                 printf("[max_tokens = %d]\n", max_tokens);
            continue;
        }

        if (first_turn) {
            q4_format_chat_prompt(system_prompt, line, think_effort, true, formatted, fmt_cap);
            last_sent_effort = think_effort;
            first_turn = false;
        } else {
            bool effort_changed = (think_effort != last_sent_effort);
            q4_format_chat_prompt(NULL, line, think_effort, effort_changed, formatted, fmt_cap);
            last_sent_effort = think_effort;
        }

        printf("\nQwen4 > ");
        fflush(stdout);
        run_turn(&model, formatted, max_tokens, think_effort, think_budget, &sp, &tel);
        q4_print_telemetry(&model, &tel);
    }

    free(line);
    free(formatted);
    q4_model_free(&model);
    return 0;
}
