/*
 * test_loader.c — Phase 1 Integrity, Zero-Copy O_DIRECT & Memory Footprint Verification
 */

#include "loader.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <cuda_runtime.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void print_rss(const char *tag) {
    FILE *fp = fopen("/proc/self/status", "r");
    if (!fp) return;
    char line[256];
    long rss_kb = 0, hwm_kb = 0;
    while (fgets(line, sizeof(line), fp)) {
        if (strncmp(line, "VmRSS:", 6) == 0) sscanf(line + 6, "%ld", &rss_kb);
        if (strncmp(line, "VmHWM:", 6) == 0) sscanf(line + 6, "%ld", &hwm_kb);
    }
    fclose(fp);
    printf("[MEM %s] VmRSS = %.2f MiB (%.3f GiB) | Peak VmHWM = %.2f MiB (%.3f GiB)\n",
           tag, rss_kb / 1024.0, rss_kb / (1024.0 * 1024.0),
           hwm_kb / 1024.0, hwm_kb / (1024.0 * 1024.0));
}

typedef struct {
    const Q4ModelWeights *w;
    void *h_buf;
    int tid;
    int ops;
    uint64_t bytes_read;
} BenchThread;

static void *expert_stream_worker(void *arg) {
    BenchThread *t = (BenchThread *)arg;
    uint64_t seed = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)(t->tid + 1) * 0xbf58476d1ce4e5b9ULL);
    t->bytes_read = 0;
    for (int i = 0; i < t->ops; i++) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        int l = (int)((seed >> 16) % Q4_N_LAYERS);
        int e = (int)((seed >> 24) % Q4_N_EXPERTS);
        if (q4_read_expert_direct(t->w, l, e, t->h_buf) != 0) {
            fprintf(stderr, "Worker %d read error L%d E%d\n", t->tid, l, e);
            break;
        }
        t->bytes_read += t->w->ehdr.layers[l].expert_stride_bytes;
    }
    return NULL;
}

int main(int argc, char **argv) {
    const char *home = getenv("HOME");
    char def_dir[2048];
    snprintf(def_dir, sizeof(def_dir), "%s/models/qwen4", (home && home[0]) ? home : ".");
    const char *model_dir = (argc >= 2) ? argv[1] : def_dir;
    Q4ModelWeights w;

    print_rss("before_load");
    if (q4_weights_load(&w, model_dir, false, false) != 0) {
        fprintf(stderr, "q4_weights_load FAILED\n");
        return 1;
    }
    print_rss("after_load");

    /* 1. Verify EVERY main fixed tensor checksum in GPU-mapped memory */
    double t0 = now_sec();
    int checked = 0, bad = 0;
    for (uint32_t i = 0; i < w.fhdr.n_fixed_tensors; i++) {
        const Q4TensorDesc *d = &w.dir[i];
        if (d->section != 0) continue;
        const uint8_t *p = (const uint8_t *)w.h_main_slab + d->slab_offset;
        uint64_t h = q4_fnv1a64(p, (size_t)d->nbytes);
        if (h != d->fnv1a_hash) {
            fprintf(stderr, "HASH MISMATCH fixed tensor %s: got 0x%016llx expected 0x%016llx\n",
                    d->name, (unsigned long long)h, (unsigned long long)d->fnv1a_hash);
            bad++;
        }
        checked++;
    }
    printf("[Verify Fixed] %d/%d main fixed tensors verified 100%% bit-exact in %.2fs (errors=%d)\n",
           checked - bad, checked, now_sec() - t0, bad);
    if (bad > 0) return 1;

    /* 2. Verify EVERY layer's expert 0 and expert 255 via O_DIRECT into ZERO-COPY GPU buffer! */
    void *h_exp = NULL, *d_exp = NULL;
    bool exp_reg = false;
    size_t max_exp_sz = 2ULL << 20;
    if (q4_alloc_zerocopy(max_exp_sz, &h_exp, &d_exp, &exp_reg) != 0) return 1;

    t0 = now_sec();
    int exp_ok = 0, exp_bad = 0;
    for (int l = 0; l < Q4_N_LAYERS_ALL; l++) {
        const Q4ExpertLayerDesc *ld = &w.ehdr.layers[l];
        if ((ld->layer_file_offset % Q4_PAGE_SIZE) != 0 || (ld->expert_stride_bytes % Q4_PAGE_SIZE) != 0) {
            fprintf(stderr, "L%d NOT 4KB aligned!\n", l);
            exp_bad++;
            continue;
        }
        int eids[2] = { 0, Q4_N_EXPERTS - 1 };
        uint64_t expected[2] = { ld->sample_hash_e0, ld->sample_hash_e255 };
        for (int k = 0; k < 2; k++) {
            if (q4_read_expert_direct(&w, l, eids[k], h_exp) != 0) {
                fprintf(stderr, "O_DIRECT read failed L%d E%d\n", l, eids[k]);
                exp_bad++;
                continue;
            }
            uint64_t h = q4_fnv1a64(h_exp, ld->expert_stride_bytes);
            if (h != expected[k]) {
                fprintf(stderr, "EXPERT HASH MISMATCH L%d E%d: got 0x%016llx exp 0x%016llx\n",
                        l, eids[k], (unsigned long long)h, (unsigned long long)expected[k]);
                exp_bad++;
            } else {
                exp_ok++;
            }
        }
    }
    printf("[Verify Experts O_DIRECT -> Zero-Copy] %d/82 experts across all 41 layers verified bit-exact (zero-copy=%s, %.2f ms)\n",
           exp_ok, exp_reg ? "cudaHostRegisterMapped" : "cudaHostAllocMapped", (now_sec() - t0) * 1000.0);
    q4_free_zerocopy(h_exp, exp_reg);
    if (exp_bad > 0) return 1;

    /* 3. Verify 16 PLE n-gram lookups IN-PLACE from Shard 2 via O_DIRECT */
    void *ple_scratch = NULL;
    if (posix_memalign(&ple_scratch, (size_t)Q4_PAGE_SIZE, (size_t)(2 * Q4_PAGE_SIZE)) != 0) return 1;
    t0 = now_sec();
    int ple_nonzero = 0;
    for (int h = 0; h < Q4_PLE_N_HEADS; h++) {
        uint64_t row = (uint64_t)w.fhdr.ple_head_offsets[h] + (uint64_t)(h * 1337 + 42);
        uint8_t row_bytes[Q4_PLE_ROW_BYTES];
        if (q4_read_ple_row_direct(&w, row, row_bytes, ple_scratch) != 0) {
            fprintf(stderr, "PLE O_DIRECT read failed head %d row %llu\n", h, (unsigned long long)row);
            return 1;
        }
        uint64_t sum = 0;
        for (int b = 0; b < Q4_PLE_ROW_BYTES; b++) sum += row_bytes[b];
        if (sum > 0) ple_nonzero++;
    }
    double ple_ms = (now_sec() - t0) * 1000.0;
    printf("[Verify PLE In-Place O_DIRECT] 16/16 n-gram rows read OK (non-zero=%d/16) in %.3f ms (QD=1)\n",
           ple_nonzero, ple_ms);
    free(ple_scratch);

    /* 4. Benchmark QD=8 parallel O_DIRECT expert streaming directly into zero-copy GPU ring buffers */
    const int nthreads = 8;
    const int ops_per_thread = 40; /* 320 experts = 1 full token worth of 40 layers x 8 experts! */
    pthread_t th[8];
    BenchThread bt[8];
    void *ring_h = NULL, *ring_d = NULL;
    bool ring_reg = false;
    if (q4_alloc_zerocopy(nthreads * max_exp_sz, &ring_h, &ring_d, &ring_reg) != 0) return 1;

    t0 = now_sec();
    for (int i = 0; i < nthreads; i++) {
        bt[i].w = &w;
        bt[i].h_buf = (uint8_t *)ring_h + (size_t)i * max_exp_sz;
        bt[i].tid = i;
        bt[i].ops = ops_per_thread;
        pthread_create(&th[i], NULL, expert_stream_worker, &bt[i]);
    }
    uint64_t total_bytes = 0;
    for (int i = 0; i < nthreads; i++) {
        pthread_join(th[i], NULL);
        total_bytes += bt[i].bytes_read;
    }
    double stream_dt = now_sec() - t0;
    printf("[Bench QD=8 Zero-Copy Expert Stream] 320 random experts (1 full token, 0%% cache = %.1f MiB) in %.1f ms -> %.1f MB/s (%.3f ms/expert)\n",
           total_bytes / (1024.0 * 1024.0), stream_dt * 1000.0,
           (double)total_bytes / stream_dt / 1e6, (stream_dt * 1000.0) / 320.0);
    q4_free_zerocopy(ring_h, ring_reg);

    print_rss("steady_state");
    q4_weights_free(&w);
    printf("[PHASE 1 VALIDATION PASSED]\n");
    return 0;
}
