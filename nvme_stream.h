#ifndef QWEN4_NVME_STREAM_H
#define QWEN4_NVME_STREAM_H

#include "loader.h"
#include <pthread.h>
#include <cuda_runtime.h>

#define Q4_NVME_PINNED_THREADS 6        /* 1 pinned thread per Cortex-A78AE core -> QD=1 per NVMe HW queue */
#define Q4_MIN_RING_SLOTS      32       /* Minimum zero-copy slots even if cache_mb=0 */
#define Q4_MTP_DEDICATED_SLOTS 32       /* Dedicated blk.40 slots when blk.40 experts > main slot size */
#define Q4_TOTAL_EXPERTS_ALL   (Q4_N_LAYERS_ALL * Q4_N_EXPERTS) /* 41 * 256 = 10,496 */
#define Q4_MAX_BATCH_EXPERTS   24       /* Up to 24 unique experts for B=3 MTP & prefill waves */
#define Q4_NVME_STRIPE_BYTES   (128U * 1024U) /* Exact match to nvme0n1 max_sectors_kb = 128 KiB! */
#define Q4_DOWN_PACK_STRIPE    (108U * 1024U) /* 27*4KB = 768 exact Q4_K blocks (<= 128 KiB!) */
#define Q4_MAX_STRIPE_JOBS     768      /* Covers up to 24 blk.40 Q8_0 experts (24 * 26 = 624 <= 768) */
#define Q4_MAX_PLE_BATCH       1024     /* Up to 1024 tokens in Batched Prefill (allocated dynamically) */
#define Q4_STREAM_RING_MAX     32       /* Concurrent slots in zero-bubble prefill NVMe ring */
#define Q4_STRIPE_RING_SIZE    1024     /* Power-of-2 circular stripe ring (32 * 26 = 832 < 1024) */
#define Q4_DONE_RING_SIZE      64       /* Power-of-2 circular completion ring */
#define Q4_FREQ_DECAY_INTERVAL 262144U  /* Halve live frequencies every ~800 tokens for topic adaptation */
#define Q4_PROFILE_MAGIC       0x50583451U /* "Q4XP" */
#define Q4_PROFILE_VERSION     1U

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_experts_total;
    uint32_t reserved;
    uint64_t total_samples;
    uint64_t counts[Q4_TOTAL_EXPERTS_ALL];
} Q4ExpertProfileFile;

typedef enum {
    Q4_IO_BACKEND_PINNED_128K  = 0, /* 6 CPU-pinned threads, 128 KiB stripes (0 stalls, 2.8-3.45 GB/s!) */
    Q4_IO_BACKEND_URING_IOPOLL = 1, /* Raw Linux io_uring IORING_SETUP_IOPOLL, 128 KiB parallel SQEs */
    Q4_IO_BACKEND_URING_IRQ    = 2, /* Raw Linux io_uring IRQ mode, 128 KiB parallel SQEs */
} Q4IoBackend;

typedef struct {
    int32_t     key;           /* layer * 256 + expert_id, or -1 if unused */
    int32_t     lru_prev;
    int32_t     lru_next;
    int32_t     pin_count;     /* >0 while selected/in-flight for current layer */
    uint8_t     seg;           /* 0=cls0 prob, 1=cls0 prot, 2=MTP, 3=cls1 prob, 4=cls1 prot */
    uint8_t     cls;           /* 0=small main, 1=large main, 2=dedicated MTP */
    void       *h_ptr;         /* 4KB-aligned host pointer (O_DIRECT DMA target) */
    void       *d_ptr;         /* Zero-copy GPU device pointer (sm_87 87 GB/s) */
    cudaEvent_t gpu_done_evt;  /* Recorded after GPU finishes reading this slot */
    bool        evt_pending;   /* True if gpu_done_evt was recorded and not yet synced */
    bool        io_pending;    /* True while background lookahead DMA is filling this slot */
    uint8_t     pf_state;      /* 0=normal, 1=prefetched_unused, 2=prefetched_used */
} Q4CacheSlot;

typedef struct {
    int      layer;
    int      expert_id;
    int      slot_idx;
    int      batch_idx;        /* 0..n_unique-1 */
} Q4MissReq;

typedef struct {
    uint64_t off;
    uint8_t *dst;
    uint32_t len;
    int      req_idx;          /* 0..miss_req_count-1 */
    uint8_t  pack_down_bits;   /* 0=direct zero-copy DMA, 3=Q4_K->Q4_K_P3, 2=Q4_K->Q4_K_P2 */
} Q4StripeJob;

typedef struct {
    int      slot_idx[Q4_MAX_BATCH_EXPERTS];
    int      expert_id[Q4_MAX_BATCH_EXPERTS];
    bool     is_hit[Q4_MAX_BATCH_EXPERTS];
    int      n_total;
    int      n_hits;
    int      n_misses;
} Q4LayerFetchPlan;

typedef struct Q4NvmeStream Q4NvmeStream;

typedef struct {
    Q4NvmeStream *ns;
    int           worker_id;
} Q4WorkerArg;

struct Q4NvmeStream {
    const Q4ModelWeights *weights;
    Q4IoBackend           backend;

    /* Raw Linux io_uring state (0 external dependencies!) */
    int                   ring_fd;
    void                 *sq_ptr;
    void                 *cq_ptr;
    void                 *sqes_ptr;
    size_t                sq_mmap_sz;
    size_t                cq_mmap_sz;
    size_t                sqes_mmap_sz;
    uint32_t             *sq_tail;
    uint32_t             *sq_mask;
    uint32_t             *sq_array;
    uint32_t             *cq_head;
    uint32_t             *cq_tail;
    uint32_t             *cq_mask;
    void                 *cqes_ptr;
    uint32_t              ring_entries;

    /* Unified zero-copy slab for 1- or 2-Class Exact-Size Main Cache + optional dedicated MTP pool */
    void         *h_pool;
    void         *d_pool;
    size_t        pool_bytes;
    bool          pool_registered;
    uint32_t      main_slot_bytes;  /* max class slot bytes (compat) */
    int           n_main_slots;
    int           n_cls_main;       /* 1 or 2 exact size classes for L0..L39 */
    uint32_t      cls_slot_bytes[2];
    int           cls_n_slots[2];
    int           cls_slot_base[2];
    int           down_bits;        /* 4=lossless Q4_K, 3=Q4_K_P3 (3.5bpw), 2=Q4_K_P2 (2.5bpw) */
    uint8_t       exp_class[Q4_TOTAL_EXPERTS_ALL];
    uint32_t      exp_cache_bytes[Q4_TOTAL_EXPERTS_ALL];
    uint16_t      exp_cache_down_type[Q4_TOTAL_EXPERTS_ALL];
    void         *down_bounce_pool; /* 6 * 112 KiB 4KB-aligned scratch for on-the-fly Q4_K plane packing */

    void         *h_mtp_pool;
    void         *d_mtp_pool;
    size_t        mtp_pool_bytes;
    bool          mtp_pool_registered;
    uint32_t      mtp_slot_bytes;
    int           n_mtp_slots;      /* 0 if unified with main pool, else Q4_MTP_DEDICATED_SLOTS */

    int           n_slots;          /* n_main_slots + n_mtp_slots */
    Q4CacheSlot  *slots;

    /* O(1) lookup: key = layer * 256 + expert_id -> slot index or -1 */
    int32_t       key_to_slot[Q4_TOTAL_EXPERTS_ALL];

    /* 5-Segment lists: 0/1 = cls0 prob/prot, 2 = MTP, 3/4 = cls1 prob/prot */
    bool          use_slru;
    int32_t       seg_head[5];
    int32_t       seg_tail[5];
    int32_t       seg_count[5];
    int32_t       cls_prot_max[2];
    int32_t       prot_max;         /* sum of cls_prot_max[0..n_cls_main-1] */
    uint32_t      freq[Q4_TOTAL_EXPERTS_ALL];
    uint32_t      access_since_decay;

    /* Persistent expert-profile.bin state (auto-loaded for pre-warm, auto-saved on exit) */
    char          profile_path[512];
    uint64_t      lifetime_counts[Q4_TOTAL_EXPERTS_ALL];
    uint64_t      lifetime_samples;
    uint64_t      session_accesses;
    int           prewarmed_slots;
    double        prewarm_sec;

    /* Zero-copy PLE raw buffer (2 slots of 4KB for B=1 or B=2 MTP tokens!) */
    void         *h_ple_raw;
    void         *d_ple_raw;
    bool          ple_registered;
    void         *ple_bounce_pages; /* 32 * 8KB aligned scratch for 16..32 parallel PLE O_DIRECT reads */

    /* Async I/O thread(s) */
    pthread_t       io_thread;                         /* Dedicated io_uring thread */
    pthread_t       pinned_th[Q4_NVME_PINNED_THREADS]; /* 6 CPU-pinned O_DIRECT threads */
    Q4WorkerArg     worker_args[Q4_NVME_PINNED_THREADS];
    int             n_pinned_threads;
    pthread_mutex_t mu;
    pthread_cond_t  cv_job;
    pthread_cond_t  cv_done;
    bool            shutdown;

    /* Active expert miss batch */
    Q4MissReq       miss_reqs[Q4_MAX_BATCH_EXPERTS];
    int             miss_req_count;
    bool            miss_batch_submitted;

    /* Lock-free 128KiB stripe dispatch for CPU-pinned backend */
    Q4StripeJob     stripe_jobs[Q4_MAX_STRIPE_JOBS];
    int             stripe_total;
    int             stripe_next;
    int             stripe_inflight;
    int             stripe_rem[Q4_MAX_BATCH_EXPERTS];
    uint64_t        batch_bytes;
    double          batch_t0;
    uint64_t        job_epoch;

    /* Lock-free parallel PLE dispatch (up to 64 tokens = 1024 rows) */
    int             ple_total_rows;
    int             ple_next_row;
    int             ple_rem_rows;
    double          ple_t0;

    int             done_idx[32];
    int             done_head;
    int             done_tail;
    int             done_count;
    int             pending_misses;

    /* Background Inter-Layer Router Lookahead Prefetch (lower priority than foreground misses!) */
    Q4MissReq       pf_reqs[Q4_MAX_BATCH_EXPERTS];
    int             pf_req_count;
    int             pf_layer;
    Q4StripeJob     pf_stripe_jobs[Q4_MAX_STRIPE_JOBS];
    int             pf_stripe_total;
    int             pf_stripe_next;
    int             pf_stripe_inflight;
    int             pf_stripe_rem[Q4_MAX_BATCH_EXPERTS];
    int             pf_batch_map[Q4_MAX_BATCH_EXPERTS]; /* -1=bg, >=0=joined by foreground batch_idx */
    bool            pf_cancelled[Q4_MAX_BATCH_EXPERTS];
    bool            pf_done[Q4_MAX_BATCH_EXPERTS];
    bool            pf_reaped[Q4_MAX_BATCH_EXPERTS];
    bool            pf_has_promoted;

    /* Async PLE prefetch request (up to ple_max_tokens = max_batch) */
    bool            ple_req_pending;
    bool            ple_inflight;
    int             ple_n_tokens;
    int             ple_max_tokens;
    uint64_t       *ple_rows;

    /* Continuous zero-bubble prefill NVMe ring (Probation-tail only, 0 Protected pollution!) */
    bool            stream_active;
    int             stream_layer;
    int             stream_ring_cap;
    int             stream_slots[Q4_STREAM_RING_MAX];
    int             stream_exp_id[Q4_STREAM_RING_MAX];
    int             stream_stripe_rem[Q4_STREAM_RING_MAX];
    Q4StripeJob     stream_jobs[Q4_STRIPE_RING_SIZE];
    uint32_t        stream_job_head;
    uint32_t        stream_job_tail;
    int             stream_done_ring[Q4_DONE_RING_SIZE];
    uint32_t        stream_done_head;
    uint32_t        stream_done_tail;
    int             stream_inflight_exps;
    double          stream_t0;
    uint64_t        stream_bytes;

    /* Telemetry counters */
    uint64_t        stat_hits;
    uint64_t        stat_misses;
    uint64_t        stat_bytes_read;
    double          stat_io_time_sum_s;
    double          stat_wait_time_s;
    double          stat_max_batch_ms;
    uint64_t        stat_ple_batches;
    double          stat_ple_time_sum_s;
    uint64_t        stat_pf_issued;
    uint64_t        stat_pf_used;
    uint64_t        stat_pf_ready_hits;
    uint64_t        stat_pf_joined;
    uint64_t        stat_pf_cancelled;
};

/* prefer_uring=false selects the stall-free 6-CPU-pinned 128KiB striping backend (recommended on L4T 6.8).
 * prefer_uring=true probes io_uring(IOPOLL)->io_uring(IRQ) with automatic safe fallback to pinned 128KiB. */
int         q4_nvme_init(Q4NvmeStream *ns, const Q4ModelWeights *w, int cache_mb,
                         bool prefer_uring, int down_bits, int max_ple_tokens);
/* Configure cache policy (SLRU+LFU vs pure LRU), load expert-profile.bin, and optionally pre-warm from NVMe */
void        q4_nvme_attach_profile(Q4NvmeStream *ns, const char *profile_path,
                                   bool use_slru, bool prewarm, bool include_mtp);
void        q4_nvme_save_profile(Q4NvmeStream *ns);
void        q4_nvme_free(Q4NvmeStream *ns);
void        q4_nvme_reset_stats(Q4NvmeStream *ns);
const char *q4_nvme_backend_name(Q4IoBackend b);

/* Async PLE prefetch for 1 token (16 rows) or 2 tokens (32 rows, stored at d_ple_raw + 0 / + 2048 B) */
void q4_nvme_prefetch_ple_async(Q4NvmeStream *ns, const uint64_t *ple_rows, int n_tokens);
void q4_nvme_wait_ple(Q4NvmeStream *ns);

/* O(1) cache hit probe & pin (for batched prefill hit/miss separation); returns slot_idx or -1 */
int  q4_nvme_try_pin_hit(Q4NvmeStream *ns, int layer, int expert_id);

/* Resolve 1..24 unique expert IDs for layer (0..40) against LRU cache & launch 128KiB-striped DMA */
void q4_nvme_begin_layer_experts_n(Q4NvmeStream *ns, int layer, const int32_t *exp_ids, int n_exp,
                                   Q4LayerFetchPlan *out_plan);

/* Convenience wrapper for B=1 (8 experts) */
static inline void q4_nvme_begin_layer_experts(Q4NvmeStream *ns, int layer, const int32_t top8_ids[8],
                                               Q4LayerFetchPlan *out_plan) {
    q4_nvme_begin_layer_experts_n(ns, layer, top8_ids, Q4_N_EXPERTS_USED, out_plan);
}

/* Wait for next completed miss (returns index in 0..n_total-1, or -1 when all done) */
int  q4_nvme_wait_next_miss(Q4NvmeStream *ns);

/* Record GPU completion event on slot and unpin */
void q4_nvme_release_slot(Q4NvmeStream *ns, int slot_idx, cudaStream_t stream);

/* Non-blocking inter-layer lookahead prefetch (probation-only, strictly lossless, 0 cache pollution) */
int  q4_nvme_prefetch_layer_n(Q4NvmeStream *ns, int next_layer, const int32_t *cand_ids,
                              int n_cand, int max_pf);
void q4_nvme_cancel_prefetch(Q4NvmeStream *ns);
/* Wait & reap matching cross-layer prefill prefetch into cache (or cancel if different layer) */
int  q4_nvme_finish_prefetch_for_layer(Q4NvmeStream *ns, int layer);

/* Zero-bubble continuous sliding-window NVMe ring for large prefill (B <= 1024) */
int  q4_nvme_prefill_ring_begin(Q4NvmeStream *ns, int layer, int max_ring_slots);
void q4_nvme_prefill_ring_push(Q4NvmeStream *ns, int ring_idx, int expert_id);
int  q4_nvme_prefill_ring_wait(Q4NvmeStream *ns, int *out_slot_idx, int *out_expert_id);
void q4_nvme_prefill_ring_end(Q4NvmeStream *ns, cudaStream_t stream);

#endif /* QWEN4_NVME_STREAM_H */
