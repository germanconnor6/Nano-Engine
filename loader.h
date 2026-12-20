#ifndef QWEN4_LOADER_H
#define QWEN4_LOADER_H

#include "qwen4_config.h"

typedef struct {
    void    *ptr;       /* GPU-accessible device pointer (zero-copy or device) */
    void    *h_ptr;     /* Host pointer (non-NULL if zero-copy mapped) */
    uint64_t nbytes;
    uint16_t type;      /* enum Q4GgmlType */
    uint16_t n_dims;
    uint64_t dims[4];
} Q4Weight;

typedef struct {
    bool is_recurrent;
    bool has_ple;

    /* Hyper-Connections */
    Q4Weight hc_attn_norm;
    Q4Weight hc_attn_down_inject;
    Q4Weight hc_attn_up;
    Q4Weight hc_ffn_norm;
    Q4Weight hc_ffn_down_inject;
    Q4Weight hc_ffn_up;

    /* MoE Router & Shared Expert */
    Q4Weight ffn_gate_inp;
    Q4Weight ffn_gate_inp_shexp;
    Q4Weight ffn_gate_shexp;
    Q4Weight ffn_up_shexp;
    Q4Weight ffn_down_shexp;

    /* Gated DeltaNet / SSM (30 recurrent layers) */
    Q4Weight attn_qkv_gate;
    Q4Weight ssm_beta_alpha;
    Q4Weight ssm_conv1d;
    Q4Weight ssm_a;
    Q4Weight ssm_dt_bias;
    Q4Weight ssm_norm;
    Q4Weight ssm_out;

    /* Full Attention + QSA Indexer (10 full-attn layers + L40 MTP) */
    Q4Weight attn_q;
    Q4Weight attn_k;
    Q4Weight attn_v;
    Q4Weight attn_q_norm;
    Q4Weight attn_k_norm;
    Q4Weight attn_output;
    Q4Weight idx_q_proj;
    Q4Weight idx_k_proj;
    Q4Weight idx_q_norm;
    Q4Weight idx_k_norm;

    /* PLE Module (Layer 1 only) */
    Q4Weight ple_key;
    Q4Weight ple_value;
    Q4Weight ple_conv1d;
    Q4Weight ple_norm_conv;
    Q4Weight ple_norm_key;
    Q4Weight ple_norm_query;

    /* NextN MTP (Layer 40 only) */
    Q4Weight nextn_eh_proj;
    Q4Weight nextn_enorm;
    Q4Weight nextn_hnorm;
    Q4Weight nextn_hc_head_norm;
    Q4Weight nextn_hc_head_down;
    Q4Weight nextn_hc_head_up;
} Q4LayerWeights;

typedef struct {
    Q4FixedHeader   fhdr;
    Q4ExpertsHeader ehdr;

    Q4TensorDesc   *dir;           /* Directory of fixed tensors */
    void           *tok_blob;      /* Raw tokenizer blob in CPU RAM */

    /* Fixed weight slabs in unified GPU-mapped memory (zero-copy) */
    void           *h_main_slab;
    void           *d_main_slab;
    uint64_t        main_slab_bytes;
    bool            main_slab_registered; /* true if posix_memalign+cudaHostRegister */

    void           *h_mtp_slab;
    void           *d_mtp_slab;
    uint64_t        mtp_slab_bytes;
    bool            mtp_slab_registered;
    bool            mtp_loaded;

    bool            stream_token_embd;

    /* Direct global weights */
    Q4Weight        token_embd;
    Q4Weight        output;
    Q4Weight        output_hi;
    Q4Weight        output_lo;
    Q4Weight        output_fwd_perm;
    Q4Weight        hdmd_signs;
    Q4Weight        output_hc_norm;
    Q4Weight        output_hc_down;
    Q4Weight        output_hc_up;

    /* Derived T-Qwen4 flags & Hadamard sign pointers inside GPU main slab */
    bool            has_hadamard;
    bool            has_split_output;
    const float    *d_hdmd_256;
    const float    *d_hdmd_512;
    const float    *d_hdmd_2048;
    const float    *d_hdmd_4096;

    /* Per-expert unified lookup table (41 * 256 = 10,496 entries, 328 KiB) */
    Q4ExpertRec    *exp_recs;
    uint32_t        max_main_exp_bytes;
    uint32_t        max_mtp_exp_bytes;

    /* Direct per-layer fixed weights */
    Q4LayerWeights  layers[Q4_N_LAYERS_ALL];

    /* O_DIRECT file descriptors for NVMe streaming */
    int             fd_experts;
    int             fd_ple;
    int             fd_fixed;      /* kept open if stream_token_embd=true */
} Q4ModelWeights;

/* Allocate zero-copy page-aligned memory that supports BOTH O_DIRECT NVMe DMA and GPU sm_87 access */
int  q4_alloc_zerocopy(size_t bytes, void **out_hptr, void **out_dptr, bool *out_registered);
void q4_free_zerocopy(void *hptr, bool registered);

/* Load fixed weights from qwen4_fixed.bin + open O_DIRECT handles for qwen4_experts.bin & Shard 2 PLE */
int  q4_weights_load(Q4ModelWeights *w, const char *model_dir, bool load_mtp, bool stream_token_embd);
void q4_weights_free(Q4ModelWeights *w);

/* Read one expert [gate|up|down] directly via O_DIRECT into a 4KB-aligned buffer */
int  q4_read_expert_direct(const Q4ModelWeights *w, int layer, int expert_id, void *aligned_dst);

/* Read one PLE n-gram row (72 B IQ4_NL) directly via O_DIRECT from Shard 2 using an 8KB aligned scratch */
int  q4_read_ple_row_direct(const Q4ModelWeights *w, uint64_t row_idx, uint8_t dst_72b[Q4_PLE_ROW_BYTES], void *aligned_8k_scratch);

/* Read one token_embd row directly via O_DIRECT from qwen4_fixed.bin using an 8KB aligned scratch */
int  q4_read_embd_row_direct(const Q4ModelWeights *w, int32_t token_id, void *dst_row,
                             uint32_t row_bytes, void *aligned_8k_scratch);

#endif /* QWEN4_LOADER_H */
