/*
 * loader.c — Bare-Metal Weight Loader & Zero-Copy NVMe O_DIRECT Interface for Qwen4-35B-A3B
 */

#include "loader.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <cuda_runtime.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int pread_all(int fd, void *buf, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t rem = n;
    while (rem > 0) {
        size_t chunk = rem > (64ULL << 20) ? (64ULL << 20) : rem;
        ssize_t r = pread(fd, p, chunk, (off_t)off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (r == 0) return -EIO;
        p   += r;
        off += (uint64_t)r;
        rem -= (size_t)r;
    }
    return 0;
}

int q4_alloc_zerocopy(size_t bytes, void **out_hptr, void **out_dptr, bool *out_registered) {
    size_t aligned = (size_t)q4_align_up((uint64_t)bytes, Q4_PAGE_SIZE);
    void *hptr = NULL;
    void *dptr = NULL;

    /* Prefer posix_memalign(4096) + cudaHostRegisterMapped so Linux O_DIRECT DMA
     * can write directly into the exact same physical pages that sm_87 reads at 87 GB/s! */
    if (posix_memalign(&hptr, (size_t)Q4_PAGE_SIZE, aligned) == 0) {
        /* Touch pages before registration to avoid minor faults during DMA */
        memset(hptr, 0, aligned);
        cudaError_t err = cudaHostRegister(hptr, aligned, cudaHostRegisterMapped);
        if (err == cudaSuccess) {
            err = cudaHostGetDevicePointer(&dptr, hptr, 0);
            if (err == cudaSuccess) {
                *out_hptr = hptr;
                *out_dptr = dptr;
                if (out_registered) *out_registered = true;
                return 0;
            }
            cudaHostUnregister(hptr);
        }
        free(hptr);
    }

    /* Fallback: cudaHostAllocMapped */
    cudaError_t err = cudaHostAlloc(&hptr, aligned, cudaHostAllocMapped);
    if (err != cudaSuccess) {
        fprintf(stderr, "q4_alloc_zerocopy(%zu) failed: %s\n", aligned, cudaGetErrorString(err));
        return -ENOMEM;
    }
    err = cudaHostGetDevicePointer(&dptr, hptr, 0);
    if (err != cudaSuccess) {
        cudaFreeHost(hptr);
        return -ENOMEM;
    }
    *out_hptr = hptr;
    *out_dptr = dptr;
    if (out_registered) *out_registered = false;
    return 0;
}

void q4_free_zerocopy(void *hptr, bool registered) {
    if (!hptr) return;
    if (registered) {
        cudaHostUnregister(hptr);
        free(hptr);
    } else {
        cudaFreeHost(hptr);
    }
}

static void bind_weight(Q4Weight *dst, const Q4TensorDesc *d, void *h_base, void *d_base) {
    dst->h_ptr  = h_base ? ((uint8_t *)h_base + d->slab_offset) : NULL;
    dst->ptr    = d_base ? ((uint8_t *)d_base + d->slab_offset) : NULL;
    dst->nbytes = d->nbytes;
    dst->type   = d->ggml_type;
    dst->n_dims = (uint16_t)d->n_dims;
    memcpy(dst->dims, d->dims, sizeof(dst->dims));
}

static void assign_tensor_slot(Q4ModelWeights *w, const Q4TensorDesc *d, void *h_base, void *d_base) {
    if (d->layer == -1) {
        switch (d->slot) {
            case Q4_SLOT_TOKEN_EMBD:      bind_weight(&w->token_embd,      d, h_base, d_base); break;
            case Q4_SLOT_OUTPUT:          bind_weight(&w->output,          d, h_base, d_base); break;
            case Q4_SLOT_OUTPUT_HI:       bind_weight(&w->output_hi,       d, h_base, d_base); break;
            case Q4_SLOT_OUTPUT_LO:       bind_weight(&w->output_lo,       d, h_base, d_base); break;
            case Q4_SLOT_OUTPUT_FWD_PERM: bind_weight(&w->output_fwd_perm, d, h_base, d_base); break;
            case Q4_SLOT_HDMD_SIGNS:      bind_weight(&w->hdmd_signs,      d, h_base, d_base); break;
            case Q4_SLOT_OUTPUT_HC_NORM:  bind_weight(&w->output_hc_norm,  d, h_base, d_base); break;
            case Q4_SLOT_OUTPUT_HC_DOWN:  bind_weight(&w->output_hc_down,  d, h_base, d_base); break;
            case Q4_SLOT_OUTPUT_HC_UP:    bind_weight(&w->output_hc_up,    d, h_base, d_base); break;
            default: break;
        }
        return;
    }
    if (d->layer < 0 || d->layer >= Q4_N_LAYERS_ALL) return;
    Q4LayerWeights *L = &w->layers[d->layer];
    switch (d->slot) {
        case Q4_SLOT_HC_ATTN_NORM:        bind_weight(&L->hc_attn_norm,        d, h_base, d_base); break;
        case Q4_SLOT_HC_ATTN_DOWN_INJECT: bind_weight(&L->hc_attn_down_inject, d, h_base, d_base); break;
        case Q4_SLOT_HC_ATTN_UP:          bind_weight(&L->hc_attn_up,          d, h_base, d_base); break;
        case Q4_SLOT_HC_FFN_NORM:         bind_weight(&L->hc_ffn_norm,         d, h_base, d_base); break;
        case Q4_SLOT_HC_FFN_DOWN_INJECT:  bind_weight(&L->hc_ffn_down_inject,  d, h_base, d_base); break;
        case Q4_SLOT_HC_FFN_UP:           bind_weight(&L->hc_ffn_up,           d, h_base, d_base); break;
        case Q4_SLOT_FFN_GATE_INP:        bind_weight(&L->ffn_gate_inp,        d, h_base, d_base); break;
        case Q4_SLOT_FFN_GATE_INP_SHEXP:  bind_weight(&L->ffn_gate_inp_shexp,  d, h_base, d_base); break;
        case Q4_SLOT_FFN_GATE_SHEXP:      bind_weight(&L->ffn_gate_shexp,      d, h_base, d_base); break;
        case Q4_SLOT_FFN_UP_SHEXP:        bind_weight(&L->ffn_up_shexp,        d, h_base, d_base); break;
        case Q4_SLOT_FFN_DOWN_SHEXP:      bind_weight(&L->ffn_down_shexp,      d, h_base, d_base); break;
        case Q4_SLOT_ATTN_QKV_GATE:       bind_weight(&L->attn_qkv_gate,       d, h_base, d_base); break;
        case Q4_SLOT_SSM_BETA_ALPHA:      bind_weight(&L->ssm_beta_alpha,      d, h_base, d_base); break;
        case Q4_SLOT_SSM_CONV1D:          bind_weight(&L->ssm_conv1d,          d, h_base, d_base); break;
        case Q4_SLOT_SSM_A:               bind_weight(&L->ssm_a,               d, h_base, d_base); break;
        case Q4_SLOT_SSM_DT_BIAS:         bind_weight(&L->ssm_dt_bias,         d, h_base, d_base); break;
        case Q4_SLOT_SSM_NORM:            bind_weight(&L->ssm_norm,            d, h_base, d_base); break;
        case Q4_SLOT_SSM_OUT:             bind_weight(&L->ssm_out,             d, h_base, d_base); break;
        case Q4_SLOT_ATTN_Q:              bind_weight(&L->attn_q,              d, h_base, d_base); break;
        case Q4_SLOT_ATTN_K:              bind_weight(&L->attn_k,              d, h_base, d_base); break;
        case Q4_SLOT_ATTN_V:              bind_weight(&L->attn_v,              d, h_base, d_base); break;
        case Q4_SLOT_ATTN_Q_NORM:         bind_weight(&L->attn_q_norm,         d, h_base, d_base); break;
        case Q4_SLOT_ATTN_K_NORM:         bind_weight(&L->attn_k_norm,         d, h_base, d_base); break;
        case Q4_SLOT_ATTN_OUTPUT:         bind_weight(&L->attn_output,         d, h_base, d_base); break;
        case Q4_SLOT_IDX_Q_PROJ:          bind_weight(&L->idx_q_proj,          d, h_base, d_base); break;
        case Q4_SLOT_IDX_K_PROJ:          bind_weight(&L->idx_k_proj,          d, h_base, d_base); break;
        case Q4_SLOT_IDX_Q_NORM:          bind_weight(&L->idx_q_norm,          d, h_base, d_base); break;
        case Q4_SLOT_IDX_K_NORM:          bind_weight(&L->idx_k_norm,          d, h_base, d_base); break;
        case Q4_SLOT_PLE_KEY:             bind_weight(&L->ple_key,             d, h_base, d_base); break;
        case Q4_SLOT_PLE_VALUE:           bind_weight(&L->ple_value,           d, h_base, d_base); break;
        case Q4_SLOT_PLE_CONV1D:          bind_weight(&L->ple_conv1d,          d, h_base, d_base); break;
        case Q4_SLOT_PLE_NORM_CONV:       bind_weight(&L->ple_norm_conv,       d, h_base, d_base); break;
        case Q4_SLOT_PLE_NORM_KEY:        bind_weight(&L->ple_norm_key,        d, h_base, d_base); break;
        case Q4_SLOT_PLE_NORM_QUERY:      bind_weight(&L->ple_norm_query,      d, h_base, d_base); break;
        case Q4_SLOT_NEXTN_EH_PROJ:       bind_weight(&L->nextn_eh_proj,       d, h_base, d_base); break;
        case Q4_SLOT_NEXTN_ENORM:         bind_weight(&L->nextn_enorm,         d, h_base, d_base); break;
        case Q4_SLOT_NEXTN_HNORM:         bind_weight(&L->nextn_hnorm,         d, h_base, d_base); break;
        case Q4_SLOT_NEXTN_HC_HEAD_NORM:  bind_weight(&L->nextn_hc_head_norm,  d, h_base, d_base); break;
        case Q4_SLOT_NEXTN_HC_HEAD_DOWN:  bind_weight(&L->nextn_hc_head_down,  d, h_base, d_base); break;
        case Q4_SLOT_NEXTN_HC_HEAD_UP:    bind_weight(&L->nextn_hc_head_up,    d, h_base, d_base); break;
        default: break;
    }
}

int q4_weights_load(Q4ModelWeights *w, const char *model_dir, bool load_mtp, bool stream_token_embd) {
    memset(w, 0, sizeof(*w));
    w->fd_experts = -1;
    w->fd_ple     = -1;
    w->fd_fixed   = -1;
    w->stream_token_embd = stream_token_embd;

    /* Ensure CUDA device accepts mapped host pointers */
    cudaSetDeviceFlags(cudaDeviceMapHost);

    char fixed_path[512], experts_path[512];
    snprintf(fixed_path, sizeof(fixed_path), "%s/qwen4_fixed.bin", model_dir);
    snprintf(experts_path, sizeof(experts_path), "%s/qwen4_experts.bin", model_dir);

    /* 1. Read qwen4_fixed.bin header, directory, and tokenizer blob */
    int fd_fix_buf = open(fixed_path, O_RDONLY);
    if (fd_fix_buf < 0) {
        fprintf(stderr, "Failed to open %s: %s\n", fixed_path, strerror(errno));
        return -1;
    }
    if (pread_all(fd_fix_buf, &w->fhdr, sizeof(w->fhdr), 0) != 0) {
        close(fd_fix_buf);
        return -1;
    }
    if (w->fhdr.magic != Q4_FIXED_MAGIC || w->fhdr.version != Q4_FORMAT_VERSION) {
        fprintf(stderr, "Bad qwen4_fixed.bin magic/version: 0x%08x v%u\n", w->fhdr.magic, w->fhdr.version);
        close(fd_fix_buf);
        return -1;
    }

    w->dir = (Q4TensorDesc *)malloc((size_t)w->fhdr.dir_bytes);
    w->tok_blob = malloc((size_t)w->fhdr.tok_bytes);
    if (!w->dir || !w->tok_blob) {
        close(fd_fix_buf);
        return -1;
    }
    if (pread_all(fd_fix_buf, w->dir, (size_t)w->fhdr.dir_bytes, w->fhdr.dir_offset) != 0 ||
        pread_all(fd_fix_buf, w->tok_blob, (size_t)w->fhdr.tok_bytes, w->fhdr.tok_offset) != 0) {
        close(fd_fix_buf);
        return -1;
    }
    close(fd_fix_buf);

    /* 2. Open qwen4_fixed.bin with O_DIRECT for zero-page-cache sequential load of GPU slab! */
    int fd_fix_direct = open(fixed_path, O_RDONLY | O_DIRECT);
    if (fd_fix_direct < 0) {
        fprintf(stderr, "Failed to open %s with O_DIRECT: %s\n", fixed_path, strerror(errno));
        return -1;
    }

    w->main_slab_bytes = stream_token_embd ? w->fhdr.gpu_main_no_embd_bytes : w->fhdr.gpu_main_bytes;
    double t0 = now_sec();
    if (q4_alloc_zerocopy((size_t)w->main_slab_bytes, &w->h_main_slab, &w->d_main_slab, &w->main_slab_registered) != 0) {
        close(fd_fix_direct);
        return -1;
    }

    int rc = pread_all(fd_fix_direct, w->h_main_slab, (size_t)w->main_slab_bytes, w->fhdr.gpu_main_offset);
    if (rc != 0) {
        fprintf(stderr, "O_DIRECT direct-into-zerocopy read returned %d (falling back to bounce buf)\n", rc);
        void *bounce = NULL;
        size_t bsz = 16ULL << 20;
        if (posix_memalign(&bounce, (size_t)Q4_PAGE_SIZE, bsz) != 0) {
            close(fd_fix_direct);
            return -1;
        }
        uint64_t done = 0;
        while (done < w->main_slab_bytes) {
            size_t chunk = (w->main_slab_bytes - done) > bsz ? bsz : (size_t)(w->main_slab_bytes - done);
            if (pread_all(fd_fix_direct, bounce, chunk, w->fhdr.gpu_main_offset + done) != 0) {
                free(bounce);
                close(fd_fix_direct);
                return -1;
            }
            memcpy((uint8_t *)w->h_main_slab + done, bounce, chunk);
            done += chunk;
        }
        free(bounce);
    }
    double dt = now_sec() - t0;
    printf("[Loader] Main fixed slab loaded (%.2f MiB, zero-copy=%s, O_DIRECT=%s) in %.2fs (%.1f MB/s)\n",
           (double)w->main_slab_bytes / (1024.0 * 1024.0),
           w->main_slab_registered ? "posix_memalign+cudaHostRegister" : "cudaHostAllocMapped",
           rc == 0 ? "direct" : "bounce",
           dt, (double)w->main_slab_bytes / dt / 1e6);

    if (load_mtp && w->fhdr.gpu_mtp_bytes > 0) {
        w->mtp_slab_bytes = w->fhdr.gpu_mtp_bytes;
        if (q4_alloc_zerocopy((size_t)w->mtp_slab_bytes, &w->h_mtp_slab, &w->d_mtp_slab, &w->mtp_slab_registered) != 0) {
            close(fd_fix_direct);
            return -1;
        }
        int mrc = pread_all(fd_fix_direct, w->h_mtp_slab, (size_t)w->mtp_slab_bytes, w->fhdr.gpu_mtp_offset);
        if (mrc != 0) {
            void *bounce = NULL;
            size_t bsz = 8ULL << 20;
            if (posix_memalign(&bounce, (size_t)Q4_PAGE_SIZE, bsz) != 0) {
                close(fd_fix_direct);
                return -1;
            }
            uint64_t done = 0;
            while (done < w->mtp_slab_bytes) {
                size_t chunk = (w->mtp_slab_bytes - done) > bsz ? bsz : (size_t)(w->mtp_slab_bytes - done);
                if (pread_all(fd_fix_direct, bounce, chunk, w->fhdr.gpu_mtp_offset + done) != 0) {
                    free(bounce);
                    close(fd_fix_direct);
                    return -1;
                }
                memcpy((uint8_t *)w->h_mtp_slab + done, bounce, chunk);
                done += chunk;
            }
            free(bounce);
        }
        w->mtp_loaded = true;
        printf("[Loader] MTP blk.40 fixed slab loaded (%.2f MiB, zero-copy=%s, O_DIRECT=%s)\n",
               (double)w->mtp_slab_bytes / (1024.0 * 1024.0),
               w->mtp_slab_registered ? "posix_memalign+cudaHostRegister" : "cudaHostAllocMapped",
               mrc == 0 ? "direct" : "bounce");
    }

    if (stream_token_embd) {
        w->fd_fixed = fd_fix_direct;
    } else {
        close(fd_fix_direct);
    }

    /* 3. Bind layer metadata and pointers */
    for (int l = 0; l < Q4_N_LAYERS_ALL; l++) {
        w->layers[l].is_recurrent = q4_is_recurrent_layer(l);
        w->layers[l].has_ple      = (l == Q4_PLE_LAYER);
    }
    for (uint32_t i = 0; i < w->fhdr.n_fixed_tensors; i++) {
        const Q4TensorDesc *d = &w->dir[i];
        if (d->section == 0) {
            if (stream_token_embd && d->slot == Q4_SLOT_TOKEN_EMBD) {
                /* Keep type/dims/nbytes metadata while leaving RAM pointers NULL */
                bind_weight(&w->token_embd, d, NULL, NULL);
                continue;
            }
            assign_tensor_slot(w, d, w->h_main_slab, w->d_main_slab);
        } else if (d->section == 1 && w->mtp_loaded) {
            assign_tensor_slot(w, d, w->h_mtp_slab, w->d_mtp_slab);
        }
    }

    w->has_split_output = (w->output_hi.ptr != NULL && w->output_lo.ptr != NULL && w->output_fwd_perm.ptr != NULL);
    if (w->hdmd_signs.ptr != NULL && w->hdmd_signs.nbytes >= 6912 * sizeof(float)) {
        const float *hs = (const float *)w->hdmd_signs.ptr;
        w->has_hadamard = true;
        w->d_hdmd_256   = hs + 0;
        w->d_hdmd_512   = hs + 256;
        w->d_hdmd_2048  = hs + 256 + 512;
        w->d_hdmd_4096  = hs + 256 + 512 + 2048;
    }

    /* 4. Open qwen4_experts.bin (O_DIRECT) and read 4KB header (+ v2 per-expert table) */
    w->fd_experts = open(experts_path, O_RDONLY | O_DIRECT);
    if (w->fd_experts < 0) {
        fprintf(stderr, "Failed to open %s with O_DIRECT: %s\n", experts_path, strerror(errno));
        return -1;
    }
    void *hdr_buf = NULL;
    if (posix_memalign(&hdr_buf, (size_t)Q4_PAGE_SIZE, (size_t)Q4_PAGE_SIZE) != 0) return -1;
    if (pread_all(w->fd_experts, hdr_buf, (size_t)Q4_PAGE_SIZE, 0) != 0) {
        free(hdr_buf);
        return -1;
    }
    memcpy(&w->ehdr, hdr_buf, sizeof(w->ehdr));
    free(hdr_buf);

    if (w->ehdr.magic != Q4_EXPERTS_MAGIC ||
        (w->ehdr.version != Q4_FORMAT_VERSION && w->ehdr.version != Q4_EXPERTS_VERSION_V2)) {
        fprintf(stderr, "Bad qwen4_experts.bin magic/version: 0x%08x v%u\n", w->ehdr.magic, w->ehdr.version);
        return -1;
    }

    const size_t total_exps = (size_t)Q4_N_LAYERS_ALL * Q4_N_EXPERTS;
    w->exp_recs = (Q4ExpertRec *)calloc(total_exps, sizeof(Q4ExpertRec));
    if (!w->exp_recs) return -1;

    if (w->ehdr.version == Q4_EXPERTS_VERSION_V2) {
        size_t dir_rd = (size_t)q4_align_up(w->ehdr.exp_dir_bytes, Q4_PAGE_SIZE);
        void *dir_buf = NULL;
        if (posix_memalign(&dir_buf, (size_t)Q4_PAGE_SIZE, dir_rd) != 0) return -1;
        if (pread_all(w->fd_experts, dir_buf, dir_rd, w->ehdr.exp_dir_offset) != 0) {
            free(dir_buf);
            return -1;
        }
        memcpy(w->exp_recs, dir_buf, total_exps * sizeof(Q4ExpertRec));
        free(dir_buf);
        w->max_main_exp_bytes = w->ehdr.max_main_exp_bytes;
        w->max_mtp_exp_bytes  = w->ehdr.max_mtp_exp_bytes;
    } else {
        /* Synthesize uniform v1 table from ehdr.layers[] */
        uint32_t max_m = 0, max_t = 0;
        for (int l = 0; l < Q4_N_LAYERS_ALL; l++) {
            const Q4ExpertLayerDesc *ld = &w->ehdr.layers[l];
            for (int e = 0; e < Q4_N_EXPERTS; e++) {
                Q4ExpertRec *er = &w->exp_recs[l * Q4_N_EXPERTS + e];
                er->file_offset  = ld->layer_file_offset + (uint64_t)e * (uint64_t)ld->expert_stride_bytes;
                er->stride_bytes = ld->expert_stride_bytes;
                er->gate_off     = ld->gate_off;
                er->up_off       = ld->up_off;
                er->down_off     = ld->down_off;
                er->gate_type    = ld->gate_type;
                er->up_type      = ld->up_type;
                er->down_type    = ld->down_type;
                er->flags        = 0;
            }
            if (l < Q4_N_LAYERS) {
                if (ld->expert_stride_bytes > max_m) max_m = ld->expert_stride_bytes;
            } else {
                if (ld->expert_stride_bytes > max_t) max_t = ld->expert_stride_bytes;
            }
        }
        w->max_main_exp_bytes = max_m;
        w->max_mtp_exp_bytes  = max_t;
    }

    /* 5. Open Shard 2 PLE table IN-PLACE (O_DIRECT) */
    w->fd_ple = open(w->fhdr.ple_shard2_path, O_RDONLY | O_DIRECT);
    if (w->fd_ple < 0) {
        fprintf(stderr, "Failed to open PLE Shard 2 (%s) with O_DIRECT: %s\n",
                w->fhdr.ple_shard2_path, strerror(errno));
        return -1;
    }
    printf("[Loader] NVMe O_DIRECT streams ready: experts=%.2f GiB (v%u, main<=%u KiB, mtp<=%u KiB%s%s), PLE=%.2f GiB (in-place)\n",
           (double)w->ehdr.total_data_bytes / (1024.0 * 1024.0 * 1024.0),
           w->ehdr.version, w->max_main_exp_bytes / 1024U, w->max_mtp_exp_bytes / 1024U,
           w->has_hadamard ? ", Hadamard" : "",
           w->has_split_output ? ", SplitHead" : "",
           (double)w->fhdr.ple_shard2_nbytes / (1024.0 * 1024.0 * 1024.0));
    return 0;
}

void q4_weights_free(Q4ModelWeights *w) {
    if (!w) return;
    q4_free_zerocopy(w->h_main_slab, w->main_slab_registered);
    if (w->h_mtp_slab) q4_free_zerocopy(w->h_mtp_slab, w->mtp_slab_registered);
    free(w->dir);
    free(w->tok_blob);
    free(w->exp_recs);
    if (w->fd_experts >= 0) close(w->fd_experts);
    if (w->fd_ple >= 0)     close(w->fd_ple);
    if (w->fd_fixed >= 0)   close(w->fd_fixed);
    memset(w, 0, sizeof(*w));
}

int q4_read_expert_direct(const Q4ModelWeights *w, int layer, int expert_id, void *aligned_dst) {
    if (layer < 0 || layer >= Q4_N_LAYERS_ALL || expert_id < 0 || expert_id >= Q4_N_EXPERTS) {
        return -EINVAL;
    }
    const Q4ExpertRec *er = &w->exp_recs[layer * Q4_N_EXPERTS + expert_id];
    return pread_all(w->fd_experts, aligned_dst, er->stride_bytes, er->file_offset);
}

int q4_read_ple_row_direct(const Q4ModelWeights *w, uint64_t row_idx,
                           uint8_t dst_72b[Q4_PLE_ROW_BYTES], void *aligned_8k_scratch) {
    if (row_idx >= w->fhdr.ple_shard2_rows) return -EINVAL;
    uint64_t byte_off = w->fhdr.ple_shard2_data_offset + row_idx * Q4_PLE_ROW_BYTES;
    uint64_t page_off = byte_off & ~(Q4_PAGE_SIZE - 1ULL);
    uint64_t in_page  = byte_off - page_off;
    size_t read_sz    = (in_page + Q4_PLE_ROW_BYTES <= Q4_PAGE_SIZE) ? (size_t)Q4_PAGE_SIZE : (size_t)(2 * Q4_PAGE_SIZE);
    int rc = pread_all(w->fd_ple, aligned_8k_scratch, read_sz, page_off);
    if (rc != 0) return rc;
    memcpy(dst_72b, (const uint8_t *)aligned_8k_scratch + in_page, Q4_PLE_ROW_BYTES);
    return 0;
}

int q4_read_embd_row_direct(const Q4ModelWeights *w, int32_t token_id, void *dst_row,
                            uint32_t row_bytes, void *aligned_8k_scratch) {
    if (w->fd_fixed < 0 || row_bytes == 0 || row_bytes > Q4_PAGE_SIZE) return -EINVAL;
    uint64_t tid = (token_id >= 0 && (uint32_t)token_id < w->fhdr.vocab_size) ? (uint64_t)token_id : 0ULL;
    uint64_t byte_off = w->fhdr.gpu_main_offset + w->fhdr.tok_embd_slab_offset + tid * (uint64_t)row_bytes;
    uint64_t page_off = byte_off & ~(Q4_PAGE_SIZE - 1ULL);
    uint64_t in_page  = byte_off - page_off;
    size_t read_sz    = (in_page + (uint64_t)row_bytes <= Q4_PAGE_SIZE)
                      ? (size_t)Q4_PAGE_SIZE : (size_t)(2 * Q4_PAGE_SIZE);
    int rc = pread_all(w->fd_fixed, aligned_8k_scratch, read_sz, page_off);
    if (rc != 0) return rc;
    memcpy(dst_row, (const uint8_t *)aligned_8k_scratch + in_page, row_bytes);
    return 0;
}
