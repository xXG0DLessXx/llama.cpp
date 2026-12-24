#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require

#if USE_SUBGROUP_ADD || USE_SUBGROUP_ADD_NO_SHMEM
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#endif
#if defined(MUL_MAT_ID) && USE_SUBGROUP_ADD_NO_SHMEM
#extension GL_KHR_shader_subgroup_ballot : require
#endif

#ifdef MUL_MAT_ID
#define EXPERT_COUNT 8
#endif

#include "mul_mat_vec_iface.glsl"

layout (push_constant) uniform parameter
{
    uint ncols;
    uint stride_a;
    uint stride_b;
    uint stride_d;

    uint batch_stride_a;
    uint batch_stride_b;
    uint batch_stride_d;

    uint fusion_flags;

#ifdef MUL_MAT_ID
    uint nei0;
    uint ne11;
    uint expert_i1;
    uint ids_row_offset;
#else
    uint base_work_group_y;
    uint ne02;
    uint ne12;
    uint broadcast2;
    uint broadcast3;
#endif

#ifdef EPILOGUE
    // element offsets into the tensors a generated epilogue reads and writes (see store_hook.glsl)
    uint epilogue_offs[EPILOGUE_NUM_SLOTS];
#endif
} p;

#define STORE_DEFAULT(idx, v) data_d[idx] = FLOAT_TO_D(v)
#include "store_hook.glsl"

#ifdef MUL_MAT_ID
uint expert_id;
bool expert_skip; // an id of -1 skips the slot, the result row is zeroed

// Expert dedup for a few tokens (speculative-decoding verify batches), DEDUP_T = number of tokens.
// One dispatch over all (token, slot) pairs, workgroup y is the pair. The first pair that uses an expert computes
// its rows for every token that routes to it, so the expert's weights are read once per batch; later pairs with the
// same expert exit. The tokens that use the expert are packed into columns 0 .. dedup_ncols-1, and the main loop is
// instantiated per column count (mul_mat_vec.comp), so the inner loop has no per-column branch.
// The host uses this only when B is shared by the slots (ne11 == 1) and nothing is fused.
// In this mode the expert_i1 push constant is the ids row stride and ids_row_offset is the ids base offset.
layout (constant_id = 6) const uint DEDUP_T = 0;  // 4 is COL_CHUNK, 5 is KSTEP (mul_mat_vec.comp)
#define DEDUP_MAX_T 4
bool dedup_dup;                // another workgroup computes this pair's expert
uint dedup_ncols;              // the number of tokens (columns) this workgroup computes
uint dedup_tok[DEDUP_MAX_T];   // the token of column c
uint dedup_slot[DEDUP_MAX_T];  // the slot of this expert in the token of column c

// constant indices only, a dynamic index can move the arrays to memory
uint dedup_tok_of(const uint c) {
    uint r = 0;
    [[unroll]] for (uint k = 0; k < DEDUP_MAX_T; ++k) {
        if (k == c) {
            r = dedup_tok[k];
        }
    }
    return r;
}
uint dedup_slot_of(const uint c) {
    uint r = 0;
    [[unroll]] for (uint k = 0; k < DEDUP_MAX_T; ++k) {
        if (k == c) {
            r = dedup_slot[k];
        }
    }
    return r;
}
#endif

void get_offsets(out uint a_offset, out uint b_offset, out uint d_offset) {
#ifdef MUL_MAT_ID
    if (DEDUP_T > 0) {
        const uint pair = gl_WorkGroupID.y;
        const uint nbi1 = p.expert_i1;
        const uint t0   = pair / p.nei0;
        const uint s0   = pair % p.nei0;
        const int  x    = data_ids[p.ids_row_offset + t0 * nbi1 + s0];

        // A repeated expert within one token (not produced by top-k routing, but allowed) computes only its own pair.
#if USE_SUBGROUP_ADD_NO_SHMEM
        // The workgroup is one subgroup and the host keeps n_tokens * nei0 <= 32: lane l loads the id of pair l, and
        // one ballot gives every pair that uses x. Bits t*nei0 .. t*nei0+nei0-1 are token t.
        const uint lane = gl_SubgroupInvocationID;
        const uint n_pairs = DEDUP_T * p.nei0;
        const int  xl = lane < n_pairs ? data_ids[p.ids_row_offset + (lane / p.nei0) * nbi1 + lane % p.nei0] : -2;
        const uint match = subgroupBallot(xl == x).x;
        const uint row_bits = (1u << p.nei0) - 1u;
        const bool own_only = x == -1 || (((match >> (t0 * p.nei0)) & ((1u << s0) - 1u)) != 0);
        dedup_dup = !own_only && (match & ((1u << (t0 * p.nei0)) - 1u)) != 0;
        dedup_ncols = 0;
        [[unroll]] for (uint j = 0; j < DEDUP_MAX_T; ++j) {
            const uint row = j < DEDUP_T ? ((match >> (j * p.nei0)) & row_bits) : 0u;
            int s = -1;
            if (own_only) {
                s = j == t0 ? int(s0) : -1;
            } else if (row != 0) {
                s = findLSB(row);
            }
            if (s >= 0) {
                [[unroll]] for (uint c = 0; c < DEDUP_MAX_T; ++c) {
                    if (c == dedup_ncols) {
                        dedup_tok[c]  = j;
                        dedup_slot[c] = uint(s);
                    }
                }
                dedup_ncols++;
            }
        }
#else
        bool first_in_row = true;
        for (uint k = 0; k < s0; ++k) {
            if (data_ids[p.ids_row_offset + t0 * nbi1 + k] == x) {
                first_in_row = false;
            }
        }
        const bool own_only = x == -1 || !first_in_row;
        dedup_dup = false;
        if (!own_only) {
            for (uint t = 0; t < t0; ++t) {
                for (uint k = 0; k < p.nei0; ++k) {
                    if (data_ids[p.ids_row_offset + t * nbi1 + k] == x) {
                        dedup_dup = true;
                    }
                }
            }
        }
        dedup_ncols = 0;
        [[unroll]] for (uint j = 0; j < DEDUP_MAX_T; ++j) {
            int s = -1;
            if (j < DEDUP_T) {
                if (own_only) {
                    s = j == t0 ? int(s0) : -1;
                } else {
                    for (uint k = p.nei0; k > 0; --k) { // ends on the first slot that uses x
                        if (data_ids[p.ids_row_offset + j * nbi1 + k - 1] == x) {
                            s = int(k - 1);
                        }
                    }
                }
            }
            if (s >= 0) {
                [[unroll]] for (uint c = 0; c < DEDUP_MAX_T; ++c) {
                    if (c == dedup_ncols) {
                        dedup_tok[c]  = j;
                        dedup_slot[c] = uint(s);
                    }
                }
                dedup_ncols++;
            }
        }
#endif
        expert_skip = x == -1;
        expert_id   = expert_skip ? 0 : uint(x);
        a_offset = expert_id * (p.batch_stride_a / QUANT_K);
        b_offset = 0; // column c reads token dedup_tok[c]
        d_offset = 0;
        return;
    }
    const uint expert_i0 = gl_WorkGroupID.y;
#else
    const uint batch_idx = gl_WorkGroupID.y + p.base_work_group_y;
#endif

#ifndef MUL_MAT_ID
    uint batch_idx_a = 0;
    if (batch_idx != 0) {
        const uint i13 = batch_idx / p.ne12;
        const uint i12 = batch_idx % p.ne12;

        const uint i03 = i13 / p.broadcast3;
        const uint i02 = i12 / p.broadcast2;

        batch_idx_a = i03 * p.ne02 + i02;
    }
#else
    const int expert = data_ids[p.ids_row_offset + expert_i0];
    expert_skip = expert == -1;
    expert_id   = expert_skip ? 0 : uint(expert); // clamp, so that the offsets below stay in range
#endif

    a_offset =
#ifdef MUL_MAT_ID
            expert_id * (p.batch_stride_a / QUANT_K);
#else
            batch_idx_a * (p.batch_stride_a / QUANT_K);
#endif
    b_offset =
#ifdef MUL_MAT_ID
            (expert_i0 % p.ne11) * p.stride_b + p.expert_i1 * p.batch_stride_b;
#else
            batch_idx * p.batch_stride_b;
#endif
    d_offset =
#ifdef MUL_MAT_ID
            expert_i0 * p.stride_d + p.expert_i1 * p.batch_stride_d;
#else
            batch_idx * p.batch_stride_d;
#endif
}

layout (constant_id = 0) const uint BLOCK_SIZE = 32;
layout (constant_id = 1) const uint NUM_ROWS = 1;
layout (constant_id = 2) const uint NUM_COLS = 1;
layout (constant_id = 4) const uint COL_CHUNK = 8;

#ifdef MUL_MAT_ID
#define WEIGHT_SCALE_INDEX(row) (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_2D) != 0) ? (expert_id * p.stride_d + (row)) : (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC) != 0) ? expert_id : 0u))
#else
#define WEIGHT_SCALE_INDEX(row) (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC) != 0) ? (row) : 0u)
#endif
#define APPLY_WEIGHT_SCALE(acc, row) \
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE) != 0) { \
        (acc) *= FLOAT_TYPE(WEIGHT_SCALE_READ(WEIGHT_SCALE_INDEX(row))); \
    }

// Applies the weight scale to the result for column j and row first_row + n, and stores it.
void store_output(const uint j, const uint n, const uint d_offset, const uint first_row, FLOAT_TYPE value) {
#ifdef MUL_MAT_ID
    if (DEDUP_T > 0) {
        if (j < dedup_ncols) {
            store_result(dedup_slot_of(j) * p.stride_d + dedup_tok_of(j) * p.batch_stride_d + first_row + n,
                         expert_skip ? FLOAT_TYPE(0) : value);
        }
        return;
    }
#endif
    APPLY_WEIGHT_SCALE(value, first_row + n);
#ifdef MUL_MAT_ID
    if (expert_skip) {
        value = FLOAT_TYPE(0);
    }
#endif
    store_result(j*p.batch_stride_d + d_offset + first_row + n, value);
}

// The reductions below spread the NUM_COLS x NUM_ROWS results over the invocations: result e is
// column e / NUM_ROWS, row e % NUM_ROWS, and invocation e % BLOCK_SIZE stores it. A generated
// epilogue loads its own operands, and this way those loads run in parallel.
const uint NUM_RESULTS = NUM_COLS * NUM_ROWS;

// The loops over results start at 0 rather than at tid, so their trip count is a constant and they
// can unroll. The bounds check folds away when NUM_RESULTS is a multiple of BLOCK_SIZE.
bool result_in_range(const uint e) {
    return NUM_RESULTS % BLOCK_SIZE == 0 || e < NUM_RESULTS;
}

#ifndef ROW_COUNT
#define ROW_COUNT NUM_ROWS
#endif

#ifdef USE_SUBGROUP_ADD_NO_SHMEM
void reduce_result(inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const in uint32_t d_offset, const in uint32_t first_row, const in uint32_t num_rows, const in uint32_t tid) {
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < ROW_COUNT; ++n) {
            temp[j][n] = subgroupAdd(temp[j][n]);
        }
    }

    // The workgroup is one full subgroup in this mode, so every invocation has all the sums.
    [[unroll]] for (uint e0 = 0; e0 < NUM_RESULTS; e0 += BLOCK_SIZE) {
        const uint e = e0 + tid;
        const uint j = e / NUM_ROWS;
        const uint n = e % NUM_ROWS;
        if (result_in_range(e) && n < num_rows) {
            // Select the sum with constant indices, because a dynamic index can move temp to memory.
            FLOAT_TYPE value = FLOAT_TYPE(0);
            [[unroll]] for (uint jj = 0; jj < NUM_COLS; ++jj) {
                [[unroll]] for (uint nn = 0; nn < NUM_ROWS; ++nn) {
                    if (jj * NUM_ROWS + nn == e) {
                        value = temp[jj][nn];
                    }
                }
            }
            store_output(j, n, d_offset, first_row, value);
        }
    }
}
#else
shared FLOAT_TYPE tmpsh[NUM_COLS][NUM_ROWS][BLOCK_SIZE];

void reduce_result(FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const in uint32_t d_offset, const in uint32_t first_row, const in uint32_t num_rows, const in uint32_t tid) {
    // subgroupAdd is probably faster on devices that support it,
    // particularly when the workgroup has more than one subgroup
#if USE_SUBGROUP_ADD
    // sum up partial sums within a subgroup
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < ROW_COUNT; ++n) {
            temp[j][n] = subgroupAdd(temp[j][n]);
        }
    }

    // Go through shared memory to sum partials across subgroups
    if (gl_SubgroupInvocationID == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < ROW_COUNT; ++n) {
                tmpsh[j][n][gl_SubgroupID] = temp[j][n];
            }
        }
    }
    barrier();
    [[unroll]] for (uint e0 = 0; e0 < NUM_RESULTS; e0 += BLOCK_SIZE) {
        const uint e = e0 + tid;
        const uint j = e / NUM_ROWS;
        const uint n = e % NUM_ROWS;
        if (result_in_range(e) && n < num_rows) {
            FLOAT_TYPE value = FLOAT_TYPE(0);
            [[unroll]] for (uint s = 0; s < gl_NumSubgroups; ++s) {
                value += tmpsh[j][n][s];
            }
            store_output(j, n, d_offset, first_row, value);
        }
    }
#else
    // sum up partial sums and write back result
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < ROW_COUNT; ++n) {
            tmpsh[j][n][tid] = temp[j][n];
        }
    }
    barrier();
    [[unroll]] for (uint s = BLOCK_SIZE/2; s > 0; s >>= 1) {
        if (tid < s) {
            [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
                [[unroll]] for (uint n = 0; n < ROW_COUNT; ++n) {
                    tmpsh[j][n][tid] += tmpsh[j][n][tid + s];
                }
            }
        }
        barrier();
    }
    [[unroll]] for (uint e0 = 0; e0 < NUM_RESULTS; e0 += BLOCK_SIZE) {
        const uint e = e0 + tid;
        const uint j = e / NUM_ROWS;
        const uint n = e % NUM_ROWS;
        if (result_in_range(e) && n < num_rows) {
            store_output(j, n, d_offset, first_row, tmpsh[j][n][0]);
        }
    }
#endif
}
#endif

// Each row group uses num_blocks_per_row groups of 16 threads. Its row offset is rs = ix / num_blocks_per_row.
// temp[j][n] holds the partial sum of the row rs + n*row_groups. Move it to the slot of that row and reduce.
#define MMV_MOVE_ROW_GROUPS(G)                                                       \
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {                                 \
        [[unroll]] for (uint r = 0; r < NUM_ROWS; ++r) {                             \
            rows[j][r] = (r % G == rs) ? temp[j][r / G] : FLOAT_TYPE(0);              \
        }                                                                            \
    }

void reduce_result_row_groups(const in FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const in uint row_groups, const in uint rs, const in uint32_t d_offset, const in uint32_t first_row, const in uint32_t tid) {
    FLOAT_TYPE rows[NUM_COLS][NUM_ROWS];
    if (row_groups == 2) {
        MMV_MOVE_ROW_GROUPS(2)
    } else if (row_groups == 4) {
        MMV_MOVE_ROW_GROUPS(4)
    } else {
        MMV_MOVE_ROW_GROUPS(8)
    }
    reduce_result(rows, d_offset, first_row, NUM_ROWS, tid);
}

// Compare against specialization constants to avoid runtime division in the common path.
uint mmv_row_groups(const uint num_blocks_per_row, const uint it_size, const uint num_rows) {
    if (num_rows != NUM_ROWS) {
        return 1;
    }
    if (NUM_ROWS % 2 == 0 && it_size % 2 == 0 && num_blocks_per_row == it_size / 2) {
        return 2;
    }
    if (NUM_ROWS % 4 == 0 && it_size % 4 == 0 && num_blocks_per_row == it_size / 4) {
        return 4;
    }
    if (NUM_ROWS % 8 == 0 && it_size % 8 == 0 && num_blocks_per_row == it_size / 8) {
        return 8;
    }
    return 1;
}
