/* engine_c.c — High-performance Gomoku engine in C
 * Compile: cc -O3 -march=native -shared -o engine_c.so engine_c.c
 *
 * Interface: called from Python via ctypes.
 *   engine_init()                     — one-time setup
 *   engine_reset()                    — clear TT/history between games
 *   engine_analyze(flat, player, ms, &result) — analyze a position
 */

#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <math.h>

/* ========== Constants ========== */

#define BS 19
#define CELLS (BS * BS)           /* 361 */
#define EMPTY  0
#define BLACK  1
#define WHITE -1

#define WIN_SCORE  10000000000LL
#define LOSS_SCORE (-WIN_SCORE)
#define NEG_INF (-1000000000000000000LL)
#define POS_INF  (1000000000000000000LL)

#define MAX_DEPTH      10
#define ROOT_CANDIDATES 24
#define MOVE_RADIUS     2
#define THREAT_EXT      3
#define THREAT_DEPTH   10
#define THREAT_ATK_LIM 24
#define THREAT_DEF_LIM 48
#define MAX_HIST       400
#define MAX_KILLERS     2

/* TT: 2M entries ~64 MB */
#define TT_BITS 21
#define TT_SIZE (1 << TT_BITS)
#define TT_MASK (TT_SIZE - 1)

/* Proof cache: 256K entries */
#define PC_BITS 18
#define PC_SIZE (1 << PC_BITS)
#define PC_MASK (PC_SIZE - 1)

#define TT_EXACT 0
#define TT_LOWER 1
#define TT_UPPER 2

/* ========== Types ========== */

typedef struct {
    uint64_t key;
    int64_t  score;
    int      depth;
    int      bound;
    int      best_move;
} TTEntry;

typedef struct {
    uint64_t key;
    int      first_move;   /* -1 = no win */
    int      line_length;  /* 0 = none */
    int      attacks_left; /* for validation */
} PCEntry;

typedef struct {
    int indices[BS];
    int length;
} Line;

typedef struct {
    bool wins_now;
    int  open_fours;
    int  simple_fours;
    int  open_threes;
    int  winning_replies;
    int  opp_wins;
} MoveThreats;

typedef struct {
    int64_t score;
    int     move;
} ScoredMove;

typedef struct {
    int      row;
    int      col;
    int64_t  score;
    int      depth;
    int64_t  nodes;
    int      forced_win_in;
    double   elapsed_ms;
    int64_t  tt_hits;
    int64_t  beta_cutoffs;
} EngineResult;

/* ========== Global State ========== */

static int     cells[CELLS];
static int     hist_stack[MAX_HIST];
static int     hist_count;
static int     nbr_counts[CELLS];
static int     occ;
static uint64_t zhash;

/* Zobrist table */
static uint64_t ztable[CELLS][2];

/* Precomputed neighbours (radius 2) */
static int  nbrs[CELLS][24];
static int  nbr_lens[CELLS];

/* All lines (rows + cols + diags ≥ 5) */
static Line all_lines[200];
static int  n_lines;

/* Per-cell line mapping: which lines pass through each cell */
#define MAX_LINES_PER_CELL 4   /* each cell is in exactly 4 lines (H, V, D1, D2) */
static int cell_lines[CELLS][MAX_LINES_PER_CELL]; /* line indices */
static int cell_nlines[CELLS];                    /* count of lines per cell */

/* Dirty line tracking: lines with at least one stone */
static int line_stone_count[200]; /* number of stones on each line */

/* Transposition table */
static TTEntry *tt;

/* Proof cache */
static PCEntry *pc;

/* History heuristic: index by (side_idx, move) */
static int64_t hist_scores[2][CELLS];

/* Killer moves per ply */
static int killer[MAX_DEPTH * 2][MAX_KILLERS];
static int killer_cnt[MAX_DEPTH * 2];

/* Search stats */
static int64_t s_nodes, s_tt_hits, s_cutoffs, s_threat_ext, s_solver_nodes;
static int     s_depth;

/* Time management */
static struct timespec deadline_ts;
static int     timed_out;
static int     check_ctr;

/* ========== score_move cache ========== */
/* Cache score_move results keyed by (zhash, move, player).
 * Between parent and child nodes, ~90% of candidates overlap and the
 * board only differs by 1 stone, so most cache entries are stale.
 * We use (zhash ^ move ^ player_salt) as key and store zhash for validation.
 * 64K entries ~= 1MB — tiny compared to TT. */
#define SM_CACHE_BITS 16
#define SM_CACHE_SIZE (1 << SM_CACHE_BITS)
#define SM_CACHE_MASK (SM_CACHE_SIZE - 1)

typedef struct {
    uint64_t zhash;   /* board hash at time of computation */
    int      move;    /* candidate move index */
    int      player;  /* +1 or -1 */
    int64_t  score;   /* cached result */
} SMCacheEntry;

static SMCacheEntry sm_cache[SM_CACHE_SIZE];

/* Eval params (matching Python's tuned values) */
static int64_t P_OPEN4  = 380000000LL;
static int64_t P_SIMP4  = 15000000LL;
static int64_t P_OPEN3  = 980000LL;
static int64_t P_HALF3  = 200000LL;   /* half-open three: one end blocked */
static int64_t P_OPEN2  = 28000LL;
static int64_t P_HALF2  = 8000LL;     /* half-open two: one end blocked */
static int     P_CENTER = 70;
static int     P_OPEN_STONE = 12000;
static double  P_OPEN_SHAPE = 0.9;
static double  P_OPP_SCALE  = 1.18;  /* Codex-recommended: match mr_x tuned config */
static double  P_DEF_MIX    = 1.08;  /* Lower because additive formula already boosts defense */
static int64_t P_PREF_BONUS = 4200000000LL;
static int64_t P_KILL_BONUS = 95000000LL;
static int     P_HIST_SCALE = 4200;

/* Directions */
static const int DR[4] = {1, 0, 1,  1};
static const int DC[4] = {0, 1, 1, -1};

/* Opening shape bonus lookup: [min(dr,dc)][max(dr,dc)] */
static const int SHAPE_BONUS[4][4] = {
    {120000, 90000, 70000, 26000},
    {     0, 82000, 64000, 20000},
    {     0,     0, 50000, 14000},
    {     0,     0,     0,  8000},
};

/* ========== Initialisation ========== */

static uint64_t rng_state = 0x12345678DEADBEEFULL;
static uint64_t rng64(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >>  7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

static void init_zobrist(void) {
    rng_state = 0x12345678DEADBEEFULL;
    for (int i = 0; i < CELLS; i++) {
        ztable[i][0] = rng64();
        ztable[i][1] = rng64();
    }
}

static void init_neighbours(void) {
    for (int i = 0; i < CELLS; i++) {
        int r = i / BS, c = i % BS, n = 0;
        for (int dr = -MOVE_RADIUS; dr <= MOVE_RADIUS; dr++)
            for (int dc = -MOVE_RADIUS; dc <= MOVE_RADIUS; dc++) {
                if (dr == 0 && dc == 0) continue;
                int nr = r + dr, nc = c + dc;
                if (nr >= 0 && nr < BS && nc >= 0 && nc < BS)
                    nbrs[i][n++] = nr * BS + nc;
            }
        nbr_lens[i] = n;
    }
}

static void init_lines(void) {
    n_lines = 0;
    /* Rows */
    for (int r = 0; r < BS; r++) {
        Line *l = &all_lines[n_lines++];
        l->length = BS;
        for (int c = 0; c < BS; c++) l->indices[c] = r * BS + c;
    }
    /* Columns */
    for (int c = 0; c < BS; c++) {
        Line *l = &all_lines[n_lines++];
        l->length = BS;
        for (int r = 0; r < BS; r++) l->indices[r] = r * BS + c;
    }
    /* Diagonal ↘  starting from top row */
    for (int sc = 0; sc < BS; sc++) {
        int idx[BS], len = 0;
        for (int i = 0; sc + i < BS && i < BS; i++)
            idx[len++] = i * BS + (sc + i);
        if (len >= 5) { Line *l = &all_lines[n_lines++]; l->length = len; memcpy(l->indices, idx, len * sizeof(int)); }
    }
    /* Diagonal ↘  starting from left col (row > 0) */
    for (int sr = 1; sr < BS; sr++) {
        int idx[BS], len = 0;
        for (int i = 0; sr + i < BS && i < BS; i++)
            idx[len++] = (sr + i) * BS + i;
        if (len >= 5) { Line *l = &all_lines[n_lines++]; l->length = len; memcpy(l->indices, idx, len * sizeof(int)); }
    }
    /* Diagonal ↙  starting from top row */
    for (int sc = 0; sc < BS; sc++) {
        int idx[BS], len = 0;
        for (int i = 0; i < BS && sc - i >= 0; i++)
            idx[len++] = i * BS + (sc - i);
        if (len >= 5) { Line *l = &all_lines[n_lines++]; l->length = len; memcpy(l->indices, idx, len * sizeof(int)); }
    }
    /* Diagonal ↙  starting from right col (row > 0) */
    for (int sr = 1; sr < BS; sr++) {
        int idx[BS], len = 0;
        for (int i = 0; sr + i < BS && BS - 1 - i >= 0; i++)
            idx[len++] = (sr + i) * BS + (BS - 1 - i);
        if (len >= 5) { Line *l = &all_lines[n_lines++]; l->length = len; memcpy(l->indices, idx, len * sizeof(int)); }
    }

    /* Build per-cell line mapping */
    memset(cell_nlines, 0, sizeof(cell_nlines));
    for (int li = 0; li < n_lines; li++) {
        const Line *l = &all_lines[li];
        for (int j = 0; j < l->length; j++) {
            int ci = l->indices[j];
            if (cell_nlines[ci] < MAX_LINES_PER_CELL) {
                cell_lines[ci][cell_nlines[ci]++] = li;
            }
        }
    }
    memset(line_stone_count, 0, sizeof(line_stone_count));
}

/* ========== Time ========== */

static inline void check_time(void) {
    if (timed_out) return;
    if (++check_ctr & 4095) return;   /* check every 4096 calls */
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    if (now.tv_sec > deadline_ts.tv_sec ||
        (now.tv_sec == deadline_ts.tv_sec && now.tv_nsec >= deadline_ts.tv_nsec))
        timed_out = 1;
}

static void set_deadline_ms(int ms) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    long total_ns = now.tv_nsec + (long)ms * 1000000L;
    deadline_ts.tv_sec  = now.tv_sec + total_ns / 1000000000L;
    deadline_ts.tv_nsec = total_ns % 1000000000L;
    timed_out = 0;
    check_ctr = 0;
}

static double elapsed_since(struct timespec *start) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (now.tv_sec - start->tv_sec) * 1000.0 +
           (now.tv_nsec - start->tv_nsec) / 1e6;
}

/* ========== Board Operations ========== */

static void board_clear(void) {
    memset(cells, 0, sizeof(cells));
    memset(nbr_counts, 0, sizeof(nbr_counts));
    memset(line_stone_count, 0, sizeof(line_stone_count));
    hist_count = 0;
    occ = 0;
    zhash = 0;
}

static void board_from_flat(const int *flat) {
    board_clear();
    for (int i = 0; i < CELLS; i++) {
        int v = flat[i];
        if (v == 0) continue;
        int p = (v == 1) ? BLACK : WHITE;
        cells[i] = p;
        occ++;
        zhash ^= ztable[i][(p == BLACK) ? 0 : 1];
        for (int j = 0; j < nbr_lens[i]; j++)
            nbr_counts[nbrs[i][j]]++;
        for (int j = 0; j < cell_nlines[i]; j++)
            line_stone_count[cell_lines[i][j]]++;
    }
}

static inline void board_place(int idx, int player) {
    cells[idx] = player;
    hist_stack[hist_count++] = idx;
    occ++;
    zhash ^= ztable[idx][(player == BLACK) ? 0 : 1];
    for (int j = 0; j < nbr_lens[idx]; j++)
        nbr_counts[nbrs[idx][j]]++;
    for (int j = 0; j < cell_nlines[idx]; j++)
        line_stone_count[cell_lines[idx][j]]++;
}

static inline void board_undo(void) {
    int idx = hist_stack[--hist_count];
    int p   = cells[idx];
    cells[idx] = EMPTY;
    occ--;
    zhash ^= ztable[idx][(p == BLACK) ? 0 : 1];
    for (int j = 0; j < nbr_lens[idx]; j++)
        nbr_counts[nbrs[idx][j]]--;
    for (int j = 0; j < cell_nlines[idx]; j++)
        line_stone_count[cell_lines[idx][j]]--;
}

static int get_candidates(int *out, int max_out) {
    if (occ == 0) {
        out[0] = (BS / 2) * BS + (BS / 2);
        return 1;
    }
    int n = 0;
    for (int i = 0; i < CELLS && n < max_out; i++)
        if (cells[i] == EMPTY && nbr_counts[i] > 0)
            out[n++] = i;
    return n;
}

/* ========== Win Detection ========== */

static inline int count_dir(int row, int col, int dr, int dc, int p) {
    int cnt = 0, r = row + dr, c = col + dc;
    while (r >= 0 && r < BS && c >= 0 && c < BS && cells[r * BS + c] == p) {
        cnt++; r += dr; c += dc;
    }
    return cnt;
}

static bool has_five(int idx, int p) {
    int r = idx / BS, c = idx % BS;
    for (int d = 0; d < 4; d++)
        if (1 + count_dir(r, c, DR[d], DC[d], p) + count_dir(r, c, -DR[d], -DC[d], p) >= 5)
            return true;
    return false;
}

/* ========== Pattern Matching ========== */

static inline char pchar(int v, int perspective) {
    if (v == EMPTY)       return '.';
    if (v == perspective)  return 'X';
    return 'O';
}

/* ---- Precomputed Lookup Tables for Pattern Matching ---- */
/* Encoding: '.' = 0, 'X' = 1, 'O' = 2 (base-3)
 * A window of W cells encodes as: c[0]*3^(W-1) + c[1]*3^(W-2) + ... + c[W-1]
 * Table sizes: 3^4=81, 3^5=243, 3^6=729
 */

#define LUT4_SIZE  81    /* 3^4 */
#define LUT5_SIZE  243   /* 3^5 */
#define LUT6_SIZE  729   /* 3^6 */

static int64_t lut4[LUT4_SIZE];   /* scores for 4-cell windows */
static int64_t lut5[LUT5_SIZE];   /* scores for 5-cell windows (excl. XXXXX) */
static int64_t lut6[LUT6_SIZE];   /* scores for 6-cell windows */
static int64_t lut5_five[LUT5_SIZE]; /* five-in-a-row score for 5-cell windows */

static inline int char_to_val(char ch) {
    if (ch == '.') return 0;
    if (ch == 'X') return 1;
    return 2; /* 'O' */
}

/* Encode a pattern string (known at init time) */
static int encode_pattern(const char *pat, int plen) {
    int key = 0;
    for (int i = 0; i < plen; i++)
        key = key * 3 + char_to_val(pat[i]);
    return key;
}


/* Build lookup tables at init time. For each possible window encoding,
 * check which patterns of that window size match and accumulate the score.
 */
static void init_lut(void) {
    /* 4-cell patterns: only ".XX." -> P_OPEN2 */
    memset(lut4, 0, sizeof(lut4));
    {
        int k = encode_pattern(".XX.", 4);
        lut4[k] += P_OPEN2;
    }

    /* 5-cell patterns (excluding XXXXX which needs special handling) */
    memset(lut5, 0, sizeof(lut5));
    memset(lut5_five, 0, sizeof(lut5_five));
    {
        /* Five-in-a-row (special: early return in original) */
        int k_five = encode_pattern("XXXXX", 5);
        lut5_five[k_five] = P_OPEN4 * 3;  /* per match */

        /* Simple four (5-char variants) */
        lut5[encode_pattern("XX.XX", 5)] += P_SIMP4;
        lut5[encode_pattern("X.XXX", 5)] += P_SIMP4;
        lut5[encode_pattern("XXX.X", 5)] += P_SIMP4;

        /* Open three (5-char) */
        lut5[encode_pattern(".XXX.", 5)] += P_OPEN3;

        /* Half-open three (5-char) */
        lut5[encode_pattern("OXXX.", 5)] += P_HALF3;
        lut5[encode_pattern(".XXXO", 5)] += P_HALF3;

        /* Open two (5-char) */
        lut5[encode_pattern(".X.X.", 5)] += P_OPEN2;

        /* Half-open two (5-char) */
        lut5[encode_pattern("OXX..", 5)] += P_HALF2;
        lut5[encode_pattern("..XXO", 5)] += P_HALF2;
        lut5[encode_pattern("OX.X.", 5)] += P_HALF2;
        lut5[encode_pattern(".X.XO", 5)] += P_HALF2;
    }

    /* 6-cell patterns */
    memset(lut6, 0, sizeof(lut6));
    {
        /* Open four */
        lut6[encode_pattern(".XXXX.", 6)] += P_OPEN4;

        /* Simple four (6-char variants) */
        lut6[encode_pattern("OXXXX.", 6)] += P_SIMP4;
        lut6[encode_pattern(".XXXXO", 6)] += P_SIMP4;

        /* Open three (6-char variants) */
        lut6[encode_pattern(".XX.X.", 6)] += P_OPEN3;
        lut6[encode_pattern(".X.XX.", 6)] += P_OPEN3;

        /* Half-open gapped three (6-char) */
        lut6[encode_pattern("OXX.X.", 6)] += P_HALF3;
        lut6[encode_pattern("OX.XX.", 6)] += P_HALF3;
        lut6[encode_pattern(".X.XXO", 6)] += P_HALF3;
        lut6[encode_pattern(".XX.XO", 6)] += P_HALF3;
    }
}


/* ---- Zero-copy score functions: work directly on cells[] indices ----
 * Convert cell value to base-3: EMPTY=0, own=1, opponent=2.
 * The line has virtual 'O' (opponent=2) sentinels at both ends. */


/* Score a vals[] array using precomputed LUT.
 * Three separate clean passes for each window size. */
static inline int64_t score_vals(const int *vals, int len) {
    /* Five-in-a-row check (merged with 5-cell pass for efficiency) */
    if (len >= 5) {
        int key = vals[0]*81 + vals[1]*27 + vals[2]*9 + vals[3]*3 + vals[4];
        if (__builtin_expect(lut5_five[key] != 0, 0)) {
            int fc = 1;
            for (int i = 1; i <= len - 5; i++) {
                key = (key - vals[i-1] * 81) * 3 + vals[i + 4];
                if (lut5_five[key]) fc++;
            }
            return (int64_t)fc * P_OPEN4 * 3;
        }
        /* Check rest of 5-windows for five-in-a-row */
        for (int i = 1; i <= len - 5; i++) {
            key = (key - vals[i-1] * 81) * 3 + vals[i + 4];
            if (__builtin_expect(lut5_five[key] != 0, 0)) {
                int fc = 1;
                for (int j = i + 1; j <= len - 5; j++) {
                    key = (key - vals[j-1] * 81) * 3 + vals[j + 4];
                    if (lut5_five[key]) fc++;
                }
                return (int64_t)fc * P_OPEN4 * 3;
            }
        }
    }

    int64_t s = 0;

    /* 6-cell windows */
    if (len >= 6) {
        int key = vals[0]*243 + vals[1]*81 + vals[2]*27 + vals[3]*9 + vals[4]*3 + vals[5];
        s += lut6[key];
        for (int i = 1; i <= len - 6; i++) {
            key = (key - vals[i-1] * 243) * 3 + vals[i + 5];
            s += lut6[key];
        }
    }

    /* 5-cell windows */
    if (len >= 5) {
        int key = vals[0]*81 + vals[1]*27 + vals[2]*9 + vals[3]*3 + vals[4];
        s += lut5[key];
        for (int i = 1; i <= len - 5; i++) {
            key = (key - vals[i-1] * 81) * 3 + vals[i + 4];
            s += lut5[key];
        }
    }

    /* 4-cell windows */
    if (len >= 4) {
        int key = vals[0]*27 + vals[1]*9 + vals[2]*3 + vals[3];
        s += lut4[key];
        for (int i = 1; i <= len - 4; i++) {
            key = (key - vals[i-1] * 27) * 3 + vals[i + 3];
            s += lut4[key];
        }
    }

    return s;
}

/* Score a precomputed Line directly from cells[], with 'O' sentinels.
 * This avoids building a char string entirely. */
static int64_t score_line_direct(const Line *line, int persp) {
    const int *idx = line->indices;
    int line_len = line->length;

    /* Build vals[] array: sentinel, cells, sentinel. Max = 19 + 2 = 21. */
    int vals[BS + 4];
    vals[0] = 2;  /* 'O' sentinel = opponent */
    for (int i = 0; i < line_len; i++) {
        int cv = cells[idx[i]];
        vals[i + 1] = (cv == EMPTY) ? 0 : (cv == persp) ? 1 : 2;
    }
    vals[line_len + 1] = 2;  /* 'O' sentinel */

    return score_vals(vals, line_len + 2);
}



/* Build perspective string for one direction through (row,col), tracking center position */
static int build_dir_str_center(int row, int col, int dr, int dc, int persp,
                                char *buf, int *center_pos) {
    int sr = row, sc = col;
    while (sr - dr >= 0 && sr - dr < BS && sc - dc >= 0 && sc - dc < BS) {
        sr -= dr; sc -= dc;
    }
    buf[0] = 'O';
    int len = 1, cr = sr, cc = sc;
    *center_pos = -1;
    while (cr >= 0 && cr < BS && cc >= 0 && cc < BS) {
        if (cr == row && cc == col) *center_pos = len;
        buf[len++] = pchar(cells[cr * BS + cc], persp);
        cr += dr; cc += dc;
    }
    buf[len++] = 'O';
    buf[len] = '\0';
    return len;
}

/* Count patterns that INCLUDE the center position (the played move) */
static int count_pat_centered(const char *text, int tlen, int center,
                              const char *pat, int plen) {
    int cnt = 0;
    for (int i = 0; i <= tlen - plen; i++) {
        if (i <= center && center < i + plen && memcmp(text + i, pat, plen) == 0)
            cnt++;
    }
    return cnt;
}

/* Count patterns through a specific move — only patterns containing that move */
static int count_pat_through(int idx, int player, const char **pats, const int *plens, int npats) {
    int row = idx / BS, col = idx % BS, total = 0;
    char buf[BS + 4];
    for (int d = 0; d < 4; d++) {
        int center_pos;
        int len = build_dir_str_center(row, col, DR[d], DC[d], player, buf, &center_pos);
        for (int p = 0; p < npats; p++)
            total += count_pat_centered(buf, len, center_pos, pats[p], plens[p]);
    }
    return total;
}

/* Pattern arrays */
static const char *PAT_OPEN4[]  = {".XXXX."};
static const int  PLEN_OPEN4[]  = {6};
static const int  NPAT_OPEN4    = 1;

static const char *PAT_SIMP4[]  = {"OXXXX.", ".XXXXO", "XX.XX", "X.XXX", "XXX.X"};
static const int  PLEN_SIMP4[]  = {6, 6, 5, 5, 5};
static const int  NPAT_SIMP4    = 5;

static const char *PAT_OPEN3[]  = {".XXX.", ".XX.X.", ".X.XX."};
static const int  PLEN_OPEN3[]  = {5, 6, 6};
static const int  NPAT_OPEN3    = 3;

/* ========== Evaluation ========== */

static int64_t evaluate_board(int player) {
    if (occ == 0) return 0;
    int64_t ps = 0, os = 0;
    for (int i = 0; i < n_lines; i++) {
        if (line_stone_count[i] == 0) continue; /* skip empty lines */
        ps += score_line_direct(&all_lines[i], player);
        os += score_line_direct(&all_lines[i], -player);
    }
    return ps - (int64_t)(os * P_OPP_SCALE);
}

static int64_t opening_bonus(int idx __attribute__((unused)), int row, int col, int player) {
    if (occ > 8) return 0;
    int center = BS / 2;
    int dr = abs(row - center), dc = abs(col - center);
    int lo = dr < dc ? dr : dc, hi = dr < dc ? dc : dr;
    int64_t bonus = 0;
    if (lo <= 3 && hi <= 3)
        bonus = (int64_t)(SHAPE_BONUS[lo][hi] * P_OPEN_SHAPE);
    /* Neighbour stone bonus */
    for (int ddr = -1; ddr <= 1; ddr++)
        for (int ddc = -1; ddc <= 1; ddc++) {
            if (ddr == 0 && ddc == 0) continue;
            int nr = row + ddr, nc = col + ddc;
            if (nr < 0 || nr >= BS || nc < 0 || nc >= BS) continue;
            int stone = cells[nr * BS + nc];
            if (stone == player)      bonus += P_OPEN_STONE;
            else if (stone == -player) bonus += P_OPEN_STONE / 2;
        }
    return bonus;
}

/* score_move: temp-place only (no hash/nbr update) for speed */
/* Score a direction with five-in-a-row detection merged in.
 * Returns score, sets *has_five_out=1 if XXXXX found. */
static inline int64_t score_dir_local_detect(int row, int col, int dr, int dc,
                                             int persp, int *has_five_out) {
    int vals[14];
    int n = 0;

    int back[5], nb = 0;
    {
        int cr = row - dr, cc = col - dc;
        while (nb < 5 && cr >= 0 && cr < BS && cc >= 0 && cc < BS) {
            int cv = cells[cr * BS + cc];
            back[nb++] = (cv == EMPTY) ? 0 : (cv == persp) ? 1 : 2;
            cr -= dr; cc -= dc;
        }
    }

    vals[n++] = 2;
    for (int i = nb - 1; i >= 0; i--)
        vals[n++] = back[i];
    vals[n++] = 1; /* center cell is always own stone (just placed) */
    {
        int cr = row + dr, cc = col + dc, fwd = 0;
        while (fwd < 5 && cr >= 0 && cr < BS && cc >= 0 && cc < BS) {
            int cv = cells[cr * BS + cc];
            vals[n++] = (cv == EMPTY) ? 0 : (cv == persp) ? 1 : 2;
            fwd++;
            cr += dr; cc += dc;
        }
    }
    vals[n++] = 2;

    /* Check for five-in-a-row */
    if (n >= 5) {
        int key5 = vals[0]*81 + vals[1]*27 + vals[2]*9 + vals[3]*3 + vals[4];
        if (lut5_five[key5]) { *has_five_out = 1; return 0; }
        for (int i = 1; i <= n - 5; i++) {
            key5 = (key5 - vals[i-1] * 81) * 3 + vals[i + 4];
            if (lut5_five[key5]) { *has_five_out = 1; return 0; }
        }
    }

    /* Score without five-in-a-row (already handled) */
    int64_t s = 0;
    if (n >= 6) {
        int key = vals[0]*243 + vals[1]*81 + vals[2]*27 + vals[3]*9 + vals[4]*3 + vals[5];
        s += lut6[key];
        for (int i = 1; i <= n - 6; i++) {
            key = (key - vals[i-1] * 243) * 3 + vals[i + 5];
            s += lut6[key];
        }
    }
    if (n >= 5) {
        int key = vals[0]*81 + vals[1]*27 + vals[2]*9 + vals[3]*3 + vals[4];
        s += lut5[key];
        for (int i = 1; i <= n - 5; i++) {
            key = (key - vals[i-1] * 81) * 3 + vals[i + 4];
            s += lut5[key];
        }
    }
    if (n >= 4) {
        int key = vals[0]*27 + vals[1]*9 + vals[2]*3 + vals[3];
        s += lut4[key];
        for (int i = 1; i <= n - 4; i++) {
            key = (key - vals[i-1] * 27) * 3 + vals[i + 3];
            s += lut4[key];
        }
    }
    return s;
}

static int64_t score_move_raw(int idx, int player) {
    if (cells[idx] != EMPTY) return LOSS_SCORE;
    cells[idx] = player;
    occ++;

    int row = idx / BS, col = idx % BS;
    int64_t s = 0;
    int found_five = 0;
    int n_fours = 0, n_open_threes = 0;  /* combo tracking */

    for (int d = 0; d < 4; d++) {
        int64_t dir_score = score_dir_local_detect(row, col, DR[d], DC[d], player, &found_five);
        if (found_five) {
            cells[idx] = EMPTY; occ--;
            return WIN_SCORE;
        }
        s += dir_score;
        /* Track combo threats per direction */
        if (dir_score >= P_OPEN4)       n_fours += 2;  /* open four = unstoppable */
        else if (dir_score >= P_SIMP4)  n_fours++;
        if (dir_score >= P_OPEN3 && dir_score < P_SIMP4) n_open_threes++;
    }

    /* Combo bonuses: multi-direction threats are devastating */
    if (n_fours >= 2)                          s += P_OPEN4 * 2;   /* double four = win */
    else if (n_fours >= 1 && n_open_threes >= 1) s += P_OPEN4;     /* four+three = win */
    else if (n_open_threes >= 2)               s += P_SIMP4 * 5;   /* double three = near win */

    int center = BS / 2;
    int cd = abs(row - center) + abs(col - center);
    int cb = BS - cd;
    if (cb > 0) s += (int64_t)cb * P_CENTER;

    s += opening_bonus(idx, row, col, player);

    cells[idx] = EMPTY; occ--;
    return s;
}

/* Cached wrapper: avoids recomputing score_move for identical board+move+player */
static int64_t score_move(int idx, int player) {
    uint64_t salt = (player == BLACK) ? 0xA5A5A5A5A5A5A5A5ULL : 0x5A5A5A5A5A5A5A5AULL;
    uint64_t h = zhash ^ salt ^ ztable[idx][0];
    SMCacheEntry *e = &sm_cache[h & SM_CACHE_MASK];
    if (e->zhash == zhash && e->move == idx && e->player == player)
        return e->score;
    int64_t s = score_move_raw(idx, player);
    e->zhash = zhash;
    e->move = idx;
    e->player = player;
    e->score = s;
    return s;
}

/* ========== Tactics ========== */

/* Check if a cell has any adjacent own stone (fast pre-filter for wins) */
static inline int has_adj_stone(int idx, int player) {
    int r = idx / BS, c = idx % BS;
    for (int d = 0; d < 4; d++) {
        int nr = r + DR[d], nc = c + DC[d];
        if (nr >= 0 && nr < BS && nc >= 0 && nc < BS && cells[nr * BS + nc] == player)
            return 1;
        nr = r - DR[d]; nc = c - DC[d];
        if (nr >= 0 && nr < BS && nc >= 0 && nc < BS && cells[nr * BS + nc] == player)
            return 1;
    }
    return 0;
}

/* Find all moves that win immediately (temp place) */
static int find_wins(int player, const int *cands, int nc, int *out) {
    int n = 0;
    for (int i = 0; i < nc; i++) {
        int m = cands[i];
        if (cells[m] != EMPTY) continue;
        /* Fast pre-filter: can't make five without adjacent own stone */
        if (!has_adj_stone(m, player)) continue;
        cells[m] = player;
        if (has_five(m, player)) out[n++] = m;
        cells[m] = EMPTY;
    }
    return n;
}

/* Analyze a move's threats (full place for accurate candidates) */
static MoveThreats analyze_move(int move, int player) {
    MoveThreats t = {0};
    board_place(move, player);

    if (has_five(move, player)) {
        t.wins_now = true;
        board_undo();
        return t;
    }

    t.open_fours   = count_pat_through(move, player, PAT_OPEN4, PLEN_OPEN4, NPAT_OPEN4);
    t.simple_fours = count_pat_through(move, player, PAT_SIMP4, PLEN_SIMP4, NPAT_SIMP4);
    t.open_threes  = count_pat_through(move, player, PAT_OPEN3, PLEN_OPEN3, NPAT_OPEN3);

    int cands[CELLS], nc = get_candidates(cands, CELLS);
    int tmp[CELLS];
    t.winning_replies = find_wins(player, cands, nc, tmp);
    t.opp_wins        = find_wins(-player, cands, nc, tmp);

    board_undo();
    return t;
}

/* Find fork moves (create ≥ 2 winning threats) */
static int find_forks(int player, const int *cands, int nc, int *out) {
    int n = 0;
    for (int i = 0; i < nc; i++) {
        int m = cands[i];
        if (cells[m] != EMPTY) continue;
        MoveThreats t = analyze_move(m, player);
        if (t.wins_now || t.opp_wins > 0) continue;
        if (t.winning_replies >= 2 || t.open_fours >= 2 || t.open_threes >= 2
            || (t.simple_fours >= 1 && t.open_threes >= 1))
            out[n++] = m;
    }
    return n;
}

/* Find forcing moves (create any immediate threat) */
static int find_forcing(int player, const int *cands, int nc, int *out) {
    int n = 0;
    for (int i = 0; i < nc; i++) {
        int m = cands[i];
        if (cells[m] != EMPTY) continue;
        MoveThreats t = analyze_move(m, player);
        if (t.wins_now) { out[n++] = m; continue; }
        if (t.opp_wins > 0) continue;
        if (t.open_fours > 0 || t.simple_fours > 0 ||
            t.open_threes > 0 || t.winning_replies >= 2)
            out[n++] = m;
    }
    return n;
}

/* Check if an already-placed stone is forcing */
static bool move_is_forcing(int idx, int player) {
    if (cells[idx] != player) return false;
    if (has_five(idx, player)) return true;
    if (count_pat_through(idx, player, PAT_OPEN4, PLEN_OPEN4, NPAT_OPEN4) > 0) return true;
    if (count_pat_through(idx, player, PAT_SIMP4, PLEN_SIMP4, NPAT_SIMP4) > 0) return true;
    if (count_pat_through(idx, player, PAT_OPEN3, PLEN_OPEN3, NPAT_OPEN3) > 0) return true;
    /* Check for 2+ winning replies */
    int cands[CELLS], nc = get_candidates(cands, CELLS);
    int tmp[CELLS];
    if (find_wins(player, cands, nc, tmp) >= 2) return true;
    return false;
}

/* ========== Move Ordering ========== */

static int cmp_scored(const void *a, const void *b) {
    int64_t sa = ((const ScoredMove *)a)->score;
    int64_t sb = ((const ScoredMove *)b)->score;
    if (sb > sa) return 1;
    if (sb < sa) return -1;
    return 0;
}

static int candidate_limit(int depth, int occupied_count) {
    if (occupied_count < 8) return 24;
    if (depth >= 8) return 18;
    if (depth >= 6) return 20;
    if (depth >= 4) return 16;
    if (depth >= 3) return 18;
    if (depth >= 2) return 20;
    return 14;
}

/* Full ordering: score_move attack + defense, with urgent tactical moves first */
static int ordered_candidates(int player, int limit, int ply, int pref, int *out) {
    int raw[CELLS];
    int nraw = get_candidates(raw, CELLS);
    if (nraw == 0) return 0;

    /* --- Urgent set: must-win and must-block moves (never pruned) --- */
    int urgent[CELLS], nu = 0;
    int is_urgent[CELLS];
    memset(is_urgent, 0, sizeof(is_urgent));

    /* Moves that win immediately for us */
    int wins[CELLS];
    int nw = find_wins(player, raw, nraw, wins);
    for (int i = 0; i < nw; i++) {
        if (!is_urgent[wins[i]]) {
            is_urgent[wins[i]] = 1;
            urgent[nu++] = wins[i];
        }
    }

    /* Moves that block opponent's immediate wins */
    int blocks[CELLS];
    int nb = find_wins(-player, raw, nraw, blocks);
    for (int i = 0; i < nb; i++) {
        if (!is_urgent[blocks[i]]) {
            is_urgent[blocks[i]] = 1;
            urgent[nu++] = blocks[i];
        }
    }

    /* Threat-aware defense: scan opponent stones for open threes/fours.
       Only at shallow ply (0-3) where candidate quality matters most.
       Deep nodes use the scored ordering which is usually good enough. */
    if (ply <= 3) {
        int opp = -player;
        char buf[BS + 4];
        for (int idx = 0; idx < CELLS && nu < 64; idx++) {
            if (cells[idx] != opp) continue;
            int row = idx / BS, col = idx % BS;
            for (int d = 0; d < 4; d++) {
                int center_pos;
                int len = build_dir_str_center(row, col, DR[d], DC[d], opp, buf, &center_pos);
                /* Check for opponent open threes and simple fours in this line */
                static const char *threat_pats[] = {".XXX.", ".XX.X.", ".X.XX.", "OXXXX.", ".XXXXO", "XX.XX", "X.XXX", "XXX.X"};
                static const int threat_lens[] = {5, 6, 6, 6, 6, 5, 5, 5};
                for (int p = 0; p < 8; p++) {
                    for (int pos = 0; pos <= len - threat_lens[p]; pos++) {
                        if (memcmp(buf + pos, threat_pats[p], threat_lens[p]) != 0) continue;
                        /* Found a threat — add empty cells within this pattern as blocks */
                        for (int k = 0; k < threat_lens[p]; k++) {
                            if (buf[pos + k] != '.') continue;
                            /* Map back to board coordinates */
                            int offset = (pos + k) - center_pos;
                            int br = row + offset * DR[d];
                            int bc = col + offset * DC[d];
                            if (br >= 0 && br < BS && bc >= 0 && bc < BS) {
                                int bidx = br * BS + bc;
                                if (cells[bidx] == EMPTY && !is_urgent[bidx]) {
                                    is_urgent[bidx] = 1;
                                    urgent[nu++] = bidx;
                                    if (nu >= 64) goto done_threats;
                                }
                            }
                        }
                    }
                }
            }
        }
        done_threats:;
    } /* end ply <= 3 */

    /* --- Score and sort all candidates --- */
    ScoredMove scored[CELLS];
    int sidx = (player == BLACK) ? 0 : 1;

    for (int i = 0; i < nraw; i++) {
        int m = raw[i];
        int64_t atk = score_move(m, player);
        int64_t def = score_move(m, -player);
        /* Additive scoring like hudson_bot: both attack and defense matter.
           Defense weighted 1.5x more (hudson uses 6:4 = 1.5x ratio). */
        int64_t total = atk + (int64_t)(def * P_DEF_MIX);
        total += hist_scores[sidx][m];
        if (m == pref) total += P_PREF_BONUS;
        if (ply < MAX_DEPTH * 2) {
            for (int k = 0; k < killer_cnt[ply] && k < MAX_KILLERS; k++)
                if (killer[ply][k] == m) { total += P_KILL_BONUS; break; }
        }
        scored[i].score = total;
        scored[i].move  = m;
    }

    qsort(scored, nraw, sizeof(ScoredMove), cmp_scored);

    /* --- Build output: urgent first, then scored (skip duplicates) --- */
    int n = 0;
    for (int i = 0; i < nu; i++)
        out[n++] = urgent[i];

    for (int i = 0; i < nraw && n < limit; i++) {
        if (!is_urgent[scored[i].move])
            out[n++] = scored[i].move;
    }

    return n;
}


/* Hybrid ordering: urgent moves (wins/blocks) are detected, but
 * non-urgent moves use lightweight scoring (no score_move calls). */
static int ordered_candidates_hybrid(int player, int limit, int ply, int pref, int *out) {
    int raw[CELLS];
    int nraw = get_candidates(raw, CELLS);
    if (nraw == 0) return 0;

    /* --- Urgent set: must-win and must-block moves (never pruned) --- */
    int urgent[CELLS], nu = 0;
    int is_urgent[CELLS];
    memset(is_urgent, 0, sizeof(is_urgent));

    int wins[CELLS];
    int nw = find_wins(player, raw, nraw, wins);
    for (int i = 0; i < nw; i++) {
        if (!is_urgent[wins[i]]) {
            is_urgent[wins[i]] = 1;
            urgent[nu++] = wins[i];
        }
    }

    int blocks[CELLS];
    int nb = find_wins(-player, raw, nraw, blocks);
    for (int i = 0; i < nb; i++) {
        if (!is_urgent[blocks[i]]) {
            is_urgent[blocks[i]] = 1;
            urgent[nu++] = blocks[i];
        }
    }

    /* --- Lightweight scoring for non-urgent candidates --- */
    ScoredMove scored[CELLS];
    int sidx = (player == BLACK) ? 0 : 1;
    int center = BS / 2;

    for (int i = 0; i < nraw; i++) {
        int m = raw[i];
        int64_t total = hist_scores[sidx][m];
        if (m == pref) total += P_PREF_BONUS;
        if (ply < MAX_DEPTH * 2) {
            for (int k = 0; k < killer_cnt[ply] && k < MAX_KILLERS; k++)
                if (killer[ply][k] == m) { total += P_KILL_BONUS; break; }
        }
        total += (int64_t)nbr_counts[m] * 100000;
        int r = m / BS, c = m % BS;
        total += (int64_t)(BS - abs(r - center) - abs(c - center)) * 1000;
        scored[i].score = total;
        scored[i].move  = m;
    }

    qsort(scored, nraw, sizeof(ScoredMove), cmp_scored);

    /* Build output: urgent first, then scored (skip duplicates) */
    int n = 0;
    for (int i = 0; i < nu; i++)
        out[n++] = urgent[i];

    for (int i = 0; i < nraw && n < limit; i++) {
        if (!is_urgent[scored[i].move])
            out[n++] = scored[i].move;
    }

    return n;
}

/* ========== TT ========== */

static inline uint64_t tt_key(int player, int last) {
    uint64_t k = zhash;
    if (player == WHITE) k ^= 0xDEADBEEFCAFEBABEULL;
    if (last >= 0) k ^= ztable[last][0] ^ 0x123456789ABCDEF0ULL;
    return k;
}

static TTEntry *tt_probe(uint64_t key) {
    TTEntry *e = &tt[key & TT_MASK];
    return (e->key == key) ? e : NULL;
}

static void tt_store(uint64_t key, int depth, int64_t score, int bound, int best) {
    TTEntry *e = &tt[key & TT_MASK];
    if (e->key == 0 || e->depth <= depth) {
        e->key = key; e->depth = depth; e->score = score;
        e->bound = bound; e->best_move = best;
    }
}

/* ========== Cutoff Recording ========== */

static void record_cutoff(int player, int move, int depth, int ply) {
    int sidx = (player == BLACK) ? 0 : 1;
    hist_scores[sidx][move] += (int64_t)depth * depth * P_HIST_SCALE;
    if (ply >= MAX_DEPTH * 2) return;
    int *k = killer[ply];
    int  kn = killer_cnt[ply];
    for (int i = 0; i < kn; i++) if (k[i] == move) return;
    if (kn < MAX_KILLERS) { k[kn] = move; killer_cnt[ply]++; }
    else { k[1] = k[0]; k[0] = move; }
}

/* ========== Forced Win Solver ========== */

static inline uint64_t pc_key(int attacker, int atk_left) {
    uint64_t k = zhash;
    if (attacker == WHITE) k ^= 0xFEEDFACEDEADC0DEULL;
    k ^= (uint64_t)(unsigned)atk_left * 0x517CC1B727220A95ULL;
    return k;
}

/* Best tactical choice among a set of moves */
static int best_tactical(int player, const int *moves, int n) {
    int best = moves[0];
    int64_t bs = score_move(best, player);
    for (int i = 1; i < n; i++) {
        int64_t s = score_move(moves[i], player);
        if (s > bs) { bs = s; best = moves[i]; }
    }
    return best;
}

/* Get forcing attack candidates for the solver */
static int solver_attack_cands(int attacker, int *out, int limit) {
    int cands[CELLS], nc = get_candidates(cands, CELLS);
    int seen[CELLS]; memset(seen, 0, sizeof(seen));
    int n = 0;

    /* 1. Winning moves */
    int wins[CELLS]; int nw = find_wins(attacker, cands, nc, wins);
    for (int i = 0; i < nw && n < limit; i++) {
        if (!seen[wins[i]]) { seen[wins[i]] = 1; out[n++] = wins[i]; }
    }
    /* 2. Fork moves */
    int forks[CELLS]; int nf = find_forks(attacker, cands, nc, forks);
    for (int i = 0; i < nf && n < limit; i++) {
        if (!seen[forks[i]]) { seen[forks[i]] = 1; out[n++] = forks[i]; }
    }
    /* 3. Forcing moves */
    int forc[CELLS]; int nfc = find_forcing(attacker, cands, nc, forc);
    for (int i = 0; i < nfc && n < limit; i++) {
        if (!seen[forc[i]]) { seen[forc[i]] = 1; out[n++] = forc[i]; }
    }
    return n;
}

/* Get defense candidates for the solver */
static int solver_defense_cands(int attacker, int atk_move, int *out, int limit) {
    int defender = -attacker;
    int cands[CELLS], nc = get_candidates(cands, CELLS);

    /* If defender can win immediately, only those */
    int wins[CELLS]; int nw = find_wins(defender, cands, nc, wins);
    if (nw > 0) {
        int n = nw < limit ? nw : limit;
        memcpy(out, wins, n * sizeof(int));
        return n;
    }

    /* Urgent: cells blocking attacker's threats + forks + forcing + near attack move */
    int seen[CELLS]; memset(seen, 0, sizeof(seen));
    int urgent[CELLS]; int nu = 0;

    /* Attacker's winning moves — must block these */
    int atk_wins[CELLS]; int naw = find_wins(attacker, cands, nc, atk_wins);
    for (int i = 0; i < naw; i++)
        if (!seen[atk_wins[i]]) { seen[atk_wins[i]] = 1; urgent[nu++] = atk_wins[i]; }

    /* Attacker's fork moves — must disrupt these */
    int atk_forks[CELLS]; int naf = find_forks(attacker, cands, nc, atk_forks);
    for (int i = 0; i < naf; i++)
        if (!seen[atk_forks[i]]) { seen[atk_forks[i]] = 1; urgent[nu++] = atk_forks[i]; }

    /* Attacker's forcing moves — should consider blocking */
    int atk_forc[CELLS]; int nafc = find_forcing(attacker, cands, nc, atk_forc);
    for (int i = 0; i < nafc; i++)
        if (!seen[atk_forc[i]]) { seen[atk_forc[i]] = 1; urgent[nu++] = atk_forc[i]; }

    /* Near attack move (radius 2) */
    int ar = atk_move / BS, ac = atk_move % BS;
    for (int dr = -2; dr <= 2; dr++)
        for (int dc = -2; dc <= 2; dc++) {
            int nr = ar + dr, nrc = ac + dc;
            if (nr < 0 || nr >= BS || nrc < 0 || nrc >= BS) continue;
            int idx = nr * BS + nrc;
            if (cells[idx] == EMPTY && !seen[idx]) {
                seen[idx] = 1; urgent[nu++] = idx;
            }
        }

    /* Combine: urgent first, then all other candidates */
    int n = 0;
    for (int i = 0; i < nu && n < limit; i++) out[n++] = urgent[i];
    for (int i = 0; i < nc && n < limit; i++) {
        if (!seen[cands[i]]) { seen[cands[i]] = 1; out[n++] = cands[i]; }
    }
    return n;
}

static int prove_forced_win(int attacker, int atk_left, int *first_move) {
    check_time();
    if (timed_out) { *first_move = -1; return 0; }
    s_solver_nodes++;

    /* Cache probe */
    uint64_t key = pc_key(attacker, atk_left);
    PCEntry *pe = &pc[key & PC_MASK];
    if (pe->key == key && pe->attacks_left == atk_left) {
        *first_move = pe->first_move;
        return pe->line_length;
    }

    int cands[CELLS], nc = get_candidates(cands, CELLS);

    /* Immediate wins */
    int wins[CELLS]; int nw = find_wins(attacker, cands, nc, wins);
    if (nw > 0) {
        int m = best_tactical(attacker, wins, nw);
        pe->key = key; pe->first_move = m; pe->line_length = 1; pe->attacks_left = atk_left;
        *first_move = m; return 1;
    }

    if (atk_left == 0 || occ >= CELLS) {
        pe->key = key; pe->first_move = -1; pe->line_length = 0; pe->attacks_left = atk_left;
        *first_move = -1; return 0;
    }

    int attacks[64]; int na = solver_attack_cands(attacker, attacks, 64);
    if (na == 0) {
        pe->key = key; pe->first_move = -1; pe->line_length = 0; pe->attacks_left = atk_left;
        *first_move = -1; return 0;
    }

    for (int a = 0; a < na; a++) {
        if (timed_out) break;
        board_place(attacks[a], attacker);

        if (has_five(attacks[a], attacker)) {
            board_undo();
            pe->key = key; pe->first_move = attacks[a]; pe->line_length = 1; pe->attacks_left = atk_left;
            *first_move = attacks[a]; return 1;
        }

        int defs[64]; int nd = solver_defense_cands(attacker, attacks[a], defs, 48);
        if (nd == 0) { board_undo(); continue; }

        int all_fail = 1, max_cont = 0;
        for (int di = 0; di < nd; di++) {
            if (timed_out) { all_fail = 0; break; }
            board_place(defs[di], -attacker);

            if (has_five(defs[di], -attacker)) {
                board_undo(); all_fail = 0; break;
            }

            int sub_first;
            int sub_len = prove_forced_win(attacker, atk_left - 1, &sub_first);
            board_undo();

            if (sub_len == 0) { all_fail = 0; break; }
            if (sub_len > max_cont) max_cont = sub_len;
        }

        board_undo();

        if (all_fail) {
            int ll = 1 + max_cont;
            pe->key = key; pe->first_move = attacks[a]; pe->line_length = ll; pe->attacks_left = atk_left;
            *first_move = attacks[a]; return ll;
        }
    }

    pe->key = key; pe->first_move = -1; pe->line_length = 0; pe->attacks_left = atk_left;
    *first_move = -1; return 0;
}

/* ========== VCF Search (Victory by Continuous Fours) ========== */

/* Find the single blocking cell for a four at 'four_move' by player.
   Returns the block index, or -1 if no single block exists. */
static int find_four_block(int four_move, int player) {
    int row = four_move / BS, col = four_move % BS;
    for (int d = 0; d < 4; d++) {
        int cnt_fwd = count_dir(row, col, DR[d], DC[d], player);
        int cnt_bwd = count_dir(row, col, -DR[d], -DC[d], player);
        int total = 1 + cnt_fwd + cnt_bwd;
        if (total >= 4) {
            /* Find the empty cell(s) that extend this to 5 */
            int er = row + DR[d] * (cnt_fwd + 1), ec = col + DC[d] * (cnt_fwd + 1);
            int sr = row - DR[d] * (cnt_bwd + 1), sc = col - DC[d] * (cnt_bwd + 1);
            int block1 = -1, block2 = -1;
            if (er >= 0 && er < BS && ec >= 0 && ec < BS && cells[er*BS+ec] == EMPTY)
                block1 = er * BS + ec;
            if (sr >= 0 && sr < BS && sc >= 0 && sc < BS && cells[sr*BS+sc] == EMPTY)
                block2 = sr * BS + sc;
            if (total == 4) {
                /* Simple four: exactly one empty cell completes it */
                if (block1 >= 0 && block2 < 0) return block1;
                if (block2 >= 0 && block1 < 0) return block2;
                /* Open four: two blocks — this is already a win, not a simple four */
                if (block1 >= 0 && block2 >= 0) return -1;
            }
        }
    }
    /* Check for gapped fours: XX.XX, X.XXX, XXX.X */
    for (int d = 0; d < 4; d++) {
        for (int offset = -4; offset <= 0; offset++) {
            int gap = -1, stones = 0;
            int valid = 1;
            for (int k = 0; k < 5; k++) {
                int r = row + DR[d] * (offset + k);
                int c = col + DC[d] * (offset + k);
                if (r < 0 || r >= BS || c < 0 || c >= BS) { valid = 0; break; }
                int idx = r * BS + c;
                if (cells[idx] == player) stones++;
                else if (cells[idx] == EMPTY) { if (gap >= 0) { valid = 0; break; } gap = idx; }
                else { valid = 0; break; }
            }
            if (valid && stones == 4 && gap >= 0) {
                /* This window has 4 stones + 1 gap = gapped four. Block = fill the gap */
                return gap;
            }
        }
    }
    return -1;
}

/* Check max consecutive group size for a player.
 * Returns the length of the longest consecutive group.
 * Used to decide VCF eligibility and depth. */
static int max_consecutive(int player) {
    int best = 0;
    for (int i = 0; i < CELLS; i++) {
        if (cells[i] != player) continue;
        int r = i / BS, c = i % BS;
        for (int d = 0; d < 4; d++) {
            int cnt = 1 + count_dir(r, c, DR[d], DC[d], player)
                        + count_dir(r, c, -DR[d], -DC[d], player);
            if (cnt > best) best = cnt;
            if (best >= 4) return best;  /* early exit: max useful value */
        }
    }
    return best;
}

/* VCF: search for a win by continuous fours. Returns first move or -1. */
static int vcf_search(int attacker, int max_depth) {
    if (max_depth <= 0) return -1;

    int cands[CELLS], nc = get_candidates(cands, CELLS);

    /* Find all moves that create a four for attacker */
    for (int i = 0; i < nc; i++) {
        int move = cands[i];
        if (cells[move] != EMPTY) continue;

        board_place(move, attacker);

        if (has_five(move, attacker)) {
            board_undo();
            return move;  /* Immediate win */
        }

        /* Check if this creates a four (opponent has exactly 1 forced block) */
        int block = find_four_block(move, attacker);
        if (block == -1) {
            /* find_four_block returns -1 for open fours (.XXXX.) —
               two open ends means unstoppable, this is a VCF win */
            int row = move / BS, col = move % BS;
            for (int d = 0; d < 4; d++) {
                int cnt_fwd = count_dir(row, col, DR[d], DC[d], attacker);
                int cnt_bwd = count_dir(row, col, -DR[d], -DC[d], attacker);
                int total = 1 + cnt_fwd + cnt_bwd;
                if (total >= 4) {
                    /* Check both ends are open */
                    int er = row + DR[d] * (cnt_fwd + 1), ec = col + DC[d] * (cnt_fwd + 1);
                    int sr = row - DR[d] * (cnt_bwd + 1), sc = col - DC[d] * (cnt_bwd + 1);
                    int open1 = (er >= 0 && er < BS && ec >= 0 && ec < BS && cells[er*BS+ec] == EMPTY);
                    int open2 = (sr >= 0 && sr < BS && sc >= 0 && sc < BS && cells[sr*BS+sc] == EMPTY);
                    if (open1 && open2) {
                        board_undo();
                        return move;  /* Open four is unstoppable */
                    }
                }
            }
        }
        if (block >= 0) {
            /* Attacker created a four. Defender must block. */
            board_place(block, -attacker);

            if (!has_five(block, -attacker)) {
                /* Defender blocked but didn't win. Continue VCF. */
                int deeper = vcf_search(attacker, max_depth - 1);
                if (deeper >= 0) {
                    board_undo();  /* undo block */
                    board_undo();  /* undo move */
                    return move;
                }
            }

            board_undo();  /* undo block */
        }

        board_undo();  /* undo move */
    }
    return -1;
}

/* ========== Tactical Move Picker ========== */

static int pick_tactical(int player) {
    int cands[CELLS], nc = get_candidates(cands, CELLS);
    if (nc == 1) return cands[0];

    /* Instant wins */
    int wins[CELLS]; int nw = find_wins(player, cands, nc, wins);
    if (nw > 0) return best_tactical(player, wins, nw);

    /* Forced blocks — opponent about to win. MUST block even if the
       main search's candidate list might miss it. */
    int blocks[CELLS]; int nb = find_wins(-player, cands, nc, blocks);
    if (nb > 0) return best_tactical(player, blocks, nb);

    /* Forks removed from fast-path: false positives from pattern counting
       were causing depth=0 garbage moves. Let the main search handle forks. */

    return -1;
}

/* ========== Negamax with PVS + LMR ========== */

static int64_t negamax(int depth, int64_t alpha, int64_t beta,
                       int player, int ext_left, int ply)
{
    check_time();
    if (timed_out) return 0;
    s_nodes++;

    int last = (hist_count > 0) ? hist_stack[hist_count - 1] : -1;

    /* Opponent just won? */
    if (last >= 0 && has_five(last, -player))
        return LOSS_SCORE - depth;

    /* Threat extension */
    if (depth == 0 && ext_left > 0 && last >= 0 && move_is_forcing(last, -player)) {
        depth = 1; ext_left--; s_threat_ext++;
    }

    /* Leaf */
    if (depth == 0 || occ >= CELLS) {
        int64_t eval = evaluate_board(player);
        /* VCF at leaves DISABLED — produces false positives that cause
           the engine to think it's winning when it's not. The root solver
           handles real forced wins; leaf eval should be honest. */
        return eval;
    }

    /* TT probe */
    uint64_t key = tt_key(player, last);
    TTEntry *te = tt_probe(key);
    int64_t orig_a = alpha, orig_b = beta;
    int pref_move = -1;

    if (te && te->depth >= depth) {
        s_tt_hits++;
        if (te->bound == TT_EXACT) return te->score;
        if (te->bound == TT_LOWER && te->score > alpha) alpha = te->score;
        if (te->bound == TT_UPPER && te->score < beta)  beta  = te->score;
        if (alpha >= beta) return te->score;
    }
    if (te) pref_move = te->best_move;

    int moves[64];
    int lim = candidate_limit(depth, occ);
    /* ALWAYS use full ordering. Hybrid/light ordering at shallow depths
     * has been proven to miss critical defenses and cause losses. */
    int nm = ordered_candidates(player, lim, ply, pref_move, moves);
    if (nm == 0) return 0;

    int64_t best = NEG_INF;
    int best_move = -1;

    for (int i = 0; i < nm; i++) {
        check_time();
        if (timed_out) break;
        board_place(moves[i], player);

        int64_t sc;
        int is_killer = 0;
        if (ply < MAX_DEPTH * 2)
            for (int k = 0; k < killer_cnt[ply]; k++)
                if (killer[ply][k] == moves[i]) { is_killer = 1; break; }

        if (i == 0) {
            sc = -negamax(depth - 1, -beta, -alpha, -player, ext_left, ply + 1);
        } else {
            /* Guarded LMR: reduce LATE non-killer non-TT moves at depth >= 4 */
            int reduce = (i >= 6 && depth >= 4 && !is_killer && moves[i] != pref_move) ? 1 : 0;
            sc = -negamax(depth - 1 - reduce, -alpha - 1, -alpha, -player, ext_left, ply + 1);
            if (!timed_out && sc > alpha) {
                sc = -negamax(depth - 1, -beta, -alpha, -player, ext_left, ply + 1);
            }
        }

        board_undo();
        if (timed_out) break;

        if (sc > best) { best = sc; best_move = moves[i]; }
        if (sc > alpha) alpha = sc;
        if (alpha >= beta) {
            s_cutoffs++;
            record_cutoff(player, moves[i], depth, ply);
            break;
        }
    }

    if (!timed_out && best_move >= 0) {
        int bound = TT_EXACT;
        if (best <= orig_a) bound = TT_UPPER;
        else if (best >= orig_b) bound = TT_LOWER;
        tt_store(key, depth, best, bound, best_move);
    }
    return best;
}

/* ========== Search Root ========== */

static int64_t search_root(int player, int depth,
                           int64_t alpha, int64_t beta,
                           int *best_out)
{
    int last = (hist_count > 0) ? hist_stack[hist_count - 1] : -1;
    uint64_t key = tt_key(player, last);
    TTEntry *te = tt_probe(key);
    int pref = te ? te->best_move : -1;

    int moves[64];
    int nm = ordered_candidates(player, candidate_limit(depth, occ), 0, pref, moves);
    int64_t best = NEG_INF;
    *best_out = (nm > 0) ? moves[0] : -1;

    for (int i = 0; i < nm; i++) {
        check_time();
        if (timed_out) break;
        board_place(moves[i], player);

        int64_t sc;
        if (i == 0) {
            sc = -negamax(depth - 1, -beta, -alpha, -player, THREAT_EXT, 1);
        } else {
            /* PVS only, no LMR */
            sc = -negamax(depth - 1, -alpha - 1, -alpha, -player, THREAT_EXT, 1);
            if (!timed_out && sc > alpha && sc < beta) {
                sc = -negamax(depth - 1, -beta, -alpha, -player, THREAT_EXT, 1);
            }
        }

        board_undo();
        if (timed_out) break;

        if (sc > best) { best = sc; *best_out = moves[i]; }
        if (sc > alpha) alpha = sc;
        if (alpha >= beta) break;
    }
    return best;
}

/* ========== Iterative Deepening ========== */

static void iterative_deepening(int player, int *out_move, int64_t *out_score, int *out_depth) {
    int moves[64];
    int nm = ordered_candidates(player, ROOT_CANDIDATES, 0, -1, moves);
    if (nm == 0) {
        int c = BS / 2;
        *out_move = c * BS + c; *out_score = 0; *out_depth = 0;
        return;
    }

    int best_move = moves[0];
    int64_t best_score = score_move(best_move, player);
    int comp_depth = 0;
    int64_t asp_window = 100000;

    for (int d = 1; d <= MAX_DEPTH; d++) {
        check_time();
        if (timed_out) break;

        int64_t a, b;
        int mv = -1;
        int64_t sc;

        if (d <= 1 || best_score <= LOSS_SCORE || best_score >= WIN_SCORE) {
            sc = search_root(player, d, NEG_INF, POS_INF, &mv);
        } else {
            a = best_score - asp_window;
            b = best_score + asp_window;
            sc = search_root(player, d, a, b, &mv);
            if (!timed_out && (sc <= a || sc >= b)) {
                sc = search_root(player, d, NEG_INF, POS_INF, &mv);
            }
        }

        if (timed_out) break;
        if (mv >= 0) {
            best_move  = mv;
            best_score = sc;
            comp_depth = d;
        }
        /* Never early-break on WIN_SCORE from the main search.
           False wins from limited candidates are the #1 cause of losses.
           Only the forced-win solver (which runs before this) can be trusted
           for win declarations. Let iterative deepening verify/refute. */
    }

    *out_move  = best_move;
    /* With threat-aware candidates at ply 0-3, false wins are rare.
       Only clamp actual WIN/LOSS_SCORE — let high positional scores through. */
    if (best_score >= WIN_SCORE)         best_score = WIN_SCORE - 1;
    else if (best_score <= LOSS_SCORE)   best_score = LOSS_SCORE + 1;
    *out_score = best_score;
    *out_depth = comp_depth;
}

/* ========== Top-Level Analyze ========== */

static void do_analyze(int player, int time_ms, EngineResult *res) {
    struct timespec start;
    clock_gettime(CLOCK_MONOTONIC, &start);
    set_deadline_ms(time_ms);

    s_nodes = 0; s_tt_hits = 0; s_cutoffs = 0;
    s_threat_ext = 0; s_solver_nodes = 0; s_depth = 0;

    /* 1. Tactical fast-path */
    int tact = pick_tactical(player);
    if (tact >= 0) {
        int64_t tact_score = score_move(tact, player);
        MoveThreats t = analyze_move(tact, player);

        int fw_in = 0;
        if (tact_score >= WIN_SCORE || t.winning_replies >= 2 ||
            t.open_fours > 0 || t.open_threes >= 2) {
            int fm;
            int fl = prove_forced_win(player, THREAT_DEPTH, &fm);
            if (fl > 0 && fl <= 5 && fm >= 0 && !timed_out) fw_in = fl;
        }

        res->row = tact / BS;
        res->col = tact % BS;
        res->score = tact_score;
        res->depth = 0;
        res->nodes = s_nodes;
        res->forced_win_in = fw_in;
        res->elapsed_ms = elapsed_since(&start);
        res->tt_hits = s_tt_hits;
        res->beta_cutoffs = s_cutoffs;
        return;
    }

    /* 2. Forced win solver (45% time budget, max 7 seconds) */
    {
        double remain = time_ms - elapsed_since(&start);
        int solver_ms = (int)(remain * 0.20);
        if (solver_ms > 2000) solver_ms = 2000;
        if (solver_ms > 10) {
            set_deadline_ms(solver_ms);
            memset(pc, 0, PC_SIZE * sizeof(PCEntry));

            int fm;
            int fl = prove_forced_win(player, THREAT_DEPTH, &fm);
            /* Only trust solver if it completed without timeout AND
               the forced win is short (≤5 moves). Long "forced" wins
               are unreliable due to limited defense candidates. */
            if (fl > 0 && fl <= 5 && fm >= 0 && !timed_out) {
                res->row = fm / BS;
                res->col = fm % BS;
                res->score = WIN_SCORE - fl;
                res->depth = 0;
                res->nodes = s_nodes;
                res->forced_win_in = fl;
                res->elapsed_ms = elapsed_since(&start);
                res->tt_hits = s_tt_hits;
                res->beta_cutoffs = s_cutoffs;
                return;
            }
        }
    }

    /* 3. Main search: use remaining time */
    {
        double remain = time_ms - elapsed_since(&start);
        if (remain < 50) remain = 50;
        set_deadline_ms((int)remain);

        int mv; int64_t sc; int dep;
        iterative_deepening(player, &mv, &sc, &dep);

        res->row = mv / BS;
        res->col = mv % BS;
        res->score = sc;
        res->depth = dep;
        res->nodes = s_nodes;
        res->forced_win_in = 0;
        res->elapsed_ms = elapsed_since(&start);
        res->tt_hits = s_tt_hits;
        res->beta_cutoffs = s_cutoffs;
    }
}

/* ========== Exported Functions ========== */

void engine_init(void) {
    init_zobrist();
    init_neighbours();
    init_lines();
    init_lut();
    tt = (TTEntry *)calloc(TT_SIZE, sizeof(TTEntry));
    pc = (PCEntry *)calloc(PC_SIZE, sizeof(PCEntry));
}

void engine_reset(void) {
    if (tt) memset(tt, 0, TT_SIZE * sizeof(TTEntry));
    if (pc) memset(pc, 0, PC_SIZE * sizeof(PCEntry));
    memset(hist_scores, 0, sizeof(hist_scores));
    memset(killer_cnt, 0, sizeof(killer_cnt));
    memset(sm_cache, 0, sizeof(sm_cache));
}

void engine_analyze(const int *board_flat, int player_raw, int time_ms,
                    EngineResult *result)
{
    int player = (player_raw == 1) ? BLACK : WHITE;
    board_from_flat(board_flat);
    do_analyze(player, time_ms, result);
}
