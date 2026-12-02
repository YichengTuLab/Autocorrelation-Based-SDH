// acs.c -- Autocorrelation-Based Spatial Distance Histogram (ACS).
//
// Reference implementation for the paper's frequency-space SDH algorithms.
// One binary computes a d-dimensional spatial distance histogram by three
// interchangeable methods, selectable at runtime:
//
//   dualtree : Dual-Tree             (spatial-index baseline)
//   autocorr : Basic ACS             (one leaf-level FFT)
//   ring     : Ring Enumeration (RE) (row-wise shell traversal; main method)
//
// Dimensionality d = 1..4 via --dim D. Each method runs in exact (approx=0) or
// approximate (approx=1) mode. Input points are either generated internally
// (uniform i.i.d., fixed seed) or read from a whitespace-separated coordinate
// file given in the RDF_INPUT environment variable (first D numeric columns per
// line after RDF_SKIP_COLS leading columns; '#' lines ignored; the first N lines
// are used; coordinates are scaled uniformly into the unit cube). With
// --data-units the bin width / --bin-scheme / --bin-edges are in the file's units.
//
// Build:
//   gcc -O3 -fopenmp acs.c -o acs -lfftw3 -lfftw3_omp -lm
//   (or simply `make` from the repository root)
//
// Build with -DNO_INNER_STATS to disable the inner per-pair counter.
//
// See ../README.md for the full command-line interface and reproduction steps.

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <sys/time.h>
#include <stdint.h>
#include <omp.h>
#include <complex.h>
#include <fftw3.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(__AVX__) || defined(__SSE2__)
#include <immintrin.h>
#endif

// ============================================================================
// COMPILE-TIME LIMITS
// ============================================================================

#define MAX_DIM 4
static double g_data_scale = 1.0;   // scaled units per data unit (RDF_INPUT), 1 for generated points

// Runtime dimensionality; set once in main from --dim D (default 2).
static int g_dim = 2;

// ============================================================================
// TIMING UTILITIES
// ============================================================================

double get_wall_time(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

void print_time(const char *label, double seconds) {
    if (seconds < 1.0) {
        printf("  %-35s %.3f ms\n", label, seconds * 1000.0);
    } else if (seconds < 60.0) {
        printf("  %-35s %.3f s\n", label, seconds);
    } else {
        int minutes = (int)(seconds / 60);
        double rem  = seconds - minutes * 60;
        printf("  %-35s %d min %.2f s\n", label, minutes, rem);
    }
}

// ============================================================================
// POINT (fixed-size POD, D <= MAX_DIM)
// ============================================================================

typedef struct {
    double x[MAX_DIM];
} Point;

// ============================================================================
// N-DIMENSIONAL TREE NODE
// ============================================================================
//
// Generalization of QuadNode.  Each internal node has 2^D children, indexed
// by a D-bit number whose bit k selects the high half along axis k.
//
// IMPORTANT: at D=2 we preserve the existing 2D child ordering exactly so
// histograms match rdf_MP-29.c byte-for-byte.  The 2D code uses:
//   bit 0 = (x >= mid)   (1 = right half)
//   bit 1 = (y <  mid)   (1 = bottom half, i.e. y FLIPPED)
// At D>=3 we use the natural ordering: bit k = (x[k] >= mid[k]).
// We funnel everything through nD_child_index_for_point() so the convention
// is in one place.

#define MAX_CHILDREN (1 << MAX_DIM)   // = 16 at MAX_DIM=4

typedef struct TreeNode {
    double lo[MAX_DIM], hi[MAX_DIM];
    int count;
    int level;
    Point *points;                 // valid only at leaves; into compacted buffer
    long long foff;                // offset of this leaf's points in the float SoA copies (LEAF_LOOP_VEC)
    struct TreeNode *children[MAX_CHILDREN];
    int is_leaf;
} TreeNode;

// Float SoA copies of the compacted leaf points (one array per axis), used by
// the vectorised leaf loop (-DLEAF_LOOP_VEC). Filled by compact_leaf_points.
static float *g_leaf_f[MAX_DIM] = {0};

// Compute the child index for point p inside this node, using the convention
// that depends on g_dim.
static inline int nD_child_index_for_point(const TreeNode *node, Point p) {
    int idx = 0;
    if (g_dim == 2) {
        // Preserve the 2D quirk: bit 0 = (x>=mid_x), bit 1 = (y<mid_y).
        double mid_x = 0.5 * (node->lo[0] + node->hi[0]);
        double mid_y = 0.5 * (node->lo[1] + node->hi[1]);
        if (p.x[0] >= mid_x) idx |= 1;
        if (p.x[1] <  mid_y) idx |= 2;
        return idx;
    }
    // Natural ordering: bit k set iff x[k] >= mid[k].
    for (int k = 0; k < g_dim; k++) {
        double mid_k = 0.5 * (node->lo[k] + node->hi[k]);
        if (p.x[k] >= mid_k) idx |= (1 << k);
    }
    return idx;
}

// Set the lo/hi box of child `idx` of `parent`, using the same convention.
static inline void nD_set_child_box(const TreeNode *parent, int idx,
                                    double *child_lo, double *child_hi) {
    if (g_dim == 2) {
        double mid_x = 0.5 * (parent->lo[0] + parent->hi[0]);
        double mid_y = 0.5 * (parent->lo[1] + parent->hi[1]);
        // bit 0: 0 -> [lo_x, mid_x], 1 -> [mid_x, hi_x]
        // bit 1: 0 -> [mid_y, hi_y], 1 -> [lo_y, mid_y]   (FLIPPED)
        if ((idx & 1) == 0) { child_lo[0] = parent->lo[0]; child_hi[0] = mid_x; }
        else                { child_lo[0] = mid_x;          child_hi[0] = parent->hi[0]; }
        if ((idx & 2) == 0) { child_lo[1] = mid_y;          child_hi[1] = parent->hi[1]; }
        else                { child_lo[1] = parent->lo[1];  child_hi[1] = mid_y; }
        return;
    }
    for (int k = 0; k < g_dim; k++) {
        double mid_k = 0.5 * (parent->lo[k] + parent->hi[k]);
        if (((idx >> k) & 1) == 0) {
            child_lo[k] = parent->lo[k];
            child_hi[k] = mid_k;
        } else {
            child_lo[k] = mid_k;
            child_hi[k] = parent->hi[k];
        }
    }
}

// ============================================================================
// STATISTICS (unchanged from 2D)
// ============================================================================

typedef struct {
    long long exact_distance_computations;
    long long pruned_pairs;
    long long leaf_comparisons;
    long long prune_operations;
    long long displacement_distance_calls;
    long long coarse_resolved_pairs;
} Statistics;

#ifdef NO_INNER_STATS
  #define STAT_INNER_INC(field) ((void)0)
#else
  #define STAT_INNER_INC(field) ((field)++)
#endif

// ============================================================================
// METHOD ENUM
// ============================================================================

typedef enum {
    METHOD_DUALTREE      = 0,
    METHOD_AUTOCORR      = 1,
    METHOD_RINGWALK      = 2,   // exact: FFT bulk counting + boundary correction (nD)
    METHOD_AUTOCORR_RING = 4
} ComputeMethod;

// File-scope flag for approximate-mode heuristic distribution.
int g_approx_mode = 0;

// Whether leaf point arrays were compacted into one buffer (so free_tree must
// NOT free per-leaf arrays — main frees the single buffer).  When compaction
// is skipped (approx mode), each leaf owns its own malloc'd array and
// free_tree must free it.
int g_leaves_compacted = 0;


// Use the k-d (alternating single-axis cut) coarse pyramid instead of the
// octree pyramid.  Set via --kd or RDF_KD=1.  Octree remains the default.
int g_use_kd = 0;

// Global counter for displacement-distance-range calls (informational).
static long long g_displacement_distance_calls = 0;

// ============================================================================
// Forward declarations of utilities used early.
// ============================================================================

int  compute_tree_depth(int n_points, double avg_points_per_leaf);


// ============================================================================
// TREE DEPTH FROM AVERAGE LEAF SIZE
// ============================================================================
//
// In nD, each subdivision splits ONE cell into 2^D, so the number of leaves
// at depth L is (2^D)^L = 2^(L*D).  Choose L so 2^(L*D) ~= n_points / avg.

int compute_tree_depth(int n_points, double avg_points_per_leaf) {
    if (avg_points_per_leaf <= 0.0 || n_points <= 0) return 0;
    double ratio = (double)n_points / avg_points_per_leaf;
    // depth such that (2^D)^depth >= ratio, i.e. depth >= log(ratio)/(D*log2).
    double depth_d = log(ratio) / (g_dim * log(2.0));
    int depth = (int)ceil(depth_d);
    if (depth < 1) depth = 1;
    if (depth > 30) depth = 30;
    return depth;
}

// ============================================================================
// TREE CONSTRUCTION
// ============================================================================

TreeNode* create_node(const double *lo, const double *hi, int level) {
    TreeNode *node = (TreeNode*)malloc(sizeof(TreeNode));
    for (int k = 0; k < g_dim; k++) {
        node->lo[k] = lo[k];
        node->hi[k] = hi[k];
    }
    // Pad unused axes to zero so we never read uninitialized memory.
    for (int k = g_dim; k < MAX_DIM; k++) {
        node->lo[k] = 0.0;
        node->hi[k] = 0.0;
    }
    node->count = 0;
    node->level = level;
    node->points = NULL;
    node->is_leaf = 1;
    for (int i = 0; i < MAX_CHILDREN; i++) node->children[i] = NULL;
    return node;
}

void subdivide(TreeNode *node) {
    int nchild = 1 << g_dim;
    int child_level = node->level + 1;
    for (int idx = 0; idx < nchild; idx++) {
        double child_lo[MAX_DIM], child_hi[MAX_DIM];
        for (int k = 0; k < MAX_DIM; k++) { child_lo[k] = 0.0; child_hi[k] = 0.0; }
        nD_set_child_box(node, idx, child_lo, child_hi);
        node->children[idx] = create_node(child_lo, child_hi, child_level);
    }
    node->is_leaf = 0;
}

void build_tree_to_depth(TreeNode *node, int target_depth) {
    if (node->level >= target_depth) return;
    subdivide(node);
    int nchild = 1 << g_dim;
    for (int i = 0; i < nchild; i++) {
        if (node->children[i]) build_tree_to_depth(node->children[i], target_depth);
    }
}

void insert_point(TreeNode *node, Point p) {
    node->count++;
    if (node->is_leaf) {
        node->points = (Point*)realloc(node->points, node->count * sizeof(Point));
        node->points[node->count - 1] = p;
    } else {
        int idx = nD_child_index_for_point(node, p);
        insert_point(node->children[idx], p);
    }
}

// ============================================================================
// TREE ANALYSIS
// ============================================================================

int get_max_depth(TreeNode *node) {
    if (!node || node->is_leaf) return node ? node->level : 0;
    int max_child = 0;
    int nchild = 1 << g_dim;
    for (int i = 0; i < nchild; i++) {
        if (node->children[i]) {
            int d = get_max_depth(node->children[i]);
            if (d > max_child) max_child = d;
        }
    }
    return max_child;
}

void get_tree_stats(TreeNode *node, int *total_nodes, int *leaf_nodes,
                    int *max_leaf_size, int *min_leaf_size) {
    if (!node) return;
    (*total_nodes)++;
    if (node->is_leaf) {
        (*leaf_nodes)++;
        if (node->count > *max_leaf_size) *max_leaf_size = node->count;
        if (*min_leaf_size < 0 || node->count < *min_leaf_size) *min_leaf_size = node->count;
    } else {
        int nchild = 1 << g_dim;
        for (int i = 0; i < nchild; i++)
            get_tree_stats(node->children[i], total_nodes, leaf_nodes,
                           max_leaf_size, min_leaf_size);
    }
}

// ============================================================================
// COLLECT LEAF NODES
// ============================================================================

void collect_leaf_nodes(TreeNode *node, TreeNode ***leaves, int *count, int *capacity) {
    if (!node) return;
    if (node->is_leaf) {
        if (*count >= *capacity) {
            *capacity *= 2;
            *leaves = (TreeNode**)realloc(*leaves, (*capacity) * sizeof(TreeNode*));
        }
        (*leaves)[*count] = node;
        (*count)++;
    } else {
        int nchild = 1 << g_dim;
        for (int i = 0; i < nchild; i++) {
            if (node->children[i]) collect_leaf_nodes(node->children[i], leaves, count, capacity);
        }
    }
}

// ============================================================================
// COMPACT LEAF POINT ARRAYS INTO ONE CONTIGUOUS BUFFER
// ============================================================================
//
// Same idea as the 2D file: sort leaves by their D-dimensional cell
// coordinate (lex order over axes 0..D-1, with axis 0 most-significant
// at D=2 to match the 2D file's row-major-by-i ordering).

typedef struct {
    TreeNode *leaf;
    int cell[MAX_DIM];
} LeafOrdered;

static int cmp_leaf_ordered(const void *a, const void *b) {
    const LeafOrdered *la = (const LeafOrdered *)a;
    const LeafOrdered *lb = (const LeafOrdered *)b;
    for (int k = 0; k < g_dim; k++) {
        if (la->cell[k] != lb->cell[k]) return (la->cell[k] < lb->cell[k]) ? -1 : 1;
    }
    return 0;
}

Point* compact_leaf_points(TreeNode *root, int n_points, int tree_depth) {
    int capacity = 1024;
    int leaf_count = 0;
    TreeNode **leaves = (TreeNode**)malloc(capacity * sizeof(TreeNode*));
    collect_leaf_nodes(root, &leaves, &leaf_count, &capacity);

    int m = 1 << tree_depth;
    double cell_size = 1.0 / m;
    LeafOrdered *ordered = (LeafOrdered*)malloc(leaf_count * sizeof(LeafOrdered));
    for (int kk = 0; kk < leaf_count; kk++) {
        ordered[kk].leaf = leaves[kk];
        for (int k = 0; k < g_dim; k++)
            ordered[kk].cell[k] = (int)(leaves[kk]->lo[k] / cell_size);
        for (int k = g_dim; k < MAX_DIM; k++) ordered[kk].cell[k] = 0;
    }
    qsort(ordered, leaf_count, sizeof(LeafOrdered), cmp_leaf_ordered);
    free(leaves);

    Point *big_buffer = (Point*)malloc((size_t)n_points * sizeof(Point));
    for (int k = 0; k < g_dim; k++) { free(g_leaf_f[k]); g_leaf_f[k] = (float*)malloc((size_t)n_points * sizeof(float)); }
    if (!big_buffer) {
        fprintf(stderr, "Error: failed to allocate compacted point buffer (%lld bytes)\n",
                (long long)((size_t)n_points * sizeof(Point)));
        free(ordered);
        exit(1);
    }
    size_t cursor = 0;
    for (int kk = 0; kk < leaf_count; kk++) {
        TreeNode *leaf = ordered[kk].leaf;
        if (leaf->count > 0 && leaf->points) {
            memcpy(&big_buffer[cursor], leaf->points,
                   (size_t)leaf->count * sizeof(Point));
            free(leaf->points);
            leaf->points = &big_buffer[cursor];
            leaf->foff = (long long)cursor;
            for (int t = 0; t < leaf->count; t++) for (int k = 0; k < g_dim; k++) g_leaf_f[k][cursor + t] = (float)leaf->points[t].x[k];
            cursor += leaf->count;
        } else {
            if (leaf->points) free(leaf->points);
            leaf->points = NULL;
        }
    }
    free(ordered);
    g_leaves_compacted = 1;
    return big_buffer;
}


// ============================================================================
// LEAF GRID
// ============================================================================
//
// In nD this is a flat m^D array of counts plus a flat m^D array of node*
// pointers, indexed by:
//     idx = i_0 * m^(D-1) + i_1 * m^(D-2) + ... + i_{D-1}
// We also keep a list of NON-EMPTY cells (with the same compact bbox/count
// info as the 2D CellCoord) and row-start pointers indexed by i_0 for the
// row-merge fast path used at displacements that straddle bin boundaries.
//
// "Row" here means: cells sharing the same i_0 value (the first axis).
// At D=2 i_0=i, so this matches the 2D file's row notion exactly.
// At D>=3 it's a (D-1)-dimensional slab of cells.

typedef struct {
    int cell[MAX_DIM];           // cell coordinates along each axis
    float blo[MAX_DIM];          // bounding box low corner (float OK; only feeds binning)
    float bhi[MAX_DIM];          // bounding box high corner
    int   count;
} CellCoord;

typedef struct {
    int *grid_flat;              // flat m^D array of counts
    TreeNode **node_map_flat;    // flat m^D array of TreeNode*
    CellCoord *non_empty_cells;  // list of non-empty cells (sorted lex by cell[])
    int num_non_empty;
    int *row_start;              // row_start[i0]..row_start[i0+1] = slice of
                                 //   non_empty_cells with cell[0] == i0. Length m+1.
    int m;
    long long stride;            // m^D, total cells
    double cell_size;
} LeafGrid;

// Convert a D-dim cell coord to a flat index.  cell[0] is most significant.
static inline long long grid_index_from_cell(const int *cell, int m, int D) {
    long long idx = 0;
    for (int k = 0; k < D; k++) idx = idx * m + cell[k];
    return idx;
}

LeafGrid* build_leaf_grid(TreeNode *root, int tree_depth) {
    int m = 1 << tree_depth;
    long long stride = 1;
    for (int k = 0; k < g_dim; k++) stride *= m;

    LeafGrid *lg = (LeafGrid*)malloc(sizeof(LeafGrid));
    lg->m = m;
    lg->stride = stride;
    lg->cell_size = 1.0 / m;
    lg->num_non_empty = 0;

    lg->grid_flat     = (int*)     calloc((size_t)stride, sizeof(int));
    lg->node_map_flat = (TreeNode**)calloc((size_t)stride, sizeof(TreeNode*));
    if (!lg->grid_flat || !lg->node_map_flat) {
        fprintf(stderr, "Error: failed to allocate flat leaf grid (m=%d, D=%d, stride=%lld)\n",
                m, g_dim, stride);
        exit(1);
    }

    // Collect leaves.
    int capacity = 1024;
    int leaf_count = 0;
    TreeNode **leaves = (TreeNode**)malloc(capacity * sizeof(TreeNode*));
    collect_leaf_nodes(root, &leaves, &leaf_count, &capacity);

    int *row_count = (int*)calloc(m, sizeof(int));

    for (int kk = 0; kk < leaf_count; kk++) {
        TreeNode *leaf = leaves[kk];
        int cell[MAX_DIM] = {0};
        int in_bounds = 1;
        for (int k = 0; k < g_dim; k++) {
            int ci = (int)(leaf->lo[k] / lg->cell_size);
            if (ci < 0 || ci >= m) { in_bounds = 0; break; }
            cell[k] = ci;
        }
        if (!in_bounds) continue;
        long long idx = grid_index_from_cell(cell, m, g_dim);
        lg->grid_flat[idx]     = leaf->count;
        lg->node_map_flat[idx] = leaf;
        if (leaf->count > 0) {
            row_count[cell[0]]++;
            lg->num_non_empty++;
        }
    }
    free(leaves);

    lg->non_empty_cells = (CellCoord*)malloc(lg->num_non_empty * sizeof(CellCoord));
    lg->row_start = (int*)malloc((m + 1) * sizeof(int));
    {
        int cum = 0;
        for (int i = 0; i < m; i++) { lg->row_start[i] = cum; cum += row_count[i]; }
        lg->row_start[m] = cum;
    }

    // Counting-sort: walk all m^D cells in lex order (cell[0] major, cell[D-1] minor)
    // and place each non-empty cell into its row bucket.  Within a row the
    // walk visits cells in lex order over axes 1..D-1, which becomes the
    // tie-break in non_empty_cells.
    {
        int *cursor = (int*)malloc(m * sizeof(int));
        memcpy(cursor, lg->row_start, m * sizeof(int));
        int cell[MAX_DIM] = {0};
        // Iterate over all m^D cells in lex order.
        for (long long flat = 0; flat < stride; flat++) {
            // Decode cell from flat index (lex order: cell[0] major).
            long long t = flat;
            for (int k = g_dim - 1; k >= 0; k--) {
                cell[k] = (int)(t % m);
                t /= m;
            }
            int cnt = lg->grid_flat[flat];
            if (cnt > 0) {
                int idx = cursor[cell[0]]++;
                CellCoord *c = &lg->non_empty_cells[idx];
                TreeNode *leaf = lg->node_map_flat[flat];
                for (int k = 0; k < g_dim; k++) {
                    c->cell[k] = cell[k];
                    c->blo[k] = (float)leaf->lo[k];
                    c->bhi[k] = (float)leaf->hi[k];
                }
                for (int k = g_dim; k < MAX_DIM; k++) {
                    c->cell[k] = 0;
                    c->blo[k] = 0.0f;
                    c->bhi[k] = 0.0f;
                }
                c->count = cnt;
            }
        }
        free(cursor);
    }
    free(row_count);
    return lg;
}

void free_leaf_grid(LeafGrid *lg) {
    free(lg->grid_flat);
    free(lg->node_map_flat);
    free(lg->non_empty_cells);
    free(lg->row_start);
    free(lg);
}

// Counts-only leaf grid for APPROXIMATE autocorr / ring.  In approximate mode those
// methods read nothing but the per-cell point counts (and the intra-cell pair
// total), so the grid is filled by binning the points directly: O(N) instead of
// a walk over all m^D leaves, with no node map and no non-empty-cell list (both
// are only used by exact mode's cell-pair walks).  The cell of a point is
// floor(x * m) per axis (m is a power of two, so this is exact), which is the
// leaf the tree would put it in; x == 1.0 goes to the last cell, as in the tree.
static const Point *g_grid_points = NULL;   // set in main before the histogram phase
static int g_grid_npoints = 0;

LeafGrid* build_leaf_grid_counts(int tree_depth, long long *intra_pairs) {
    const int D = g_dim, m = 1 << tree_depth;
    long long stride = 1;
    for (int k = 0; k < D; k++) stride *= m;
    LeafGrid *lg = (LeafGrid*)malloc(sizeof(LeafGrid));
    lg->m = m; lg->stride = stride; lg->cell_size = 1.0 / m;
    lg->node_map_flat = NULL; lg->non_empty_cells = NULL; lg->row_start = NULL;
    lg->grid_flat = (int*)calloc((size_t)stride, sizeof(int));
    if (!lg->grid_flat) {
        fprintf(stderr, "Error: failed to allocate flat leaf grid (m=%d, D=%d, stride=%lld)\n", m, D, stride);
        exit(1);
    }
    for (int i = 0; i < g_grid_npoints; i++) {
        long long idx = 0;
        for (int k = 0; k < D; k++) {
            int c = (int)(g_grid_points[i].x[k] * m);
            if (c < 0) c = 0;
            if (c >= m) c = m - 1;
            idx = idx * m + c;
        }
        lg->grid_flat[idx]++;
    }
    long long non_empty = 0, intra = 0;
    #pragma omp parallel for schedule(static) reduction(+:non_empty, intra)
    for (long long f = 0; f < stride; f++) {
        long long c = lg->grid_flat[f];
        non_empty += (c > 0);
        intra += c * (c - 1) / 2;
    }
    lg->num_non_empty = (int)non_empty;
    *intra_pairs = intra;
    return lg;
}


// ============================================================================
// DISTANCE UTILITIES
// ============================================================================
//
// Displacement-level distance range: given a D-dim integer cell displacement
// disp[] = (dx_0, dx_1, ..., dx_{D-1}) between two cells of side `cell_size`,
// returns [d_min, d_max], the extremes of |p1 - p2| where p1, p2 live in the
// two cells (axis-aligned boxes).  Min along axis k is (|disp[k]| - 1) when
// nonzero (cells touch), else 0; max along axis k is |disp[k]| + 1.

static inline void get_displacement_distance_range_nD(const int *disp,
                                                      double cell_size,
                                                      double *d_min,
                                                      double *d_max) {
    g_displacement_distance_calls++;
    double sum_min = 0.0, sum_max = 0.0;
    for (int k = 0; k < g_dim; k++) {
        int a = disp[k]; if (a < 0) a = -a;
        int lo = (a > 0) ? (a - 1) : 0;
        int hi = a + 1;
        sum_min += (double)lo * lo;
        sum_max += (double)hi * hi;
    }
    *d_min = cell_size * sqrt(sum_min);
    *d_max = cell_size * sqrt(sum_max);
}

// Bounding-box distance range between two arbitrary nD axis-aligned boxes.
// Min along axis k is the gap (0 if boxes overlap); max is the far-corner span.
static inline void get_bbox_distance_range_nD(const double *lo1, const double *hi1,
                                              const double *lo2, const double *hi2,
                                              double *d_min, double *d_max) {
    double sum_min = 0.0, sum_max = 0.0;
    for (int k = 0; k < g_dim; k++) {
        double gap = lo1[k] - hi2[k];
        double gap2 = lo2[k] - hi1[k];
        if (gap2 > gap) gap = gap2;
        if (gap < 0.0) gap = 0.0;
        double span = hi1[k] - lo2[k];
        double span2 = hi2[k] - lo1[k];
        if (span2 > span) span = span2;
        sum_min += gap * gap;
        sum_max += span * span;
    }
    *d_min = sqrt(sum_min);
    *d_max = sqrt(sum_max);
}

// Same but for the float bbox stored in CellCoord (the approximate-mode path).
static inline void get_cellcoord_distance_range(const CellCoord *c1, const CellCoord *c2,
                                                double *d_min, double *d_max) {
    double sum_min = 0.0, sum_max = 0.0;
    for (int k = 0; k < g_dim; k++) {
        double gap1 = (double)c1->blo[k] - (double)c2->bhi[k];
        double gap2 = (double)c2->blo[k] - (double)c1->bhi[k];
        double gap = (gap1 > gap2) ? gap1 : gap2;
        if (gap < 0.0) gap = 0.0;
        double span1 = (double)c1->bhi[k] - (double)c2->blo[k];
        double span2 = (double)c2->bhi[k] - (double)c1->blo[k];
        double span = (span1 > span2) ? span1 : span2;
        sum_min += gap * gap;
        sum_max += span * span;
    }
    *d_min = sqrt(sum_min);
    *d_max = sqrt(sum_max);
}

// Exact Euclidean distance between two points in g_dim dimensions.
static inline double point_distance(const Point *a, const Point *b) {
    double s = 0.0;
    for (int k = 0; k < g_dim; k++) {
        double d = a->x[k] - b->x[k];
        s += d * d;
    }
    return sqrt(s);
}

// ============================================================================
// BIN SPEC (verbatim from rdf_MP-29.c; pure-1D, no dimension dependence)
// ============================================================================

typedef struct {
    const double *edges;
    int num_bins;
    int is_uniform;
    double uniform_width;
    double width_min;
    double width_max;
} BinSpec;

static void binspec_init(BinSpec *bs, const double *edges, int num_bins) {
    bs->edges = edges;
    bs->num_bins = num_bins;
    bs->width_min = edges[1] - edges[0];
    bs->width_max = bs->width_min;
    int uniform = 1;
    for (int i = 0; i < num_bins; i++) {
        double w = edges[i + 1] - edges[i];
        if (w < bs->width_min) bs->width_min = w;
        if (w > bs->width_max) bs->width_max = w;
        if (i > 0 && fabs(w - (edges[1] - edges[0])) > 1e-12 * w) uniform = 0;
    }
    bs->is_uniform = uniform;
    bs->uniform_width = uniform ? (edges[1] - edges[0]) : 0.0;
}

static inline int binspec_bin(const BinSpec *bs, double d) {
    int b;
    if (bs->is_uniform) {
        b = (int)(d / bs->uniform_width);
        if (b < 0) b = 0;
        if (b >= bs->num_bins) b = bs->num_bins - 1;
    } else {
        if (d <= bs->edges[0]) return 0;
        if (d >= bs->edges[bs->num_bins]) return bs->num_bins - 1;
        int lo = 0, hi = bs->num_bins;
        while (hi - lo > 1) {
            int mid = (lo + hi) >> 1;
            if (bs->edges[mid] <= d) lo = mid; else hi = mid;
        }
        b = lo;
    }
    return b;
}

// Starting tree level for the dual-tree pyramid.  Same logic as the 2D file,
// generalized to nD: at level L the cell size is 1/2^L and the cell diagonal
// is sqrt(D)/2^L.  We want diagonal <= largest bin width so a (0,0,...) cell
// pair fits in one bin.  Solving: L >= log2(sqrt(D)/width_max).
int compute_starting_level(double bin_width, double domain_size) {
    double diag_factor = sqrt((double)g_dim);
    double ratio = diag_factor * domain_size / bin_width;
    int k = (int)ceil(log2(ratio));
    if (k < 0) k = 0;
    return k;
}

static int compute_starting_level_bs(const BinSpec *bs, double domain_size) {
    return compute_starting_level(bs->width_max, domain_size);
}


// ============================================================================
// APPROXIMATE-MODE HEURISTIC DISTRIBUTION
// ============================================================================

void distribute_pairs_heuristic_disp(long long n_pairs,
                                     double d_min, double d_max,
                                     int bmin, int bmax,
                                     long long *histogram, const BinSpec *bs,
                                     Statistics *stats) {
    if (n_pairs == 0) return;
    if (bmin == bmax) {
        histogram[bmin] += n_pairs;
        stats->pruned_pairs += n_pairs;
        stats->coarse_resolved_pairs += n_pairs;
        return;
    }
    double span = d_max - d_min;
    long long assigned = 0;
    int best_bin = bmin;
    double best_overlap = -1.0;
    for (int b = bmin; b <= bmax; b++) {
        double bin_lo = bs->edges[b];
        double bin_hi = bs->edges[b + 1];
        double ov_lo = fmax(bin_lo, d_min);
        double ov_hi = fmin(bin_hi, d_max);
        double overlap = ov_hi - ov_lo;
        if (overlap < 0.0) overlap = 0.0;
        double frac = (span > 0.0) ? (overlap / span) : 0.0;
        long long share = (long long)(frac * (double)n_pairs);
        histogram[b] += share;
        assigned += share;
        if (overlap > best_overlap) { best_overlap = overlap; best_bin = b; }
    }
    long long remainder = n_pairs - assigned;
    if (remainder != 0) histogram[best_bin] += remainder;
    stats->pruned_pairs += n_pairs;
    stats->coarse_resolved_pairs += n_pairs;
}

void distribute_pairs_heuristic_cells(const CellCoord *c1, const CellCoord *c2,
                                      long long *histogram, const BinSpec *bs,
                                      int same_cell, Statistics *stats) {
    if (!c1 || !c2 || c1->count == 0 || c2->count == 0) return;
    stats->leaf_comparisons++;
    long long n_pairs = same_cell
        ? (long long)c1->count * (c1->count - 1) / 2
        : (long long)c1->count * (long long)c2->count;
    if (n_pairs == 0) return;
    double d_min, d_max;
    get_cellcoord_distance_range(c1, c2, &d_min, &d_max);
    int bmin = binspec_bin(bs, d_min);
    int bmax = binspec_bin(bs, d_max);
    if (bmin == bmax) {
        histogram[bmin] += n_pairs;
        stats->pruned_pairs += n_pairs;
        return;
    }
    double span = d_max - d_min;
    long long assigned = 0;
    int best_bin = bmin;
    double best_overlap = -1.0;
    for (int b = bmin; b <= bmax; b++) {
        double bin_lo = bs->edges[b];
        double bin_hi = bs->edges[b + 1];
        double ov_lo = fmax(bin_lo, d_min);
        double ov_hi = fmin(bin_hi, d_max);
        double overlap = ov_hi - ov_lo;
        if (overlap < 0.0) overlap = 0.0;
        double frac = (span > 0.0) ? (overlap / span) : 0.0;
        long long share = (long long)(frac * (double)n_pairs);
        histogram[b] += share;
        assigned += share;
        if (overlap > best_overlap) { best_overlap = overlap; best_bin = b; }
    }
    long long remainder = n_pairs - assigned;
    if (remainder != 0) histogram[best_bin] += remainder;
    stats->pruned_pairs += n_pairs;
}

// ============================================================================
// EXACT LEAF-PAIR DISTANCE COMPUTATION
// ============================================================================

// Original per-pair loop (default): sqrt, bin lookup, histogram increment.
// -DLEAF_LOOP_VEC selects the vectorised loop below (same results, bit-identical):
// the pair's bin window [bmin,bmax] comes from the two bounding boxes; with
// E = bmax-bmin edges inside it, bin = bmin + #{e : d^2 >= edge_e^2}, so per
// source point we accumulate S_e = #{partners with d^2 >= edge_e^2} in float,
// branch-free, and redo the point in double if any pair is within LEAF_FMG of
// an edge; a 1e-12 relative margin in double falls back to binspec_bin(sqrt).
#ifndef LEAF_FMG
#define LEAF_FMG ((g_dim <= 2) ? 2e-6f : 4e-6f)
#endif
#define LEAF_MAX_EDGES 8
#define LEAF_CHUNK 512
void compute_exact_distances_between_cells(TreeNode *cell1, TreeNode *cell2,
                                           long long *histogram, const BinSpec *bs,
                                           int same_cell, Statistics *stats) {
    if (!cell1 || !cell2 || cell1->count == 0 || cell2->count == 0) return;
    stats->leaf_comparisons++;
#ifdef LEAF_LOOP_VEC
    const int D = g_dim;
    // bin window from the bounding boxes
    double gap2 = 0, span2 = 0;
    for (int k = 0; k < D; k++) {
        double g = fmax(0.0, fmax(cell1->lo[k] - cell2->hi[k], cell2->lo[k] - cell1->hi[k]));
        double sp = fmax(cell1->hi[k] - cell2->lo[k], cell2->hi[k] - cell1->lo[k]);
        gap2 += g * g; span2 += sp * sp;
    }
    const int bmin = binspec_bin(bs, sqrt(gap2)), bmax = binspec_bin(bs, sqrt(span2));
    const long long n_total = same_cell ? (long long)cell1->count * (cell1->count - 1) / 2
                                        : (long long)cell1->count * (long long)cell2->count;
    if (bmin == bmax) { histogram[bmin] += n_total; return; }
    stats->exact_distance_computations += n_total;
    const int E = bmax - bmin, n2 = cell2->count;
    if (E <= LEAF_MAX_EDGES && g_leaf_f[0]) {
        float edgef[LEAF_MAX_EDGES]; double edged[LEAF_MAX_EDGES];
        for (int e = 0; e < E; e++) { edged[e] = bs->edges[bmin + 1 + e] * bs->edges[bmin + 1 + e]; edgef[e] = (float)edged[e]; }
        long long S[LEAF_MAX_EDGES]; for (int e = 0; e < E; e++) S[e] = 0;
        const long long o1 = cell1->foff, o2 = cell2->foff;
        const float fmg = LEAF_FMG;
        for (int i = 0; i < cell1->count; i++) {
            const int j0 = same_cell ? i + 1 : 0;
            int acc[LEAF_MAX_EDGES] = {0}; int near = 0;
            // pass 1: squared distances of this source point to all partners (vectorised), in chunks
            float d2buf[LEAF_CHUNK];
            for (int jb = j0; jb < n2; jb += LEAF_CHUNK) {
                const int je = (jb + LEAF_CHUNK < n2) ? jb + LEAF_CHUNK : n2, nch = je - jb;
                if (D == 3) {
                    const float *x2 = g_leaf_f[0] + o2 + jb, *y2 = g_leaf_f[1] + o2 + jb, *z2 = g_leaf_f[2] + o2 + jb;
                    const float xi = g_leaf_f[0][o1 + i], yi = g_leaf_f[1][o1 + i], zi = g_leaf_f[2][o1 + i];
                    for (int j = 0; j < nch; j++) { const float dx = x2[j] - xi, dy = y2[j] - yi, dz = z2[j] - zi; d2buf[j] = dx * dx + dy * dy + dz * dz; }
                } else if (D == 2) {
                    const float *x2 = g_leaf_f[0] + o2 + jb, *y2 = g_leaf_f[1] + o2 + jb;
                    const float xi = g_leaf_f[0][o1 + i], yi = g_leaf_f[1][o1 + i];
                    for (int j = 0; j < nch; j++) { const float dx = x2[j] - xi, dy = y2[j] - yi; d2buf[j] = dx * dx + dy * dy; }
                } else {
                    for (int j = 0; j < nch; j++) { float d2 = 0; for (int k = 0; k < D; k++) { float dd = g_leaf_f[k][o2 + jb + j] - g_leaf_f[k][o1 + i]; d2 += dd * dd; } d2buf[j] = d2; }
                }
                // pass 2: one vectorised count + guard per edge
                for (int e = 0; e < E; e++) {
                    const float ef = edgef[e]; int a = 0, nr = 0;
                    for (int j = 0; j < nch; j++) { a += (d2buf[j] >= ef); nr |= (fabsf(d2buf[j] - ef) < fmg); }
                    acc[e] += a; near |= nr;
                }
            }
            if (__builtin_expect(near, 0)) {                      // redo this source point in double
                for (int e = 0; e < E; e++) acc[e] = 0;
                for (int j = j0; j < n2; j++) {
                    double d2 = 0; for (int k = 0; k < D; k++) { double dd = cell2->points[j].x[k] - cell1->points[i].x[k]; d2 += dd * dd; }
                    for (int e = 0; e < E; e++) {
                        int up = (d2 >= edged[e]);
                        if (fabs(d2 - edged[e]) < edged[e] * 1e-12) up = (binspec_bin(bs, sqrt(d2)) >= bmin + 1 + e);
                        acc[e] += up;
                    }
                }
            }
            for (int e = 0; e < E; e++) S[e] += acc[e];
        }
        histogram[bmin] += n_total - S[0];
        for (int e = 0; e < E - 1; e++) histogram[bmin + 1 + e] += S[e] - S[e + 1];
        histogram[bmax] += S[E - 1];
        return;
    }
    // wide window or no float copies: fall through to the original loop (without re-counting the stat)
    for (int i = 0; i < cell1->count; i++) {
        int j_start = same_cell ? i + 1 : 0;
        for (int j = j_start; j < cell2->count; j++) {
            double dist = point_distance(&cell1->points[i], &cell2->points[j]);
            histogram[binspec_bin(bs, dist)]++;
        }
    }
#else
    for (int i = 0; i < cell1->count; i++) {
        int j_start = same_cell ? i + 1 : 0;
        for (int j = j_start; j < cell2->count; j++) {
            double dist = point_distance(&cell1->points[i], &cell2->points[j]);
            int bin = binspec_bin(bs, dist);
            histogram[bin]++;
            STAT_INNER_INC(stats->exact_distance_computations);
        }
    }
#endif
}

static inline void process_cell_pair(TreeNode *q1, TreeNode *q2,
                                     const CellCoord *cc1, const CellCoord *cc2,
                                     long long *histogram, const BinSpec *bs,
                                     int same_cell, Statistics *stats) {
    if (g_approx_mode) {
        distribute_pairs_heuristic_cells(cc1, cc2, histogram, bs, same_cell, stats);
    } else {
        compute_exact_distances_between_cells(q1, q2, histogram, bs, same_cell, stats);
    }
}


// ============================================================================
// DUAL-TREE METHOD
// ============================================================================

void collect_nodes_at_level(TreeNode *node, int target_level, TreeNode ***nodes,
                            int *count, int *capacity) {
    if (!node || node->count == 0) return;
    if (node->level == target_level) {
        if (*count >= *capacity) {
            *capacity *= 2;
            *nodes = (TreeNode**)realloc(*nodes, (*capacity) * sizeof(TreeNode*));
        }
        (*nodes)[*count] = node;
        (*count)++;
    } else if (node->level < target_level && !node->is_leaf) {
        int nchild = 1 << g_dim;
        for (int i = 0; i < nchild; i++) {
            if (node->children[i])
                collect_nodes_at_level(node->children[i], target_level, nodes, count, capacity);
        }
    }
}

void dual_tree_histogram(TreeNode *n1, TreeNode *n2, long long *histogram,
                         const BinSpec *bs, int same_node, Statistics *stats) {
    if (n1->count == 0 || n2->count == 0) return;

    if (n1->level != n2->level) {
        fprintf(stderr, "Error: dual_tree_histogram called with unequal levels "
                "(%d vs %d). Uniform-depth assumption violated.\n",
                n1->level, n2->level);
        exit(1);
    }

    // Compute integer cell displacement between cell centers along each axis.
    double cell_size = n1->hi[0] - n1->lo[0];
    int disp[MAX_DIM] = {0};
    for (int k = 0; k < g_dim; k++) {
        double c1 = 0.5 * (n1->lo[k] + n1->hi[k]);
        double c2 = 0.5 * (n2->lo[k] + n2->hi[k]);
        disp[k] = (int)floor((c2 - c1) / cell_size + 0.5);
    }

    double d_min, d_max;
    get_displacement_distance_range_nD(disp, cell_size, &d_min, &d_max);
    int bin_min = binspec_bin(bs, d_min);
    int bin_max = binspec_bin(bs, d_max);

    if (bin_min == bin_max) {
        long long pairs = same_node
            ? ((long long)n1->count * (long long)(n1->count - 1)) / 2
            : (long long)n1->count * (long long)n2->count;
        histogram[bin_min] += pairs;
        stats->pruned_pairs += pairs;
        stats->coarse_resolved_pairs += pairs;
        stats->prune_operations++;
        return;
    }

    if (n1->is_leaf && n2->is_leaf) {
        if (g_approx_mode) {
            long long n_pairs = same_node
                ? (long long)n1->count * (n1->count - 1) / 2
                : (long long)n1->count * (long long)n2->count;
            distribute_pairs_heuristic_disp(n_pairs, d_min, d_max,
                                            bin_min, bin_max,
                                            histogram, bs, stats);
            return;
        }
        // shared leaf routine (original loop by default, -DLEAF_LOOP_VEC for the vectorised one)
        compute_exact_distances_between_cells(n1, n2, histogram, bs, same_node, stats);
        return;
    }

    int nchild = 1 << g_dim;
    if (same_node) {
        if (!n1->is_leaf) {
            for (int i = 0; i < nchild; i++) {
                if (n1->children[i]) {
                    dual_tree_histogram(n1->children[i], n1->children[i],
                                        histogram, bs, 1, stats);
                    for (int j = i + 1; j < nchild; j++) {
                        if (n1->children[j]) {
                            dual_tree_histogram(n1->children[i], n1->children[j],
                                                histogram, bs, 0, stats);
                        }
                    }
                }
            }
        }
    } else {
        if (!n1->is_leaf && !n2->is_leaf) {
            for (int i = 0; i < nchild; i++) {
                for (int j = 0; j < nchild; j++) {
                    if (n1->children[i] && n2->children[j]) {
                        dual_tree_histogram(n1->children[i], n2->children[j],
                                            histogram, bs, 0, stats);
                    }
                }
            }
        } else if (!n1->is_leaf || !n2->is_leaf) {
            fprintf(stderr, "Error: dual_tree_histogram reached asymmetric "
                    "recursion. Tree is not uniform-depth?\n");
            exit(1);
        }
    }
}

// ===========================================================================
// TASK-BASED PARALLEL DUAL-TREE
// Same computation as dual_tree_histogram, but (a) accumulates into a
// per-thread histogram (indexed by omp_get_thread_num(), so no races and no
// atomics on the hot path) and (b) spawns OpenMP tasks for child node-pairs
// when a node is large enough, so a single dominant recursion is split across
// threads. Merged into the caller's histogram afterwards.
// ===========================================================================
static long long   **g_thread_hist  = NULL;
static Statistics  **g_thread_stats = NULL;   // array of cache-line-aligned ptrs
static const BinSpec *g_bs_task     = NULL;
static long long     g_dt_cutoff    = 512;   // spawn tasks only when count > this

void dual_tree_task(TreeNode *n1, TreeNode *n2, int same_node) {
    if (n1->count == 0 || n2->count == 0) return;

    double cell_size = n1->hi[0] - n1->lo[0];
    int disp[MAX_DIM] = {0};
    for (int k = 0; k < g_dim; k++) {
        double c1 = 0.5 * (n1->lo[k] + n1->hi[k]);
        double c2 = 0.5 * (n2->lo[k] + n2->hi[k]);
        disp[k] = (int)floor((c2 - c1) / cell_size + 0.5);
    }
    double d_min, d_max;
    get_displacement_distance_range_nD(disp, cell_size, &d_min, &d_max);
    int bin_min = binspec_bin(g_bs_task, d_min);
    int bin_max = binspec_bin(g_bs_task, d_max);

    int tid = omp_get_thread_num();
    long long *hist  = g_thread_hist[tid];
    Statistics *stats = g_thread_stats[tid];

    if (bin_min == bin_max) {
        long long pairs = same_node
            ? ((long long)n1->count * (long long)(n1->count - 1)) / 2
            : (long long)n1->count * (long long)n2->count;
        hist[bin_min] += pairs;
        stats->pruned_pairs += pairs;
        stats->coarse_resolved_pairs += pairs;
        stats->prune_operations++;
        return;
    }
    if (n1->is_leaf && n2->is_leaf) {
        if (g_approx_mode) {
            long long n_pairs = same_node
                ? (long long)n1->count * (n1->count - 1) / 2
                : (long long)n1->count * (long long)n2->count;
            distribute_pairs_heuristic_disp(n_pairs, d_min, d_max, bin_min, bin_max,
                                            hist, g_bs_task, stats);
            return;
        }
        // shared leaf routine (original loop by default, -DLEAF_LOOP_VEC for the vectorised one)
        compute_exact_distances_between_cells(n1, n2, hist, g_bs_task, same_node, stats);
        return;
    }

    int nchild = 1 << g_dim;
    int spawn = (n1->count > g_dt_cutoff);   // only big subtrees become tasks
    if (same_node) {
        if (!n1->is_leaf) {
            for (int i = 0; i < nchild; i++) {
                if (!n1->children[i]) continue;
                TreeNode *ci = n1->children[i];
                if (spawn) {
                    #pragma omp task firstprivate(ci)
                    dual_tree_task(ci, ci, 1);
                } else dual_tree_task(ci, ci, 1);
                for (int j = i + 1; j < nchild; j++) {
                    if (!n1->children[j]) continue;
                    TreeNode *cj = n1->children[j];
                    if (spawn) {
                        #pragma omp task firstprivate(ci, cj)
                        dual_tree_task(ci, cj, 0);
                    } else dual_tree_task(ci, cj, 0);
                }
            }
        }
    } else {
        if (!n1->is_leaf && !n2->is_leaf) {
            for (int i = 0; i < nchild; i++) {
                for (int j = 0; j < nchild; j++) {
                    if (!n1->children[i] || !n2->children[j]) continue;
                    TreeNode *ci = n1->children[i], *cj = n2->children[j];
                    if (spawn) {
                        #pragma omp task firstprivate(ci, cj)
                        dual_tree_task(ci, cj, 0);
                    } else dual_tree_task(ci, cj, 0);
                }
            }
        }
    }
}

typedef struct {
    int i, j;
    int is_self;
} DTTask;

void compute_histogram_dualtree(TreeNode *root, const BinSpec *bs,
                                long long *histogram, Statistics *stats) {
    int num_bins = bs->num_bins;
    int starting_level = compute_starting_level_bs(bs, 1.0);
    int max_depth = get_max_depth(root);
    if (starting_level > max_depth) starting_level = max_depth;
    printf("   Starting level: %d\n", starting_level);

    // 2^(D*L) nodes at level L.
    long long approx_nodes_at_level = 1;
    for (int i = 0; i < starting_level * g_dim; i++) {
        approx_nodes_at_level *= 2;
        if (approx_nodes_at_level > 1000000000LL) break;
    }
    if (approx_nodes_at_level > 100000) {
        printf("   Warning: starting level has ~%lld potential nodes.\n",
               approx_nodes_at_level);
    }

    int capacity = 256;
    int node_count = 0;
    TreeNode **start_nodes = (TreeNode**)malloc(capacity * sizeof(TreeNode*));
    collect_nodes_at_level(root, starting_level, &start_nodes, &node_count, &capacity);
    printf("   Actual nodes at starting level: %d\n", node_count);

    /* Stream (i, j) pairs directly during the parallel loop — no tasks[] array.
       Frees the 16 B/pair the array used (up to 1.6 TB at 100 B pairs), so the
       hard memory bottleneck is now the tree itself (tens of GB), not pair
       bookkeeping. Cap remains as a wall-time sanity check. */
    long long max_tasks = ((long long)node_count * (node_count + 1)) / 2;
    printf("   Total tasks: %lld (streamed)\n", max_tasks);
    if (max_tasks > 10000000000000LL) { /* 10 T wall-time cap (~115 days @ 1 M/s) */
        fprintf(stderr,
                "Error: too many tasks (%lld) — would take >100 days. Use the 'autocorr' method.\n",
                max_tasks);
        free(start_nodes);
        exit(1);
    }

    /* TASK-BASED parallel dual-tree. Each top-level (i<=j) start-node pair is a
       task; large node-pairs recursively spawn child tasks (cutoff g_dt_cutoff),
       so one dominant recursion is split across threads. Per-thread histograms
       avoid races; merged afterwards. Same computation/result as the serial
       dual_tree_histogram. */
    int nthreads = omp_get_max_threads();
    g_bs_task = bs;
    g_thread_hist  = (long long**)malloc(nthreads * sizeof(long long*));
    g_thread_stats = (Statistics**)malloc(nthreads * sizeof(Statistics*));
    // cache-line-aligned + padded per-thread buffers -> no false sharing across
    // sockets (each thread's hist and stats own their cache line(s)).
    size_t hist_bytes = (((size_t)num_bins * sizeof(long long) + 63) / 64) * 64;
    for (int t = 0; t < nthreads; t++) {
        g_thread_hist[t]  = (long long*)aligned_alloc(64, hist_bytes);
        memset(g_thread_hist[t], 0, hist_bytes);
        g_thread_stats[t] = (Statistics*)aligned_alloc(64, 64);  // 64 >= sizeof(Statistics)
        memset(g_thread_stats[t], 0, 64);
    }

    const char *cutoff_env = getenv("DT_CUTOFF");
    if (cutoff_env) g_dt_cutoff = atoll(cutoff_env);   // tunable for big machines

    long long total_pairs = ((long long)node_count * (node_count + 1)) / 2;
    double disc = (double)(2 * (long long)node_count + 1);
    /* Top-level (i<=j) start-node pairs are distributed by a worksharing for
       (NOT one task per pair -- that serialized the spawn for narrow-w where
       node_count is large). Each pair calls dual_tree_task, which spawns child
       tasks INTERNALLY for big sub-pairs, so dominant recursions are split too.
       Explicit tasks complete at the parallel region's implicit barrier. */
    #pragma omp parallel
    {
        #pragma omp for schedule(dynamic, 8) nowait
        for (long long p = 0; p < total_pairs; p++) {
            long long i = (long long)((disc - sqrt(disc * disc - 8.0 * (double)p)) / 2.0);
            long long Ti = i * (long long)node_count - i * (i - 1) / 2;
            while (Ti > p) { i--; Ti = i * (long long)node_count - i * (i - 1) / 2; }
            for (;;) {
                long long Ti1 = (i + 1) * (long long)node_count - (i + 1) * i / 2;
                if (i + 1 < node_count && Ti1 <= p) { i++; Ti = Ti1; } else break;
            }
            long long j = i + (p - Ti);
            dual_tree_task(start_nodes[i], start_nodes[j], (i == j));
        }
    }

    for (int t = 0; t < nthreads; t++) {
        for (int b = 0; b < num_bins; b++) histogram[b] += g_thread_hist[t][b];
        stats->exact_distance_computations += g_thread_stats[t]->exact_distance_computations;
        stats->pruned_pairs                += g_thread_stats[t]->pruned_pairs;
        stats->leaf_comparisons            += g_thread_stats[t]->leaf_comparisons;
        stats->prune_operations            += g_thread_stats[t]->prune_operations;
        stats->displacement_distance_calls += g_thread_stats[t]->displacement_distance_calls;
        stats->coarse_resolved_pairs       += g_thread_stats[t]->coarse_resolved_pairs;
        free(g_thread_hist[t]); free(g_thread_stats[t]);
    }
    free(g_thread_hist); free(g_thread_stats);
    g_thread_hist = NULL; g_thread_stats = NULL;

    free(start_nodes);
}


// ============================================================================
// FREE TREE
// ============================================================================

void free_tree(TreeNode *node) {
    if (!node) return;
    int nchild = 1 << g_dim;
    if (!node->is_leaf) {
        for (int i = 0; i < nchild; i++) free_tree(node->children[i]);
    }
    // If leaves were compacted, leaf->points points into the single compacted
    // buffer (freed by main) and must NOT be freed here.  If compaction was
    // skipped (approx mode), each leaf owns its own malloc'd array and we free
    // it here.
    if (!g_leaves_compacted && node->is_leaf && node->points) {
        free(node->points);
        node->points = NULL;
    }
    free(node);
}

// ============================================================================
// BIN EDGE HELPERS (verbatim from 2D)
// ============================================================================

static double* make_uniform_edges(double width, int num_bins) {
    double *edges = (double*)malloc((num_bins + 1) * sizeof(double));
    for (int i = 0; i <= num_bins; i++) edges[i] = i * width;
    return edges;
}

static double* make_log_edges(double d_min, double d_max, int num_bins) {
    if (d_min <= 0 || d_max <= d_min || num_bins < 1) {
        fprintf(stderr, "Error: log bins require d_min>0, d_max>d_min, num_bins>=1\n");
        exit(1);
    }
    double *edges = (double*)malloc((num_bins + 1) * sizeof(double));
    double ratio = d_max / d_min;
    for (int i = 0; i <= num_bins; i++) {
        double t = (double)i / num_bins;
        edges[i] = d_min * pow(ratio, t);
    }
    edges[0] = 0.0;
    return edges;
}

static double* load_edges_file(const char *path, int *num_bins_out) {
    FILE *f = fopen(path, "r");
    if (!f) { fprintf(stderr, "Error: cannot open bin-edges file: %s\n", path); exit(1); }
    int cap = 64, n = 0;
    double *edges = (double*)malloc(cap * sizeof(double));
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0' || *p == '\n' || *p == '#') continue;
        double v = atof(p);
        if (n == cap) { cap *= 2; edges = (double*)realloc(edges, cap * sizeof(double)); }
        edges[n++] = v;
    }
    fclose(f);
    if (n < 2) { fprintf(stderr, "Error: bin-edges file needs >= 2 edges (got %d)\n", n); exit(1); }
    for (int i = 1; i < n; i++) {
        if (edges[i] <= edges[i - 1]) {
            fprintf(stderr, "Error: bin edges must be strictly ascending\n"); exit(1);
        }
    }
    *num_bins_out = n - 1;
    return edges;
}

static void print_edges_summary(const BinSpec *bs) {
    int n = bs->num_bins;
    printf("Bins:                    %d (%s, width_min=%.6f, width_max=%.6f)\n",
           n, bs->is_uniform ? "uniform" : "variable",
           bs->width_min, bs->width_max);
    if (n <= 10) {
        printf("Edges:                   ");
        for (int i = 0; i <= n; i++) printf("%.4f%s", bs->edges[i], i == n ? "" : ", ");
        printf("\n");
    } else {
        printf("Edges (first 5):         %.4f, %.4f, %.4f, %.4f, %.4f, ...\n",
               bs->edges[0], bs->edges[1], bs->edges[2], bs->edges[3], bs->edges[4]);
        printf("Edges (last 3):          ..., %.4f, %.4f, %.4f\n",
               bs->edges[n - 2], bs->edges[n - 1], bs->edges[n]);
    }
}


// Build variants (ablation, as in rdf_MP.c):
//   default            dual-tree/autocorr leaf loop = original (sqrt, bin lookup, increment)
//   -DLEAF_LOOP_VEC    vectorised branch-free leaf loop (float + exact double redo), bit-identical
//   -DRW_LOOP_V1       ring walk with an unoptimised per-pair loop (for A-vs-C style comparisons)
//   -fno-tree-vectorize  disables SIMD code generation for either
// Forward declarations of methods 1 and 4 (defined later in this file).
void compute_histogram_autocorrelation_nD(TreeNode *root, int tree_depth,
                                          long long *histogram, const BinSpec *bs,
                                          int num_threads, Statistics *stats);
void compute_histogram_autocorrelation_ring_nD(TreeNode *root, int tree_depth,
                                               long long *histogram, const BinSpec *bs,
                                               int num_threads, int n_points,
                                               Statistics *stats);
void compute_histogram_ringwalk_nD(const Point *points, int n_points, const BinSpec *bs,
                                   long long *histogram, int num_threads,
                                   double points_per_cell, Statistics *stats);

// ============================================================================
// USAGE / MAIN
// ============================================================================

void print_usage(const char *program_name) {
    printf("Usage: %s <num_points> <bin_width> [num_threads] [avg_points_per_leaf] [method] [approx] [options]\n",
           program_name);
    printf("\nPositional arguments:\n");
    printf("  num_points           : number of random points (integer > 0)\n");
    printf("  bin_width            : histogram bin width (float > 0)\n");
    printf("  num_threads          : OpenMP threads (default: max)\n");
    printf("  avg_points_per_leaf  : target average points per leaf (default: 10)\n");
    printf("  method               : dualtree | autocorr | ring | ringwalk  (default: autocorr)\n");
    printf("                         ringwalk = exact FFT bulk counting + boundary correction (nD);\n");
    printf("                         for it, avg_points_per_leaf = target points per grid cell (16 recommended)\n");
    printf("  approx               : 0=exact, 1=approximate heuristic (default: 0)\n");
    printf("\nOptions:\n");
    printf("  --dim D              : dimensionality, 1..%d (default: 2)\n", MAX_DIM);
    printf("  --bin-scheme log:N:DMIN:DMAX\n");
    printf("  --bin-edges-file PATH\n");
    printf("  --force-binsearch\n");
    printf("  --out PATH          : write final histogram (bin<TAB>count per line) to PATH\n");
    printf("  RDF_G=<int>          : ringwalk: grid resolution override\n");
}

int main(int argc, char *argv[]) {
    if (argc < 3) {
        fprintf(stderr, "Error: invalid number of arguments.\n\n");
        print_usage(argv[0]);
        return 1;
    }

    int n_points = atoi(argv[1]);
    double bin_width = atof(argv[2]);
    int num_threads = (argc >= 4 && argv[3][0] != '-') ? atoi(argv[3]) : omp_get_max_threads();
    double avg_points_per_leaf = (argc >= 5 && argv[4][0] != '-') ? atof(argv[4]) : 10.0;
    int method = METHOD_AUTOCORR;
    if (argc >= 6 && argv[5][0] != '-') {
        const char *ms = argv[5];
        if      (!strcmp(ms,"dualtree") || !strcmp(ms,"dual-tree"))           method = METHOD_DUALTREE;
        else if (!strcmp(ms,"autocorr") || !strcmp(ms,"autocorrelation"))     method = METHOD_AUTOCORR;
        else if (!strcmp(ms,"ring")     || !strcmp(ms,"ring-enumeration"))    method = METHOD_AUTOCORR_RING;
        else if (!strcmp(ms,"ringwalk") || !strcmp(ms,"ring-walk"))           method = METHOD_RINGWALK;
        else method = -1;  // invalid; rejected by validation below
    }
    int approx = (argc >= 7 && argv[6][0] != '-') ? atoi(argv[6]) : 0;

    int flag_start = argc;
    for (int k = 3; k < argc; k++) {
        if (argv[k][0] == '-') { flag_start = k; break; }
    }

    const char *bin_scheme = NULL;
    const char *bin_edges_path = NULL;
    int data_units = 0;      // with RDF_INPUT: bin width / edges are in the file's units
    const char *out_path = NULL;
    int force_binsearch = 0;
    int dim = 2;
    for (int k = flag_start; k < argc; k++) {
        if (strcmp(argv[k], "--bin-scheme") == 0 && k + 1 < argc) {
            bin_scheme = argv[++k];
        } else if (strcmp(argv[k], "--bin-edges-file") == 0 && k + 1 < argc) {
            bin_edges_path = argv[++k];
        } else if (strcmp(argv[k], "--out") == 0 && k + 1 < argc) {
            out_path = argv[++k];
        } else if (strcmp(argv[k], "--force-binsearch") == 0) {
            force_binsearch = 1;
        } else if (strcmp(argv[k], "--dim") == 0 && k + 1 < argc) {
            dim = atoi(argv[++k]);
        } else if (strcmp(argv[k], "--kd") == 0) {
            g_use_kd = 1;
        } else if (strcmp(argv[k], "--data-units") == 0) {
            data_units = 1;
        } else {
            fprintf(stderr, "Error: unknown option: %s\n", argv[k]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (n_points <= 0 || bin_width <= 0.0 || num_threads <= 0 || avg_points_per_leaf <= 0.0) {
        fprintf(stderr, "Error: invalid parameters.\n"); return 1;
    }
    if (approx != 0 && approx != 1) {
        fprintf(stderr, "Error: approx flag must be 0 or 1.\n"); return 1;
    }
    if (dim < 1 || dim > MAX_DIM) {
        fprintf(stderr, "Error: --dim must be in [1, %d]\n", MAX_DIM); return 1;
    }
    g_dim = dim;
    g_approx_mode = approx;

    if (method != METHOD_DUALTREE && method != METHOD_AUTOCORR &&
        method != METHOD_AUTOCORR_RING && method != METHOD_RINGWALK) {
        fprintf(stderr, "Error: method must be one of: dualtree, autocorr, ring, ringwalk.\n"); return 1;
    }
    if (method == METHOD_RINGWALK && approx) {
        fprintf(stderr, "Error: ringwalk is exact only; use approx=0.\n"); return 1;
    }

    omp_set_num_threads(num_threads);
    int tree_depth = compute_tree_depth(n_points, avg_points_per_leaf);

    double start_total = get_wall_time();
    // Generate points (or load from file via RDF_INPUT).
    double start_phase = get_wall_time();
    Point *points = (Point*)malloc(n_points * sizeof(Point));
    if (!points) { fprintf(stderr, "Error: alloc failed\n"); return 1; }
    double time_generation;
    const char *infile = getenv("RDF_INPUT");
    if (infile) {
        FILE *fp = fopen(infile, "r");
        if (!fp) { fprintf(stderr, "Error: cannot open RDF_INPUT '%s'\n", infile); return 1; }
        int cnt = 0;
        double mn[MAX_DIM], mx[MAX_DIM];
        for (int k = 0; k < MAX_DIM; k++) { mn[k] = 1e300; mx[k] = -1e300; }
        char line[1024];
        int skip_cols = 0; { const char *e = getenv("RDF_SKIP_COLS"); if (e) skip_cols = atoi(e); }   // leading columns to ignore (ids, types)
        while (cnt < n_points && fgets(line, sizeof(line), fp)) {
            double v[MAX_DIM] = {0};
            char *p = line; int ok = 1;
            if (line[0] == '#') continue;
            for (int k = 0; k < skip_cols; k++) { while (*p == ' ' || *p == '\t') p++; while (*p && *p != ' ' && *p != '\t' && *p != '\n') p++; }
            for (int k = 0; k < g_dim; k++) {
                char *end; v[k] = strtod(p, &end);
                if (end == p) { ok = 0; break; }
                p = end;
            }
            if (!ok) continue;
            for (int k = 0; k < MAX_DIM; k++) points[cnt].x[k] = 0.0;
            for (int k = 0; k < g_dim; k++) {
                points[cnt].x[k] = v[k];
                if (v[k] < mn[k]) mn[k] = v[k];
                if (v[k] > mx[k]) mx[k] = v[k];
            }
            cnt++;
        }
        fclose(fp);
        if (cnt == 0) { fprintf(stderr, "Error: no points read from '%s' (need %d numeric columns per line after %d skipped; is --dim right?)\n", infile, g_dim, skip_cols); return 1; }
        double span = 0.0;
        for (int k = 0; k < g_dim; k++) { double s = mx[k] - mn[k]; if (s > span) span = s; }
        if (span <= 0) span = 1.0;
        double sc = 0.999999 / span; g_data_scale = sc;
        for (int i = 0; i < cnt; i++)
            for (int k = 0; k < g_dim; k++) points[i].x[k] = (points[i].x[k] - mn[k]) * sc;
        n_points = cnt;
        time_generation = get_wall_time() - start_phase;
        printf("Loaded %d points from %s (uniform-scaled: 1 data unit = %.6g scaled units; span %.6g)\n", cnt, infile, sc, span);
        if (data_units) { bin_width *= sc; printf("Bin width %.6g data units -> %.6g scaled units (--data-units)\n", bin_width / sc, bin_width); }
        print_time("Time:", time_generation);
        printf("\n");
    } else {
        srand(42);
        for (int i = 0; i < n_points; i++) {
            for (int k = 0; k < MAX_DIM; k++) points[i].x[k] = 0.0;
            for (int k = 0; k < g_dim; k++) points[i].x[k] = (double)rand() / RAND_MAX;
        }
        time_generation = get_wall_time() - start_phase;
        printf("Generating points...\n");
        print_time("Time:", time_generation);
        printf("\n");
    }

    if (data_units && !infile) { fprintf(stderr, "Error: --data-units needs RDF_INPUT\n"); return 1; }
    // Build BinSpec.
    double *edges = NULL;
    int num_bins = 0;
    BinSpec bs;
    if (bin_edges_path) {
        edges = load_edges_file(bin_edges_path, &num_bins);
        printf("Loaded %d bin edges from %s.\n", num_bins + 1, bin_edges_path);
        if (data_units) for (int i = 0; i <= num_bins; i++) edges[i] *= g_data_scale;
    } else if (bin_scheme) {
        if (strncmp(bin_scheme, "log:", 4) != 0) {
            fprintf(stderr, "Error: --bin-scheme: only 'log:N:DMIN:DMAX' supported\n"); return 1;
        }
        int nb; double dmin, dmax;
        if (sscanf(bin_scheme, "log:%d:%lf:%lf", &nb, &dmin, &dmax) != 3) {
            fprintf(stderr, "Error: --bin-scheme: bad format\n"); return 1;
        }
        if (data_units) { dmin *= g_data_scale; dmax *= g_data_scale; }
        edges = make_log_edges(dmin, dmax, nb);
        num_bins = nb;
    } else {
        // Max diagonal of unit hypercube is sqrt(D).
        double max_dist = sqrt((double)g_dim);
        num_bins = (int)ceil(max_dist / bin_width) + 1;
        edges = make_uniform_edges(bin_width, num_bins);
    }
    binspec_init(&bs, edges, num_bins);
    if (force_binsearch) { bs.is_uniform = 0; printf("Note: --force-binsearch enabled\n"); }

    const char *method_name = (method == METHOD_DUALTREE) ? "Dual-Tree" :
            (method == METHOD_RINGWALK) ? "Ring Walk (FFT bulk counting + boundary correction)" :
                              (method == METHOD_AUTOCORR) ? "Autocorrelation" :
                                  "Ring Enumeration (Leaf-AM Direct, Anchors)";

    printf("========================================\n");
    printf("Distance Histogram - %s Method (nD)\n", method_name);
    printf("========================================\n");
    printf("Dimensionality:          %d\n", g_dim);
    printf("Number of points:        %d\n", n_points);
    print_edges_summary(&bs);
    printf("Number of threads:       %d\n", num_threads);
    printf("Target avg per leaf:     %.2f\n", avg_points_per_leaf);
    printf("Tree depth:              %d\n", tree_depth);
    printf("Method:                  %s\n", method_name);
    printf("Mode:                    %s\n", approx ? "APPROXIMATE" : "Exact");
    printf("========================================\n\n");

    // Build tree (not needed by ringwalk, which grids the points itself).
    TreeNode *root = NULL;
    Point *compacted_points = NULL;
    double time_tree = 0.0;
    // Approximate autocorr / ring work from per-cell counts binned straight from the
    // points (build_leaf_grid_counts), so they need no tree; ring walk grids the
    // points itself.  Dual-tree and the exact autocorr / ring methods do need it.
    const int need_tree = (method == METHOD_DUALTREE) ||
                          (!g_approx_mode && method != METHOD_RINGWALK);
    if (need_tree) {
        start_phase = get_wall_time();
        printf("Building tree...\n");
        double root_lo[MAX_DIM] = {0}, root_hi[MAX_DIM] = {0};
        for (int k = 0; k < g_dim; k++) { root_lo[k] = 0.0; root_hi[k] = 1.0; }
        root = create_node(root_lo, root_hi, 0);
        build_tree_to_depth(root, tree_depth);
        for (int i = 0; i < n_points; i++) insert_point(root, points[i]);
        time_tree = get_wall_time() - start_phase;
        int total_nodes = 0, leaf_nodes = 0, max_leaf = 0, min_leaf = -1;
        get_tree_stats(root, &total_nodes, &leaf_nodes, &max_leaf, &min_leaf);
        printf("Tree built.\n");
        print_time("Time:", time_tree);
        printf("   Leaf nodes: %d\n", leaf_nodes);
        printf("   Avg points/leaf: %.1f\n\n", (double)n_points / leaf_nodes);

        // Compact.  This reorders all leaf point arrays into one contiguous
        // buffer for cache locality during EXACT per-point distance computation.
        // In approximate mode no method ever dereferences leaf->points (they work
        // purely from cell counts / autocorrelation and per-cell bounding boxes),
        // so compaction is pure overhead there and we skip it.  When skipped,
        // each leaf keeps its own malloc'd points array, freed by free_tree.
        if (!g_approx_mode) {
            start_phase = get_wall_time();
            printf("Compacting leaf point arrays...\n");
            compacted_points = compact_leaf_points(root, n_points, tree_depth);
            double time_compact = get_wall_time() - start_phase;
            print_time("Time:", time_compact);
            printf("\n");
        } else {
            printf("Skipping leaf compaction (approximate mode; points not read).\n\n");
        }

    } else {
        printf("Tree: not needed for %s.\n\n", method == METHOD_RINGWALK ? "the ring-walk method"
                                                  : "approximate autocorr / ring (cell counts are binned from the points)");
    }

    // Compute histogram.
    g_grid_points = points; g_grid_npoints = n_points;
    start_phase = get_wall_time();
    printf("Computing histogram using %s method...\n", method_name);
    long long *histogram = (long long*)calloc(num_bins, sizeof(long long));
    Statistics stats = {0};
    if (method == METHOD_DUALTREE) {
        compute_histogram_dualtree(root, &bs, histogram, &stats);
    } else if (method == METHOD_AUTOCORR) {
        compute_histogram_autocorrelation_nD(root, tree_depth, histogram, &bs,
                                             num_threads, &stats);
    } else if (method == METHOD_RINGWALK) {
        compute_histogram_ringwalk_nD(points, n_points, &bs, histogram, num_threads,
                                      avg_points_per_leaf, &stats);
    } else {
        compute_histogram_autocorrelation_ring_nD(root, tree_depth, histogram,
                                                  &bs, num_threads, n_points, &stats);
    }
    double time_histogram = get_wall_time() - start_phase;
    printf("Histogram computed.\n");
    print_time("Total algorithm time:", time_histogram);
    printf("\n");

    // Display.
    printf("========================================\n");
    printf("Distance Histogram Results\n");
    printf("========================================\n");
    printf("%-5s %-25s %-15s\n", "Bin", "Range", "Count");
    printf("----------------------------------------------------------------\n");
    long long total_pairs = 0;
    int non_empty_bins = 0;
    for (int i = 0; i < num_bins; i++) {
        double lower = bs.edges[i];
        double upper = bs.edges[i + 1];
        if (histogram[i] > 0) non_empty_bins++;
        printf("%-5d [%.4f, %.4f)%*s%lld\n", i, lower, upper,
               (int)(25 - 10), "", histogram[i]);
        total_pairs += histogram[i];
    }
    printf("================================================================\n");
    printf("Non-empty bins: %d / %d\n", non_empty_bins, num_bins);
    printf("Total pairs:    %lld\n", total_pairs);
    printf("================================================================\n");

    long long expected = ((long long)n_points * (n_points - 1)) / 2;
    printf("\nVerification:\n");
    printf("  Expected pairs: %lld\n", expected);
    printf("  Counted pairs:  %lld\n", total_pairs);
    printf("  Difference:     %lld\n", total_pairs - expected);
    printf("  Status:         %s\n\n", total_pairs == expected ? "PASS" : "FAIL");

    // Stats.
    printf("========================================\n");
    printf("Algorithm Statistics\n");
    printf("========================================\n");
    printf("Exact distance computations:     %lld\n", stats.exact_distance_computations);
    printf("Pruned pairs:                    %lld\n", stats.pruned_pairs);
    printf("Leaf comparisons:                %lld\n", stats.leaf_comparisons);
    printf("Prune operations:                %lld\n", stats.prune_operations);
    printf("Displacement distance calls:     %lld\n", g_displacement_distance_calls);
    long long total_counted = stats.exact_distance_computations + stats.pruned_pairs;
    if (total_counted > 0) {
        printf("Pruning efficiency:              %.2f%%\n",
               100.0 * stats.coarse_resolved_pairs / total_counted);
    }
    printf("========================================\n");

    double time_total = get_wall_time() - start_total;
    printf("\nPerformance Summary\n");
    printf("========================================\n");
    print_time("Point generation:", time_generation);
    if (root) print_time("Tree construction:", time_tree);
    print_time("Histogram computation:", time_histogram);
    print_time("Total time:", time_total);
    if (time_histogram > 0)
        printf("Throughput: %.2f M pairs/sec\n",
               (double)total_pairs / time_histogram / 1e6);
    printf("========================================\n");

    if (out_path != NULL) {
        FILE *of = fopen(out_path, "w");
        if (of == NULL) {
            fprintf(stderr, "Error: could not open --out file '%s' for writing\n",
                    out_path);
        } else {
            for (int i = 0; i < num_bins; i++) {
                fprintf(of, "%d\t%lld\n", i, histogram[i]);
            }
            fclose(of);
            printf("Wrote histogram (%d bins) to %s\n", num_bins, out_path);
        }
    }

    free(points);
    free(histogram);
    if (root) free_tree(root);
    free(compacted_points);
    free(edges);
    printf("\nCompleted successfully.\n");
    return 0;
}

// ============================================================================
// Stubs for methods 1 and 3 (filled in below)
// ============================================================================

// ----------------------------------------------------------------------------
// N-D autocorrelation via FFTW r2c/c2r, shared by the autocorr (ACS) and
// ring (RE) methods so both pay the same FFT cost.  Returns the FFTW result
// buffer in_r directly; there is no extract-into-(2m-1)^D-array step.  Layout
// is the padded one (2m)^D with FFTW's natural axis wrap.  Indexing for signed
// displacement d_k in [-(m-1), m-1]:
//   wrap(d_k) = d_k < 0 ? d_k + padded : d_k
//   in_idx = wrap(d_0) * padded^(D-1) + wrap(d_1) * padded^(D-2) + ... + wrap(d_{D-1})
//   value = in_r[in_idx] * (*norm_out)
//
// The caller is responsible for acs_big_free(buf).  *norm_out is set to
// 1 / real_size (= 1 / (2m)^D) so the caller multiplies by it at read time.
//
// An earlier version copied the result into a (2m-1)^D array for the autocorr
// method; profiling showed that extract loop took ~33-43% of the function's
// wall time.  Both methods read only the canonical half of the result, via
// known displacement vectors, so neither needs that remapping.
// ----------------------------------------------------------------------------

// FFT buffers: 2 MB-aligned and, on Linux, marked for transparent huge pages.
// These buffers are GBs of freshly mapped memory touched once per run, so page
// faults are a visible part of the FFT phase; huge pages cut them by ~500x.
// ACS_HUGEPAGES=0 turns the hint off.  Free with acs_big_free().
static void *acs_big_alloc(size_t bytes) {
    const size_t al = (size_t)1 << 21;
    void *p = NULL;
    bytes = (bytes + al - 1) / al * al;
    if (posix_memalign(&p, al, bytes) != 0) return NULL;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    { const char *e = getenv("ACS_HUGEPAGES"); if (!e || atoi(e) != 0) madvise(p, bytes, MADV_HUGEPAGE); }
#endif
    return p;
}
static void acs_big_free(void *p) { free(p); }

// Zero a large buffer with all threads (a serial memset of the padded array was
// ~1/4 of the FFT phase, and it does not shrink as threads are added).
static void acs_par_zero(void *p, size_t bytes) {
    const size_t CH = (size_t)1 << 21;
    const long long nch = (long long)((bytes + CH - 1) / CH);
    #pragma omp parallel for schedule(static)
    for (long long c = 0; c < nch; c++) {
        size_t a = (size_t)c * CH, b = (a + CH > bytes) ? bytes : a + CH;
        memset((char*)p + a, 0, b - a);
    }
}

// Forward transform, pruned.  Only the m^D corner of the (2m)^D padded array is
// non-zero, so the transform is done axis by axis and skips every line that is
// known to be all zero:
//   last axis   : real -> half-complex, only lines whose other D-1 indices are < m
//   axis D-2..0 : complex, in place; when axis a is transformed, the axes before
//                 it are still confined to indices < m, so only those lines run.
// That is 3/4 of the full forward work in 2D and 7/12 in 3D.  The inverse needs
// every lag and stays a full c2r.  The result equals the unpruned transform up
// to floating-point rounding, far below the 0.5 that would change a count.
static double* compute_autocorrelation_padded_nD(const int *grid_flat,
                                                 int m, int num_threads,
                                                 double *time_autocorr,
                                                 double *norm_out) {
    double t0 = get_wall_time();
    const int D = g_dim;
    const int padded = 2 * m, H = padded / 2 + 1;

    int dims[MAX_DIM];
    for (int k = 0; k < D; k++) dims[k] = padded;

    long long real_size = 1;
    for (int k = 0; k < D; k++) real_size *= padded;
    long long complex_size = 1;
    for (int k = 0; k < D - 1; k++) complex_size *= padded;
    complex_size *= H;

    fftw_init_threads();
    fftw_plan_with_nthreads(num_threads);

    char wisdom_path[256];
    snprintf(wisdom_path, sizeof(wisdom_path),
             "/tmp/fftw_wisdom_nD_%d_%d_%d.dat", D, padded, num_threads);
    { FILE *wf = fopen(wisdom_path, "r"); if (wf) { fftw_import_wisdom_from_file(wf); fclose(wf); } }

    double       *in_r = (double*)      acs_big_alloc(sizeof(double)       * (size_t)real_size);
    fftw_complex *spec = (fftw_complex*)acs_big_alloc(sizeof(fftw_complex) * (size_t)complex_size);
    if (!in_r || !spec) {
        fprintf(stderr, "Error: FFT buffer allocation failed\n");
        exit(1);
    }

    // ---- plans (FFTW_MEASURE may overwrite the buffers, so plan before filling)
    fftw_plan pass[MAX_DIM]; int npass = 0;
    {
        fftw_iodim64 hm[MAX_DIM + 1]; int nh = 0;
        fftw_iodim64 dlast = { padded, 1, 1 };
        for (int a = 0; a < D - 1; a++) {            // loops over the prefix axes, m lines each
            long long is = 1, os = H;
            for (int b = a + 1; b < D; b++)     is *= padded;
            for (int b = a + 1; b < D - 1; b++) os *= padded;
            hm[nh++] = (fftw_iodim64){ m, is, os };
        }
        pass[npass++] = fftw_plan_guru64_dft_r2c(1, &dlast, nh, hm, in_r, spec, FFTW_MEASURE);
        for (int a = D - 2; a >= 0; a--) {
            long long sa = H;
            for (int b = a + 1; b < D - 1; b++) sa *= padded;
            fftw_iodim64 da = { padded, sa, sa };
            nh = 0;
            for (int b = 0; b < D - 1; b++) {
                if (b == a) continue;
                long long sb = H;
                for (int c = b + 1; c < D - 1; c++) sb *= padded;
                hm[nh++] = (fftw_iodim64){ (b < a) ? m : padded, sb, sb };
            }
            hm[nh++] = (fftw_iodim64){ H, 1, 1 };
            pass[npass++] = fftw_plan_guru64_dft(1, &da, nh, hm, spec, spec, FFTW_FORWARD, FFTW_MEASURE);
        }
    }
    fftw_plan plan_inv = fftw_plan_dft_c2r(D, dims, spec, in_r,
                                           FFTW_MEASURE | FFTW_DESTROY_INPUT);
    for (int i = 0; i < npass; i++)
        if (!pass[i]) { fprintf(stderr, "Error: FFTW forward plan failed\n"); exit(1); }
    if (!plan_inv) { fprintf(stderr, "Error: FFTW inverse plan failed\n"); exit(1); }

    { FILE *wf = fopen(wisdom_path, "w"); if (wf) { fftw_export_wisdom_to_file(wf); fclose(wf); } }

    // ---- fill: the spectrum buffer must be zero wherever a later pass reads a
    // line that an earlier pass skipped; the real buffer is only read on the
    // m^(D-1) non-zero lines, each written here as m counts followed by m zeros.
    acs_par_zero(spec, sizeof(fftw_complex) * (size_t)complex_size);
    long long nlines = 1; for (int k = 0; k < D - 1; k++) nlines *= m;
    #pragma omp parallel for schedule(static)
    for (long long l = 0; l < nlines; l++) {
        int c[MAX_DIM]; long long t = l, p = 0;
        for (int k = D - 2; k >= 0; k--) { c[k] = (int)(t % m); t /= m; }
        for (int k = 0; k < D - 1; k++) p = p * padded + c[k];
        double *row = in_r + p * (long long)padded;
        const int *g = grid_flat + l * (long long)m;
        for (int q = 0; q < m; q++) row[q] = (double)g[q];
        memset(row + m, 0, sizeof(double) * (size_t)(padded - m));
    }

    for (int i = 0; i < npass; i++) fftw_execute(pass[i]);

    #pragma omp parallel for
    for (long long i = 0; i < complex_size; i++) {
        double re = creal(spec[i]);
        double im = cimag(spec[i]);
        spec[i] = (re * re + im * im) + 0.0 * I;
    }

    fftw_execute(plan_inv);

    for (int i = 0; i < npass; i++) fftw_destroy_plan(pass[i]);
    fftw_destroy_plan(plan_inv);
    acs_big_free(spec);

    *norm_out = 1.0 / (double)real_size;
    *time_autocorr = get_wall_time() - t0;
    return in_r;   // caller must acs_big_free(in_r)
}

typedef struct {
    int  disp[MAX_DIM];
    long long pair_count;
    int  bin_min, bin_max;
    double d_min, d_max;
    char is_single_bin;
    char is_intra;
} DispTaskND;

static int cmp_tasks_desc_nD(const void *a, const void *b) {
    const DispTaskND *ta = (const DispTaskND *)a;
    const DispTaskND *tb = (const DispTaskND *)b;
    long long ca = ta->is_single_bin ? 0 : ta->pair_count;
    long long cb = tb->is_single_bin ? 0 : tb->pair_count;
    if (ca != cb) return (ca > cb) ? -1 : 1;
    return 0;
}

// Is `disp` a canonical (upper-half) representative?  Scan k=0..D-1; the first
// non-zero coordinate must be positive.  All-zero disp is canonical.
// At D=2 this becomes: dx>0, OR (dx==0 AND dy>=0) -- matches the 2D file's
// convention.
static inline int disp_is_canonical(const int *disp, int D) {
    for (int k = 0; k < D; k++) {
        if (disp[k] > 0) return 1;
        if (disp[k] < 0) return 0;
    }
    return 1;
}

// Row-merge fallback for an arbitrary D-dim displacement.  Walk the
// non-empty cells; for each, look up partner cell + disp in the flat grid.
static void row_merge_displacement(const LeafGrid *lg, const int *disp,
                                   long long *histogram, const BinSpec *bs,
                                   Statistics *stats) {
    int D = g_dim;
    int m = lg->m;
    for (int k_idx = 0; k_idx < lg->num_non_empty; k_idx++) {
        const CellCoord *cc1 = &lg->non_empty_cells[k_idx];
        int partner_cell[MAX_DIM];
        int oor = 0;
        for (int k = 0; k < D; k++) {
            partner_cell[k] = cc1->cell[k] + disp[k];
            if (partner_cell[k] < 0 || partner_cell[k] >= m) { oor = 1; break; }
        }
        if (oor) continue;
        long long pflat = grid_index_from_cell(partner_cell, m, D);
        if (lg->grid_flat[pflat] == 0) continue;
        TreeNode *cell1 = lg->node_map_flat[grid_index_from_cell(cc1->cell, m, D)];
        TreeNode *cell2 = lg->node_map_flat[pflat];
        CellCoord cc2;
        for (int k = 0; k < D; k++) {
            cc2.cell[k] = partner_cell[k];
            cc2.blo[k] = (float)cell2->lo[k];
            cc2.bhi[k] = (float)cell2->hi[k];
        }
        for (int k = D; k < MAX_DIM; k++) { cc2.cell[k]=0; cc2.blo[k]=0; cc2.bhi[k]=0; }
        cc2.count = cell2->count;
        process_cell_pair(cell1, cell2, cc1, &cc2, histogram, bs, 0, stats);
    }
}

void compute_histogram_autocorrelation_nD(TreeNode *root, int tree_depth,
                                          long long *histogram, const BinSpec *bs,
                                          int num_threads, Statistics *stats) {
    int num_bins = bs->num_bins;
    int D = g_dim;

    printf("   Building leaf grid (flat m^D)...\n");
    double t_grid0 = get_wall_time();
    long long intra_fast = 0;             // approximate mode: intra-cell pair total from the counts
    LeafGrid *lg = g_approx_mode ? build_leaf_grid_counts(tree_depth, &intra_fast)
                                 : build_leaf_grid(root, tree_depth);
    printf("   Leaf grid time: %.6f s\n", get_wall_time() - t_grid0);
    int m = lg->m;
    long long grid_stride = lg->stride;
    long long ac_per_axis = 2 * m - 1;
    long long ac_size = 1; for (int k = 0; k < D; k++) ac_size *= ac_per_axis;

    printf("   Grid size: m=%d, D=%d, total cells: %lld\n", m, D, grid_stride);
    printf("   Non-empty cells: %d (%.2f%% occupancy)\n",
           lg->num_non_empty, 100.0 * lg->num_non_empty / (double)grid_stride);
    {
        long long pad_doubles = 1;
        for (int k = 0; k < D; k++) pad_doubles *= (2 * m);
        printf("   Computing %dD autocorrelation (padded side %d, %lld doubles)...\n",
               D, 2 * m, pad_doubles);
    }

    // Same padded-output FFT as the ring method: read the raw (2m)^D buffer
    // in place (value = in_r[idx] * norm) instead of first copying it into a
    // (2m-1)^D array.  The scans below walk that buffer in memory order and
    // decode each index into its displacement; the set of displacements (and
    // so the histogram) is the same as before.
    double time_autocorr;
    double norm;
    double *in_r = compute_autocorrelation_padded_nD(lg->grid_flat, m,
                                                     num_threads,
                                                     &time_autocorr, &norm);
    const int padded = 2 * m;
    long long pad_size = 1; for (int k = 0; k < D; k++) pad_size *= padded;
    printf("   Autocorrelation time: %.6f s\n", time_autocorr);

    if (g_approx_mode) {
        // Approximate mode: Algorithm 2, lines 4-8 in one pass.  For every occupied canonical class, compute the
        // distance bounds and buckets, then add the count to its bucket or split it with Distribute.  No task
        // records are stored.  Exact mode keeps the task list below, which it sorts by pair count to balance the
        // point-to-point work across threads.
        double t_fused_start = get_wall_time();
        long long intra_pair_count = intra_fast;
        #pragma omp parallel
        {
            long long *local_histogram = (long long*)calloc(num_bins, sizeof(long long));
            Statistics local_stats = {0};
            #pragma omp for schedule(static) nowait
            for (long long in_idx = 0; in_idx < pad_size; in_idx++) {
                // Decode the padded index into a signed displacement: digit u in
                // [0, m-1] is +u, digit in [m+1, 2m-1] is u - 2m; u == m is the
                // unused wrap entry (no displacement of +-m exists).
                int dvec[MAX_DIM]; long long tt = in_idx; int valid = 1;
                for (int k = D - 1; k >= 0; k--) {
                    int u = (int)(tt % padded);
                    tt /= padded;
                    if (u == m) { valid = 0; break; }
                    dvec[k] = (u < m) ? u : u - padded;
                }
                if (!valid || !disp_is_canonical(dvec, D)) continue;
                long long pair_count = (long long)round(in_r[in_idx] * norm);
                if (pair_count == 0) continue;
                int all_zero = 1;
                for (int k = 0; k < D; k++) if (dvec[k] != 0) { all_zero = 0; break; }
                if (all_zero) pair_count = intra_pair_count;
                double d_min, d_max;
                get_displacement_distance_range_nD(dvec, lg->cell_size, &d_min, &d_max);
                int bmin = binspec_bin(bs, d_min);
                int bmax = binspec_bin(bs, d_max);
                if (bmin == bmax) {
                    local_histogram[bmin] += pair_count;
                    local_stats.pruned_pairs += pair_count;
                    local_stats.coarse_resolved_pairs += pair_count;
                    local_stats.prune_operations++;
                } else {
                    distribute_pairs_heuristic_disp(pair_count, d_min, d_max, bmin, bmax,
                                                    local_histogram, bs, &local_stats);
                }
            }
            #pragma omp critical
            {
                for (int b = 0; b < num_bins; b++) histogram[b] += local_histogram[b];
                stats->exact_distance_computations += local_stats.exact_distance_computations;
                stats->pruned_pairs                += local_stats.pruned_pairs;
                stats->leaf_comparisons            += local_stats.leaf_comparisons;
                stats->prune_operations            += local_stats.prune_operations;
                stats->displacement_distance_calls += local_stats.displacement_distance_calls;
                stats->coarse_resolved_pairs       += local_stats.coarse_resolved_pairs;
            }
            free(local_histogram);
        }
        printf("   Fused classification and bucket assignment (%.6f s)\n", get_wall_time() - t_fused_start);
        acs_big_free(in_r);
        free_leaf_grid(lg);
        return;
    }

    // Build displacement tasks (exact mode).
    printf("   Building displacement tasks (ac_size=%lld)...\n", ac_size);
    double t_build_start = get_wall_time();
    DispTaskND **t_bufs = (DispTaskND**)calloc(num_threads, sizeof(DispTaskND*));
    long long *t_counts = (long long*)calloc(num_threads, sizeof(long long));
    long long *t_caps   = (long long*)calloc(num_threads, sizeof(long long));
    for (int t = 0; t < num_threads; t++) {
        long long cap = (ac_size / num_threads) + 64;
        if (cap > 1<<20) cap = 1<<20;  // start modest; realloc as needed
        t_bufs[t] = (DispTaskND*)malloc((size_t)cap * sizeof(DispTaskND));
        t_caps[t] = cap;
    }

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        DispTaskND *buf = t_bufs[tid];
        long long cnt = 0;
        long long cap = t_caps[tid];

        #pragma omp for schedule(static)
        for (long long in_idx = 0; in_idx < pad_size; in_idx++) {
            // Decode the padded index into a signed displacement: digit u in
            // [0, m-1] is +u, digit in [m+1, 2m-1] is u - 2m; u == m is the
            // unused wrap entry (no displacement of +-m exists).
            int dvec[MAX_DIM]; long long tt = in_idx; int valid = 1;
            for (int k = D - 1; k >= 0; k--) {
                int u = (int)(tt % padded);
                tt /= padded;
                if (u == m) { valid = 0; break; }
                dvec[k] = (u < m) ? u : u - padded;
            }
            if (!valid || !disp_is_canonical(dvec, D)) continue;
            long long pair_count = (long long)round(in_r[in_idx] * norm);
            if (pair_count == 0) continue;

            double d_min, d_max;
            get_displacement_distance_range_nD(dvec, lg->cell_size, &d_min, &d_max);
            int bmin = binspec_bin(bs, d_min);
            int bmax = binspec_bin(bs, d_max);

            if (cnt >= cap) {
                cap *= 2;
                buf = (DispTaskND*)realloc(buf, (size_t)cap * sizeof(DispTaskND));
            }
            DispTaskND *tp = &buf[cnt++];
            for (int k = 0; k < MAX_DIM; k++) tp->disp[k] = (k < D) ? dvec[k] : 0;
            tp->pair_count = pair_count;
            tp->bin_min = bmin;
            tp->bin_max = bmax;
            tp->d_min = d_min;
            tp->d_max = d_max;
            tp->is_single_bin = (bmin == bmax) ? 1 : 0;
            int all_zero = 1;
            for (int k = 0; k < D; k++) if (dvec[k] != 0) { all_zero = 0; break; }
            tp->is_intra = all_zero ? 1 : 0;
        }
        t_bufs[tid] = buf;
        t_counts[tid] = cnt;
        t_caps[tid] = cap;
    }

    long long num_tasks = 0;
    for (int t = 0; t < num_threads; t++) num_tasks += t_counts[t];
    DispTaskND *tasks = (DispTaskND*)malloc((size_t)num_tasks * sizeof(DispTaskND));
    long long pos = 0;
    for (int t = 0; t < num_threads; t++) {
        memcpy(tasks + pos, t_bufs[t],
               (size_t)t_counts[t] * sizeof(DispTaskND));
        pos += t_counts[t];
        free(t_bufs[t]);
    }
    free(t_bufs); free(t_counts); free(t_caps);

    if (!g_approx_mode) qsort(tasks, num_tasks, sizeof(DispTaskND), cmp_tasks_desc_nD);
    double t_build = get_wall_time() - t_build_start;
    printf("   Built %lld displacement tasks (%.3f s)\n", num_tasks, t_build);

    // Intra-cell pair count (NOT from the autocorrelation, which counts ordered self-pairs).
    long long intra_pair_count = 0;
    for (int k = 0; k < lg->num_non_empty; k++) {
        long long c = lg->non_empty_cells[k].count;
        intra_pair_count += c * (c - 1) / 2;
    }

    #pragma omp parallel
    {
        long long *local_histogram = (long long*)calloc(num_bins, sizeof(long long));
        Statistics local_stats = {0};

        #pragma omp for schedule(dynamic, 1) nowait
        for (long long ti = 0; ti < num_tasks; ti++) {
            DispTaskND *tp = &tasks[ti];
            long long pair_count = tp->is_intra ? intra_pair_count : tp->pair_count;


            if (tp->is_single_bin) {
                local_histogram[tp->bin_min] += pair_count;
                local_stats.pruned_pairs += pair_count;
                local_stats.coarse_resolved_pairs += pair_count;
                local_stats.prune_operations++;
            } else {
                if (g_approx_mode) {
                    distribute_pairs_heuristic_disp(
                        pair_count, tp->d_min, tp->d_max,
                        tp->bin_min, tp->bin_max,
                        local_histogram, bs, &local_stats);
                } else if (tp->is_intra) {
                    for (int k = 0; k < lg->num_non_empty; k++) {
                        long long flat = grid_index_from_cell(
                            lg->non_empty_cells[k].cell, m, D);
                        TreeNode *cell = lg->node_map_flat[flat];
                        if (cell && cell->count > 1) {
                            process_cell_pair(cell, cell,
                                              &lg->non_empty_cells[k],
                                              &lg->non_empty_cells[k],
                                              local_histogram, bs, 1,
                                              &local_stats);
                        }
                    }
                } else {
                    row_merge_displacement(lg, tp->disp,
                                           local_histogram, bs, &local_stats);
                }
            }
        }

        #pragma omp critical
        {
            for (int b = 0; b < num_bins; b++) histogram[b] += local_histogram[b];
            stats->exact_distance_computations += local_stats.exact_distance_computations;
            stats->pruned_pairs                += local_stats.pruned_pairs;
            stats->leaf_comparisons            += local_stats.leaf_comparisons;
            stats->prune_operations            += local_stats.prune_operations;
            stats->displacement_distance_calls += local_stats.displacement_distance_calls;
            stats->coarse_resolved_pairs       += local_stats.coarse_resolved_pairs;
        }
        free(local_histogram);
    }

    free(tasks);
    acs_big_free(in_r);
    free_leaf_grid(lg);
}

// ============================================================================
// RING ENUMERATION (RE) OVER LEAF AUTOCORRELATION MATRIX
// ============================================================================
//
// Idea. The leaf autocorrelation M_leaf[dx_0, ..., dx_{D-1}] caches the pair
// count at every cell displacement.  The map disp -> bin (via d_min, d_max and
// binspec_bin) is geometric -- independent of the points.  For fixed values
// of the first D-1 axes (a "prefix"), the map (bmin(|q|), bmax(|q|)) is
// monotone non-decreasing in |q| = |dx_{D-1}|.  So along each prefix's
// last-axis "row" the canonical-|q| range decomposes into intervals where
// (bmin, bmax) is constant: resolved-in-bin-k intervals (bmin == bmax == k)
// alternating with straddler runs (bmin < bmax).
//
// The two transitions in (bmin, bmax) are captured by two anchor arrays per
// prefix:
//   Bmax[k] = smallest |q| with d_max(|q|) >= edges[k]    (smallest |q| with
//             bmax >= k)
//   Bmin[k] = smallest |q| with d_min(|q|) >= edges[k]    (smallest |q| with
//             bmin >= k)
// Both are derived in closed form from the bound geometry (one inverse-sqrt
// per bin), so the whole row's bin-membership table is 2 * num_bins integers.
// Bmin[k] >= Bmax[k] always (because d_max >= d_min), so:
//   resolved-in-bin-k  : |q| in [Bmin[k], Bmax[k+1] - 1]
//   straddler-bmin=k   : |q| in [Bmax[k+1], Bmin[k+1] - 1]
// Resolved intervals contribute as a tight contiguous sum over M_leaf; that
// sum has no per-cell bin computation, no branch.  Straddler cells get the
// usual per-displacement straddler treatment (heuristic in approx mode, row-
// merge cell-pair walk in exact mode).
//
// In n-D, "row" means: hold all but the last axis fixed.  The prefix is the
// (D-1)-vector (dx_0, ..., dx_{D-2}) -- iterated in canonical order to avoid
// double counting (first nonzero axis must be positive; an all-zero prefix
// further restricts the last axis to |q| >= 0).  For prefixes with at least
// one nonzero coordinate, the canonical convention allows BOTH signs on the
// last axis, so we sum M_leaf over the resolved positive-q interval plus its
// mirror negative-q interval.
//
// The data structure is literally just M_leaf plus the implicit anchor map;
// nothing else is built.  No pyramid, no propagation, no resolve mask.

// ----------------------------------------------------------------------------
// Anchor inversion.  For the given (D-1)-vector prefix:
//   S_a = sum_{k<D-1} max(|prefix_k| - 1, 0)^2
//   S_b = sum_{k<D-1} (|prefix_k| + 1)^2
// Last-axis distance bounds:
//   d_max(|q|)^2 / cell^2 = S_b + (|q| + 1)^2
//   d_min(|q|)^2 / cell^2 = S_a + max(|q| - 1, 0)^2
//
// Bmax[k] = smallest integer |q| >= 0 with d_max(|q|) >= edges[k].
//           (|q|+1)^2 >= R_k^2 - S_b  with R_k = edges[k] / cell.
//           If R_k^2 <= S_b: Bmax[k] = 0.
//           Else: |q| >= ceil(sqrt(R_k^2 - S_b)) - 1, clamped to >=0.
// Bmin[k] = smallest integer |q| >= 0 with d_min(|q|) >= edges[k].
//           If R_k^2 <= S_a: Bmin[k] = 0 (any |q| works, even |q|=0 gives
//                                          d_min^2/cell^2 = S_a >= R_k^2).
//           Else: need (|q|-1)^2 >= R_k^2 - S_a with |q|>=1, so
//                 |q| >= ceil(sqrt(R_k^2 - S_a)) + 1.
//
// Endpoints ARE nudged (anchor_dmax_reaches / anchor_dmin_reaches) against the
// actual d_min, d_max to absorb any sqrt-rounding mismatch with how the rest of the code classifies
// cells (so bit-identical histograms with the autocorr method when straddler
// handling matches).
//
// Returns 0..num_bins anchors (one per bin edge plus the upper edge), so
// each output array has num_bins + 1 slots.  Anchors are non-decreasing.
//
// Rk2[] is a per-row-INVARIANT precomputation: Rk2[k] = (edges[k] / cell)^2.
// Computing it once globally (rather than per row) lifts num_bins+1
// divisions and multiplications out of every prefix iteration.

// Nudging predicates: evaluate the bin of d_max(q) / d_min(q) EXACTLY the way
// the autocorr method does (same summation order as
// get_displacement_distance_range_nD: prefix axes first, last axis last; then
// binspec_bin), so that anchors agree with its classification even when a
// boundary falls within floating-point rounding of an integer |q|.
static inline int anchor_dmax_reaches(double S_b, int q, double cell,
                                      const BinSpec *bs, int k) {
    double bq = (double)(q + 1);
    double d = cell * sqrt(S_b + bq * bq);
    if (k >= bs->num_bins) return d >= bs->edges[bs->num_bins];
    // Variable-width buckets: binspec_bin(d) >= k  <=>  d >= edges[k]  (k >= 1),
    // so the binary search is not needed.  (Uniform buckets keep the division
    // form, whose rounding the autocorr method shares.)
    if (!bs->is_uniform) return d >= bs->edges[k];
    return binspec_bin(bs, d) >= k;
}
static inline int anchor_dmin_reaches(double S_a, int q, double cell,
                                      const BinSpec *bs, int k) {
    double aq = (q > 0) ? (double)(q - 1) : 0.0;
    double d = cell * sqrt(S_a + aq * aq);
    if (k >= bs->num_bins) return d >= bs->edges[bs->num_bins];
    if (!bs->is_uniform) return d >= bs->edges[k];
    return binspec_bin(bs, d) >= k;
}

static inline void compute_row_anchors(double S_a, double S_b,
                                       int num_bins, const double *Rk2,
                                       int m, double cell, const BinSpec *bs,
                                       int *Bmax, int *Bmin) {
    Bmax[0] = 0;
    Bmin[0] = 0;
    for (int k = 1; k <= num_bins; k++) {
        double Rk2k = Rk2[k];

        // ----- Bmax[k]: smallest |q| with d_max(|q|) >= edges[k].
        int hi_anchor;
        if (Rk2k <= S_b) {
            hi_anchor = 0;
        } else {
            double need = sqrt(Rk2k - S_b);
            hi_anchor = (int)ceil(need) - 1;
            if (hi_anchor < 0) hi_anchor = 0;
        }
        if (hi_anchor > m) hi_anchor = m;
        // nudge: smallest q in [0, m] with bin(d_max(q)) >= k, by the autocorr method's arithmetic
        while (hi_anchor > 0 && anchor_dmax_reaches(S_b, hi_anchor - 1, cell, bs, k)) hi_anchor--;
        while (hi_anchor < m && !anchor_dmax_reaches(S_b, hi_anchor, cell, bs, k)) hi_anchor++;
        Bmax[k] = hi_anchor;

        // ----- Bmin[k]: smallest |q| with d_min(|q|) >= edges[k].
        int lo_anchor;
        if (Rk2k <= S_a) {
            lo_anchor = 0;
        } else {
            double need = sqrt(Rk2k - S_a);
            lo_anchor = (int)ceil(need) + 1;
            if (lo_anchor < 1) lo_anchor = 1;
        }
        if (lo_anchor > m) lo_anchor = m;
        while (lo_anchor > 0 && anchor_dmin_reaches(S_a, lo_anchor - 1, cell, bs, k)) lo_anchor--;
        while (lo_anchor < m && !anchor_dmin_reaches(S_a, lo_anchor, cell, bs, k)) lo_anchor++;
        Bmin[k] = lo_anchor;
    }
}


// Worker that processes the rows for one fixed "outermost" axis value dx0,
// recursing over the rest of the prefix coordinates in canonical order.
//
// `prefix` is a length-D buffer; we fill prefix[0..D-2] during recursion and
// the function calls itself recursively, processing the last axis at the leaf
// of the recursion.

typedef struct {
    int D;
    int m;
    long long ac_per_axis;
    const double *ac;          // M_leaf, double precision (no integer conversion) -- legacy
    const double *in_r;        // padded FFTW output (raw, un-normalized) -- preferred
    double norm;               // multiply in_r reads by this to get pair counts
    const LeafGrid *lg;
    const BinSpec *bs;
    double cell;
    const double *Rk2;         // precomputed (edges[k]/cell)^2, length num_bins+1
    long long *local_hist;
    Statistics *local_stats;
    int *Bmax;   // scratch arrays of size num_bins + 1
    int *Bmin;
    int *signed_disp;          // scratch buffer of length MAX_DIM
    long long *r_count;        // [diag] resolved intervals
    long long *r_pairs;        // [diag] resolved pair count
    long long *s_count;        // [diag] straddler cells processed
    double *vbuf;              // straddler batch: 8 arrays of m doubles (lazily allocated)
    int *segbuf;               // batch segments: start[m+1], bucket[m]
    int nv, nseg;              // staged cells / segments in the current row
} RingWorker;

// Convert a canonical signed displacement to its flat index in ac[].
// Layout: ac[ (d_0 + m-1) * (2m-1)^(D-1) + (d_1 + m-1) * (2m-1)^(D-2) + ... ].
static inline long long ac_index_from_disp(const int *disp, int D, int m,
                                           long long ac_per_axis) {
    long long idx = 0;
    for (int k = 0; k < D; k++) idx = idx * ac_per_axis + (disp[k] + (m - 1));
    return idx;
}

// Process a fully-specified canonical prefix's last-axis row.  The prefix
// occupies disp[0..D-2]; this function sums over |q| = dx_{D-1} according to
// the row's anchor decomposition.  `prefix_has_nonzero` tells us whether the
// prefix has any nonzero coordinate (so the last axis is signed-free) or is
// all zero (last axis restricted to >= 0).
//
// Approx-mode straddlers go through distribute_pairs_heuristic_disp.
// Exact-mode straddlers go through row_merge_displacement.

// ---- RE optimizations (prototype) --------------------------------------------
// (1) Last-axis prefix sums: the canonical rows of the padded autocorrelation are
//     replaced, in place, by running sums of the rounded pair counts
//     (P[q] = sum_{j<=q} count(prefix, +j);  Pn[q] = sum_{1<=j<=q} count(prefix, -j),
//     stored at row[2m - q]).  A resolved interval is then two lookups instead of
//     a sum over its cells; a single count is P[q] - P[q-1].
// (2) Anchor window: a row only meets buckets k_lo..k_hi, where
//     k_lo = bin(d_min at |q|=0) and k_hi = bin(d_max at |q|=m-1); anchors are
//     computed for that window only.
// (3) Direct rows: when the window holds more buckets than the row has cells
//     (times g_re_direct_ratio), anchors cannot pay off, so the row is classified
//     cell by cell.  RE_DIRECT_RATIO=0 disables this.
static double g_re_direct_ratio = 4.0;

static inline long long re_cnt_pos(const double *row_pos, int q) {
    return (long long)(row_pos[q] - (q > 0 ? row_pos[q - 1] : 0.0));
}
static inline long long re_cnt_neg(const double *row_neg, int q) {   // q >= 1
    return (long long)(row_neg[-q] - (q > 1 ? row_neg[-(q - 1)] : 0.0));
}

static inline void compute_row_anchors_window(double S_a, double S_b,
                                              int num_bins, const double *Rk2,
                                              int m, double cell, const BinSpec *bs,
                                              int k_lo, int k_hi,
                                              int *Bmax, int *Bmin) {
    Bmax[k_lo] = 0;
    Bmin[k_lo] = 0;
    for (int k = k_lo + 1; k <= num_bins; k++) {
        if (k > k_hi && k < num_bins) {
            // No cell of this row reaches bucket k: both anchors are m.  Later
            // buckets are never read by the walk, so jump to the last edge.
            Bmax[k] = m; Bmin[k] = m;
            k = num_bins - 1;
            continue;
        }
        double Rk2k = Rk2[k];
        int hi_anchor;
        if (Rk2k <= S_b) hi_anchor = 0;
        else { hi_anchor = (int)ceil(sqrt(Rk2k - S_b)) - 1; if (hi_anchor < 0) hi_anchor = 0; }
        if (hi_anchor > m) hi_anchor = m;
        while (hi_anchor > 0 && anchor_dmax_reaches(S_b, hi_anchor - 1, cell, bs, k)) hi_anchor--;
        while (hi_anchor < m && !anchor_dmax_reaches(S_b, hi_anchor, cell, bs, k)) hi_anchor++;
        Bmax[k] = hi_anchor;
        int lo_anchor;
        if (Rk2k <= S_a) lo_anchor = 0;
        else { lo_anchor = (int)ceil(sqrt(Rk2k - S_a)) + 1; if (lo_anchor < 1) lo_anchor = 1; }
        if (lo_anchor > m) lo_anchor = m;
        while (lo_anchor > 0 && anchor_dmin_reaches(S_a, lo_anchor - 1, cell, bs, k)) lo_anchor--;
        while (lo_anchor < m && !anchor_dmin_reaches(S_a, lo_anchor, cell, bs, k)) lo_anchor++;
        Bmin[k] = lo_anchor;
    }
}

// (4) Variable-width buckets: anchor predicates are one comparison (no binary
//     search), and direct rows track the two bucket indices with cursors.
// (5) Batched straddlers (approximate mode): straddler cells whose range spans
//     exactly two buckets are staged per row in flat arrays and distributed in
//     one branch-free pass (two sqrt, two divisions per cell, auto-vectorised).
//     The arithmetic is that of distribute_pairs_heuristic_disp, operation for
//     operation, so the histogram is unchanged.  RE_VEC=0 disables this.
static int g_re_vec = 1;

// SIMD wrappers for the straddler kernel.  Plain "-O3" will not auto-vectorise
// it (sqrt must preserve errno and the selects guard trapping arithmetic), so
// the kernel is written with intrinsics: 2 doubles per step with SSE2 (always
// present on x86-64), 4 with AVX (-mavx / -march=native).  Every operation is
// the correctly-rounded IEEE one, so each lane equals the scalar code below.
#if defined(__AVX__)
  typedef __m256d rv_t;
  #define RV_W 4
  #define RV_LOAD(p)     _mm256_loadu_pd(p)
  #define RV_STORE(p, v) _mm256_storeu_pd(p, v)
  #define RV_SET1(x)     _mm256_set1_pd(x)
  #define RV_ADD(a, b)   _mm256_add_pd(a, b)
  #define RV_SUB(a, b)   _mm256_sub_pd(a, b)
  #define RV_MUL(a, b)   _mm256_mul_pd(a, b)
  #define RV_DIV(a, b)   _mm256_div_pd(a, b)
  #define RV_SQRT(a)     _mm256_sqrt_pd(a)
  #define RV_MIN(a, b)   _mm256_min_pd(a, b)
  #define RV_MAX(a, b)   _mm256_max_pd(a, b)
  #define RV_GT(a, b)    _mm256_cmp_pd(a, b, _CMP_GT_OQ)
  #define RV_AND(a, b)   _mm256_and_pd(a, b)
#elif defined(__SSE2__)
  typedef __m128d rv_t;
  #define RV_W 2
  #define RV_LOAD(p)     _mm_loadu_pd(p)
  #define RV_STORE(p, v) _mm_storeu_pd(p, v)
  #define RV_SET1(x)     _mm_set1_pd(x)
  #define RV_ADD(a, b)   _mm_add_pd(a, b)
  #define RV_SUB(a, b)   _mm_sub_pd(a, b)
  #define RV_MUL(a, b)   _mm_mul_pd(a, b)
  #define RV_DIV(a, b)   _mm_div_pd(a, b)
  #define RV_SQRT(a)     _mm_sqrt_pd(a)
  #define RV_MIN(a, b)   _mm_min_pd(a, b)
  #define RV_MAX(a, b)   _mm_max_pd(a, b)
  #define RV_GT(a, b)    _mm_cmpgt_pd(a, b)
  #define RV_AND(a, b)   _mm_and_pd(a, b)
#else
  #define RV_W 1
#endif

// floor(x) for 0 <= x < 2^52 using only add/compare: (x + 2^52) - 2^52 is the
// nearest integer; step down by one if it overshot.  Equals (long long)x here.
static inline double re_floor_pos(double x) {
    double t = (x + 0x1p52) - 0x1p52;
    return t - (t > x ? 1.0 : 0.0);
}

// Scalar form of the two-bucket split for one staged cell (reference for the
// SIMD kernel; also handles the tail).  q = |last-axis offset|; buckets
// k = [e0, e1) and k+1 = [e1, e2); np / nn = pair counts at +q / -q.
// out0 / out1 = pairs credited to bucket k / k+1, exactly as two calls of
// distribute_pairs_heuristic_disp (one per sign) would credit them.
static inline void re_split2_scalar(double q, double e0, double e1, double e2,
                                    double np, double nn, double S_a, double S_b,
                                    double cell, double *out0, double *out1) {
    const double aq = (q > 0.0) ? q - 1.0 : 0.0, bq = q + 1.0;
    const double dmin = cell * sqrt(S_a + aq * aq);
    const double dmax = cell * sqrt(S_b + bq * bq);
    const double span = dmax - dmin;                          // > 0 for every displacement
    double ov0 = (e1 < dmax ? e1 : dmax) - (e0 > dmin ? e0 : dmin);
    double ov1 = (e2 < dmax ? e2 : dmax) - (e1 > dmin ? e1 : dmin);
    if (ov0 < 0.0) ov0 = 0.0;
    if (ov1 < 0.0) ov1 = 0.0;
    const double f0 = ov0 / span, f1 = ov1 / span;
    const double p0 = re_floor_pos(f0 * np), p1 = re_floor_pos(f1 * np);
    const double n0 = re_floor_pos(f0 * nn), n1 = re_floor_pos(f1 * nn);
    const double rem = (np - (p0 + p1)) + (nn - (n0 + n1));   // goes to the larger overlap (first on ties)
    const double r1 = (ov1 > ov0) ? rem : 0.0;
    *out0 = (p0 + n0) + (rem - r1);
    *out1 = (p1 + n1) + r1;
}

static void re_flush_bands(RingWorker *w, double S_a, double S_b) {
    const int n = w->nv, m = w->m;
    if (n == 0) { w->nseg = 0; return; }
    double *qf = w->vbuf, *e0 = qf + m, *e1 = e0 + m, *e2 = e1 + m;
    double *np = e2 + m, *nn = np + m, *out0 = nn + m, *out1 = out0 + m;
    const double cell = w->cell;
    int t = 0;
#if RV_W > 1
    {
        const rv_t vSa = RV_SET1(S_a), vSb = RV_SET1(S_b), vcell = RV_SET1(cell);
        const rv_t one = RV_SET1(1.0), zero = RV_SET1(0.0), big = RV_SET1(0x1p52);
        #define RV_FLOOR(dst, x) do { const rv_t x_ = (x); const rv_t t_ = RV_SUB(RV_ADD(x_, big), big); \
                                      (dst) = RV_SUB(t_, RV_AND(RV_GT(t_, x_), one)); } while (0)
        for (; t + RV_W <= n; t += RV_W) {
            const rv_t q = RV_LOAD(qf + t);
            const rv_t aq = RV_MAX(RV_SUB(q, one), zero), bq = RV_ADD(q, one);
            const rv_t dmin = RV_MUL(vcell, RV_SQRT(RV_ADD(vSa, RV_MUL(aq, aq))));
            const rv_t dmax = RV_MUL(vcell, RV_SQRT(RV_ADD(vSb, RV_MUL(bq, bq))));
            const rv_t span = RV_SUB(dmax, dmin);
            const rv_t ve0 = RV_LOAD(e0 + t), ve1 = RV_LOAD(e1 + t), ve2 = RV_LOAD(e2 + t);
            const rv_t ov0 = RV_MAX(RV_SUB(RV_MIN(ve1, dmax), RV_MAX(ve0, dmin)), zero);
            const rv_t ov1 = RV_MAX(RV_SUB(RV_MIN(ve2, dmax), RV_MAX(ve1, dmin)), zero);
            const rv_t f0 = RV_DIV(ov0, span), f1 = RV_DIV(ov1, span);
            const rv_t vnp = RV_LOAD(np + t), vnn = RV_LOAD(nn + t);
            rv_t p0, p1, n0, n1;
            RV_FLOOR(p0, RV_MUL(f0, vnp)); RV_FLOOR(p1, RV_MUL(f1, vnp));
            RV_FLOOR(n0, RV_MUL(f0, vnn)); RV_FLOOR(n1, RV_MUL(f1, vnn));
            const rv_t rem = RV_ADD(RV_SUB(vnp, RV_ADD(p0, p1)), RV_SUB(vnn, RV_ADD(n0, n1)));
            const rv_t r1 = RV_AND(RV_GT(ov1, ov0), rem);
            RV_STORE(out0 + t, RV_ADD(RV_ADD(p0, n0), RV_SUB(rem, r1)));
            RV_STORE(out1 + t, RV_ADD(RV_ADD(p1, n1), r1));
        }
        #undef RV_FLOOR
    }
#endif
    for (; t < n; t++)
        re_split2_scalar(qf[t], e0[t], e1[t], e2[t], np[t], nn[t], S_a, S_b, cell, &out0[t], &out1[t]);
    const int *seg_start = w->segbuf, *seg_k = w->segbuf + (m + 1);
    long long tot = 0, nz = 0;
    for (int sgi = 0; sgi < w->nseg; sgi++) {
        const int a = seg_start[sgi], b = seg_start[sgi + 1];
        double s0 = 0.0, s1 = 0.0, st = 0.0; int z = 0;
        #pragma omp simd reduction(+:s0,s1,st,z)
        for (int t = a; t < b; t++) { s0 += out0[t]; s1 += out1[t]; st += np[t] + nn[t]; z += (np[t] > 0.0) + (nn[t] > 0.0); }
        w->local_hist[seg_k[sgi]]     += (long long)s0;
        w->local_hist[seg_k[sgi] + 1] += (long long)s1;
        tot += (long long)st; nz += z;
    }
    w->local_stats->pruned_pairs += tot;
    w->local_stats->coarse_resolved_pairs += tot;
    (*w->s_count) += nz;
    w->nv = 0; w->nseg = 0;
}

// One displacement with a known count and distance range (straddler or direct row).
static inline void re_emit(RingWorker *w, int *sdisp, long long cnt,
                           double d_min, double d_max, int bmin, int bmax) {
    if (g_approx_mode) {
        distribute_pairs_heuristic_disp(cnt, d_min, d_max, bmin, bmax,
                                        w->local_hist, w->bs, w->local_stats);
    } else {
        row_merge_displacement(w->lg, sdisp, w->local_hist, w->bs, w->local_stats);
    }
    (*w->s_count)++;
}

static void process_prefix_row(int *disp, int prefix_has_nonzero,
                               double S_a, double S_b, RingWorker *w) {
    int D = w->D;
    int m = w->m;
    const BinSpec *bs = w->bs;
    int num_bins = bs->num_bins;
    const double cell = w->cell;

    int *sdisp = w->signed_disp;
    for (int k = 0; k < D; k++) sdisp[k] = disp[k];

    const int padded = 2 * m;
    long long prefix_base = 0;
    for (int k = 0; k < D - 1; k++) {
        int v = disp[k];
        int wv = (v < 0) ? (v + padded) : v;
        prefix_base = prefix_base * (long long)padded + (long long)wv;
    }
    prefix_base *= (long long)padded;
    const double *row_pos = w->in_r + prefix_base;            // P[q]  at row_pos[q],  q in [0, m-1]
    const double *row_neg = w->in_r + prefix_base + padded;   // Pn[q] at row_neg[-q], q in [1, m-1]

    // Buckets this row can touch (same arithmetic as the anchor predicates).
    const double bm = (double)m;
    const int k_lo = binspec_bin(bs, cell * sqrt(S_a + 0.0 * 0.0));
    const int k_hi = binspec_bin(bs, cell * sqrt(S_b + bm * bm));

    if (g_re_direct_ratio > 0.0 && (double)(k_hi - k_lo) * g_re_direct_ratio >= (double)m) {
        // ---- Direct row: classify every cell (no anchors).
        const int var_bins = !bs->is_uniform;
        int cmin = 0, cmax = 0;     // variable-width buckets: both indices only move up along the row
        for (int q = 0; q < m; q++) {
            long long cnt_pos = re_cnt_pos(row_pos, q);
            long long cnt_neg = (prefix_has_nonzero && q > 0) ? re_cnt_neg(row_neg, q) : 0;
            if (cnt_pos <= 0 && cnt_neg <= 0) continue;
            double aq = (q > 0) ? (double)(q - 1) : 0.0;
            double bq = (double)(q + 1);
            double d_min = cell * sqrt(S_a + aq * aq);
            double d_max = cell * sqrt(S_b + bq * bq);
            int bmin, bmax;
            if (var_bins) {
                while (cmin + 1 < num_bins && bs->edges[cmin + 1] <= d_min) cmin++;
                if (cmax < cmin) cmax = cmin;
                while (cmax + 1 < num_bins && bs->edges[cmax + 1] <= d_max) cmax++;
                bmin = cmin; bmax = cmax;
            } else { bmin = binspec_bin(bs, d_min); bmax = binspec_bin(bs, d_max); }
            if (bmin == bmax) {
                long long add = (cnt_pos > 0 ? cnt_pos : 0) + (cnt_neg > 0 ? cnt_neg : 0);
                w->local_hist[bmin] += add;
                w->local_stats->pruned_pairs += add;
                w->local_stats->coarse_resolved_pairs += add;
                (*w->r_pairs) += add;
            } else {
                if (cnt_pos > 0) { sdisp[D - 1] = q;  re_emit(w, sdisp, cnt_pos, d_min, d_max, bmin, bmax); }
                if (cnt_neg > 0) { sdisp[D - 1] = -q; re_emit(w, sdisp, cnt_neg, d_min, d_max, bmin, bmax); }
            }
        }
        return;
    }

    compute_row_anchors_window(S_a, S_b, num_bins, w->Rk2, m, cell, bs, k_lo, k_hi, w->Bmax, w->Bmin);

    // Batched straddlers: approximate mode only, and only while every count is
    // exactly representable through the double arithmetic (total pairs < 2^52).
    const int batch = g_approx_mode && g_re_vec;
    double *qf = NULL, *e0 = NULL, *e1 = NULL, *e2 = NULL, *np = NULL, *nn = NULL;
    int *seg_start = NULL, *seg_k = NULL;
    if (batch) {
        if (!w->vbuf) {
            w->vbuf = (double*)malloc((size_t)8 * m * sizeof(double));
            w->segbuf = (int*)malloc((size_t)(2 * m + 2) * sizeof(int));
        }
        qf = w->vbuf; e0 = qf + m; e1 = e0 + m; e2 = e1 + m; np = e2 + m; nn = np + m;
        seg_start = w->segbuf; seg_k = w->segbuf + (m + 1);
        w->nv = 0; w->nseg = 0;
    }

    for (int k = k_lo; k < num_bins; k++) {
        int lo = w->Bmin[k];
        int hi_excl = w->Bmax[k + 1];
        int hi = hi_excl - 1;
        if (lo > m - 1) break;
        if (hi > m - 1) hi = m - 1;

        if (lo <= hi) {
            // --- Resolved interval: two prefix-sum lookups per side.
            long long add = (long long)(row_pos[hi] - (lo > 0 ? row_pos[lo - 1] : 0.0));
            if (prefix_has_nonzero) {
                int mlo = (lo == 0) ? 1 : lo;
                if (mlo <= hi)
                    add += (long long)(row_neg[-hi] - (mlo > 1 ? row_neg[-(mlo - 1)] : 0.0));
            }
            if (add != 0) {
                w->local_hist[k] += add;
                w->local_stats->pruned_pairs += add;
                w->local_stats->coarse_resolved_pairs += add;
                (*w->r_pairs) += add;
            }
            w->local_stats->prune_operations++;
            (*w->r_count)++;
        }

        // --- Straddler band for bmin = k: |q| in [max(Bmin[k], Bmax[k+1]), Bmin[k+1] - 1].
        int strad_lo = hi_excl;
        if (strad_lo < lo) strad_lo = lo;
        int strad_hi = w->Bmin[k + 1] - 1;
        if (strad_hi > m - 1) strad_hi = m - 1;
        if (strad_lo < 0) strad_lo = 0;
        if (strad_lo <= strad_hi) {
            const int bmin_fixed = (k < num_bins) ? k : (num_bins - 1);
            int bmax_cur = k + 1;
            int q = strad_lo;
            while (q <= strad_hi) {
                // Run of cells sharing the same upper bucket.
                while (bmax_cur < num_bins && w->Bmax[bmax_cur + 1] <= q) bmax_cur++;
                int bmax_eff = (bmax_cur < num_bins) ? bmax_cur : (num_bins - 1);
                int q_end = strad_hi;
                if (bmax_cur < num_bins && w->Bmax[bmax_cur + 1] - 1 < q_end) q_end = w->Bmax[bmax_cur + 1] - 1;
                if (batch && bmax_eff == bmin_fixed + 1) {
                    // Stage the run for the vectorised two-bucket pass.
                    const double ea = bs->edges[k], eb = bs->edges[k + 1], ec = bs->edges[k + 2];
                    int t = w->nv;
                    seg_start[w->nseg] = t; seg_k[w->nseg] = k; w->nseg++;
                    for (int qq = q; qq <= q_end; qq++, t++) {
                        qf[t] = (double)qq; e0[t] = ea; e1[t] = eb; e2[t] = ec;
                        np[t] = row_pos[qq] - (qq > 0 ? row_pos[qq - 1] : 0.0);
                        nn[t] = (prefix_has_nonzero && qq > 0) ? row_neg[-qq] - (qq > 1 ? row_neg[-(qq - 1)] : 0.0) : 0.0;
                    }
                    w->nv = t; seg_start[w->nseg] = t;
                } else {
                    for (int qq = q; qq <= q_end; qq++) {
                        long long cnt_pos = re_cnt_pos(row_pos, qq);
                        long long cnt_neg = (prefix_has_nonzero && qq > 0) ? re_cnt_neg(row_neg, qq) : 0;
                        if (cnt_pos <= 0 && cnt_neg <= 0) continue;
                        double aq = (qq > 0) ? (double)(qq - 1) : 0.0;
                        double bq = (double)(qq + 1);
                        double d_min = cell * sqrt(S_a + aq * aq);
                        double d_max = cell * sqrt(S_b + bq * bq);
                        if (cnt_pos > 0) { sdisp[D - 1] = qq;  re_emit(w, sdisp, cnt_pos, d_min, d_max, bmin_fixed, bmax_eff); }
                        if (cnt_neg > 0) { sdisp[D - 1] = -qq; re_emit(w, sdisp, cnt_neg, d_min, d_max, bmin_fixed, bmax_eff); }
                    }
                }
                q = q_end + 1;
            }
        }
    }
    if (batch) re_flush_bands(w, S_a, S_b);

    // Tail beyond the last bucket's upper edge (clamped to the last bucket).
    int tail_lo = w->Bmin[num_bins];
    if (tail_lo < 0) tail_lo = 0;
    if (tail_lo < m) {
        const int bclamp = num_bins - 1;
        for (int q = tail_lo; q < m; q++) {
            long long cnt_pos = re_cnt_pos(row_pos, q);
            long long cnt_neg = (prefix_has_nonzero && q > 0) ? re_cnt_neg(row_neg, q) : 0;
            if (cnt_pos <= 0 && cnt_neg <= 0) continue;
            double aq = (q > 0) ? (double)(q - 1) : 0.0;
            double bq = (double)(q + 1);
            double d_min = cell * sqrt(S_a + aq * aq);
            double d_max = cell * sqrt(S_b + bq * bq);
            if (cnt_pos > 0) { sdisp[D - 1] = q;  re_emit(w, sdisp, cnt_pos, d_min, d_max, bclamp, bclamp); }
            if (cnt_neg > 0) { sdisp[D - 1] = -q; re_emit(w, sdisp, cnt_neg, d_min, d_max, bclamp, bclamp); }
        }
    }
}

// Recursive prefix enumeration over axes [axis .. D-2] in canonical order.
// `disp[0..axis-1]` is already filled.  `prefix_any_nonzero` tracks whether
// any of those filled coordinates is nonzero.  `prefix_strictly_pos_first` is
// 1 if the canonical positivity constraint has already been satisfied (i.e.,
// the first nonzero among the filled coordinates is positive) -- this lets us
// freely enumerate signs from the next axis onward.  S_a, S_b are the
// running absolute-value sums for the prefix.

static void ring_recurse_prefix(int axis, int *disp,
                                int prefix_any_nonzero,
                                int prefix_canonical_settled,
                                double S_a, double S_b,
                                RingWorker *w) {
    int D = w->D;
    int m = w->m;

    if (axis == D - 1) {
        // Prefix complete (length D-1).  Process the last-axis row.
        process_prefix_row(disp, prefix_any_nonzero, S_a, S_b, w);
        return;
    }

    // Determine the signed range for this axis under canonical order:
    //   - if prefix is all-zero so far (prefix_any_nonzero == 0):
    //       this axis can be 0 or positive (since the first nonzero must be
    //       positive); explore disp[axis] = 0..m-1.
    //   - else (prefix_canonical_settled == 1 already):
    //       this axis is free; explore disp[axis] = -(m-1)..m-1.
    int lo, hi;
    if (!prefix_any_nonzero) { lo = 0; hi = m - 1; }
    else                     { lo = -(m - 1); hi = m - 1; }

    for (int v = lo; v <= hi; v++) {
        disp[axis] = v;
        int av = (v < 0) ? -v : v;
        double a = (av > 0) ? (double)(av - 1) : 0.0;
        double b = (double)(av + 1);
        double new_Sa = S_a + a * a;
        double new_Sb = S_b + b * b;
        int new_any_nz = prefix_any_nonzero || (v != 0);
        int new_settled = prefix_canonical_settled ||
                          (v != 0);  // first nonzero is positive (since v>=0
                                     // when !prefix_any_nonzero, and v can be
                                     // any sign otherwise -- so this flag's
                                     // value is just "we've passed the rule").
        ring_recurse_prefix(axis + 1, disp, new_any_nz, new_settled,
                            new_Sa, new_Sb, w);
    }
}

// Top-level Ring Enumeration (RE) entry point.
void compute_histogram_autocorrelation_ring_nD(TreeNode *root, int tree_depth,
                                               long long *histogram,
                                               const BinSpec *bs,
                                               int num_threads, int n_points,
                                               Statistics *stats) {
    int D = g_dim;
    int num_bins = bs->num_bins;

    printf("   Building leaf grid (flat m^D)...\n");
    double t_grid0 = get_wall_time();
    long long intra_fast = 0;             // approximate mode: intra-cell pair total from the counts
    LeafGrid *lg = g_approx_mode ? build_leaf_grid_counts(tree_depth, &intra_fast)
                                 : build_leaf_grid(root, tree_depth);
    printf("   Leaf grid time: %.6f s\n", get_wall_time() - t_grid0);
    int m = lg->m;
    double cell = lg->cell_size;

    long long grid_stride = lg->stride;
    long long ac_per_axis = 2 * m - 1;
    long long ac_size = 1; for (int k = 0; k < D; k++) ac_size *= ac_per_axis;

    printf("   Grid size: m=%d, D=%d, total cells: %lld\n", m, D, grid_stride);
    printf("   Non-empty cells: %d (%.2f%% occupancy)\n",
           lg->num_non_empty, 100.0 * lg->num_non_empty / (double)grid_stride);

    double t_start = get_wall_time();


    // ---- Leaf FFT.  Use the padded-output variant: skip the extract-into-
    // (2m-1)^D-array step entirely and index into the raw padded buffer
    // (in_r) directly from the row scan.  Profiling showed the extract loop
    // costs ~33-43% of the FFT time in D=2/D=3 -- it's pure index remapping
    // that Ring Enumeration doesn't need.
    double time_autocorr;
    double norm;
    double *in_r = compute_autocorrelation_padded_nD(lg->grid_flat, m,
                                                     num_threads,
                                                     &time_autocorr, &norm);
    printf("   Autocorrelation time: %.6f s\n", time_autocorr);

    // ---- Intra-cell pair count routing.
    //
    // In the autocorr method, the origin displacement (0,...,0) is enumerated as a
    // canonical task with pair_count overridden to intra_pair_count.  Its
    // [d_min, d_max] from get_displacement_distance_range_nD is
    // [0, cell*sqrt(D)] (because the bound formula uses |disp|+1 along each
    // axis for d_max).  In approximate mode this routes intra pairs through
    // the heuristic distribution across bins 0 .. bmax.  In exact mode the
    // intra-cell route iterates non-empty cells and does an exact in-cell
    // pair distance computation.  We must mirror this behaviour exactly to
    // get bit-identical histograms with the autocorr method.
    long long intra_pair_count = intra_fast;
    if (!g_approx_mode) {
        for (int k = 0; k < lg->num_non_empty; k++) {
            long long c = lg->non_empty_cells[k].count;
            intra_pair_count += c * (c - 1) / 2;
        }
    }
    if (intra_pair_count > 0) {
        // Compute the origin displacement's d_min, d_max via the standard
        // bound formula (matches the autocorr method exactly).
        int origin_disp[MAX_DIM] = {0};
        double d_min, d_max;
        get_displacement_distance_range_nD(origin_disp, cell, &d_min, &d_max);
        int bmin = binspec_bin(bs, d_min);
        int bmax = binspec_bin(bs, d_max);

        if (g_approx_mode) {
            distribute_pairs_heuristic_disp(intra_pair_count, d_min, d_max,
                                            bmin, bmax,
                                            histogram, bs, stats);
        } else {
            // Exact mode: same intra-cell walk the autocorr method does.
            for (int k = 0; k < lg->num_non_empty; k++) {
                long long flat = grid_index_from_cell(
                    lg->non_empty_cells[k].cell, m, D);
                TreeNode *cellq = lg->node_map_flat[flat];
                if (cellq && cellq->count > 1) {
                    process_cell_pair(cellq, cellq,
                                      &lg->non_empty_cells[k],
                                      &lg->non_empty_cells[k],
                                      histogram, bs, 1, stats);
                }
            }
        }
    }

    // ---- Zero out the origin entry of in_r so the row scan doesn't double-
    // count the intra-cell pair.  (The row scan would otherwise treat the
    // origin as a resolved bin-0 cell.)  In the padded layout, the origin
    // displacement (all zeros) maps to in_r[0].
    in_r[0] = 0.0;

    // ---- Optimization (1): last-axis prefix sums over the canonical rows
    // (first-axis index < m), in place.  Counts are rounded to integers first,
    // so every later difference is exact.
    { const char *e = getenv("RE_DIRECT_RATIO"); if (e) g_re_direct_ratio = atof(e); }
    { const char *e = getenv("RE_VEC"); if (e) g_re_vec = atoi(e) != 0; }
    if ((double)n_points * ((double)n_points - 1.0) / 2.0 >= 0x1p52) g_re_vec = 0;   // keep double counts exact
    double t_pre0 = get_wall_time();
    {
        const int padded_p = 2 * m;
        long long nrows = (D == 1) ? 1 : m;
        for (int k = 1; k < D - 1; k++) nrows *= padded_p;
        #pragma omp parallel for schedule(static)
        for (long long r = 0; r < nrows; r++) {
            double *row = in_r + r * (long long)padded_p;
            double acc = 0.0;
            for (int q = 0; q < m; q++) { acc += rint(row[q] * norm); row[q] = acc; }
            acc = 0.0;
            for (int q = 1; q < m; q++) { acc += rint(row[padded_p - q] * norm); row[padded_p - q] = acc; }
        }
    }
    double t_prefix = get_wall_time() - t_pre0;

    // ---- Diagnostic counters.
    long long total_resolved_intervals = 0;
    long long total_resolved_pairs = 0;
    long long total_straddler_cells = 0;

    // ---- Row-invariant precompute: Rk2[k] = (edges[k] / cell)^2.
    // Shared across all rows (Optimization A: hoist out of compute_row_anchors).
    double *Rk2 = (double*)malloc((num_bins + 1) * sizeof(double));
    for (int k = 0; k <= num_bins; k++) {
        double r = bs->edges[k] / cell;
        Rk2[k] = r * r;
    }

    // ---- Parallelize over the outermost axis dx_0 = 0..m-1.  For D = 1 the
    // outer loop's body IS the row scan (no recursion needed): the prefix is
    // empty, S_a = S_b = 0.

    double t_ring0 = get_wall_time();

    if (D == 1) {
        // Single-row case: prefix is empty.  Just process row.
        // OpenMP: contend on a single histogram via per-thread locals.
        #pragma omp parallel
        {
            long long *local_hist = (long long*)calloc(num_bins, sizeof(long long));
            Statistics local_stats = {0};
            int *Bmax = (int*)malloc((num_bins + 1) * sizeof(int));
            int *Bmin = (int*)malloc((num_bins + 1) * sizeof(int));
            int signed_disp[MAX_DIM] = {0};
            int prefix[MAX_DIM] = {0};
            long long r_count = 0, r_pairs = 0, s_count = 0;

            RingWorker w = {
                .D = D, .m = m, .ac_per_axis = ac_per_axis,
                .ac = NULL, .in_r = in_r, .norm = norm,
                .lg = lg, .bs = bs, .cell = cell, .Rk2 = Rk2,
                .local_hist = local_hist, .local_stats = &local_stats,
                .Bmax = Bmax, .Bmin = Bmin, .signed_disp = signed_disp,
                .r_count = &r_count, .r_pairs = &r_pairs, .s_count = &s_count,
            };
            // The all-zero prefix forces last-axis >= 0.
            #pragma omp single
            process_prefix_row(prefix, /*prefix_has_nonzero*/0,
                               0.0, 0.0, &w);

            #pragma omp critical
            {
                for (int b = 0; b < num_bins; b++) histogram[b] += local_hist[b];
                stats->pruned_pairs                += local_stats.pruned_pairs;
                stats->coarse_resolved_pairs       += local_stats.coarse_resolved_pairs;
                stats->prune_operations            += local_stats.prune_operations;
                stats->exact_distance_computations += local_stats.exact_distance_computations;
                stats->leaf_comparisons            += local_stats.leaf_comparisons;
                stats->displacement_distance_calls += local_stats.displacement_distance_calls;
                total_resolved_intervals += r_count;
                total_resolved_pairs     += r_pairs;
                total_straddler_cells    += s_count;
            }
            free(local_hist); free(Bmax); free(Bmin); free(w.vbuf); free(w.segbuf);
        }
    } else {
        // D >= 2: parallelize over dx_0 = 0..m-1 (canonical first-axis range).
        #pragma omp parallel
        {
            long long *local_hist = (long long*)calloc(num_bins, sizeof(long long));
            Statistics local_stats = {0};
            int *Bmax = (int*)malloc((num_bins + 1) * sizeof(int));
            int *Bmin = (int*)malloc((num_bins + 1) * sizeof(int));
            int signed_disp[MAX_DIM] = {0};
            int prefix[MAX_DIM] = {0};
            long long r_count = 0, r_pairs = 0, s_count = 0;

            RingWorker w = {
                .D = D, .m = m, .ac_per_axis = ac_per_axis,
                .ac = NULL, .in_r = in_r, .norm = norm,
                .lg = lg, .bs = bs, .cell = cell, .Rk2 = Rk2,
                .local_hist = local_hist, .local_stats = &local_stats,
                .Bmax = Bmax, .Bmin = Bmin, .signed_disp = signed_disp,
                .r_count = &r_count, .r_pairs = &r_pairs, .s_count = &s_count,
            };

            #pragma omp for schedule(dynamic, 1) nowait
            for (int dx0 = 0; dx0 < m; dx0++) {
                prefix[0] = dx0;
                int any_nz = (dx0 != 0);
                int settled = (dx0 != 0);
                double a = (dx0 > 0) ? (double)(dx0 - 1) : 0.0;
                double b = (double)(dx0 + 1);
                double S_a = a * a;
                double S_b = b * b;
                ring_recurse_prefix(1, prefix, any_nz, settled, S_a, S_b, &w);
            }

            #pragma omp critical
            {
                for (int b = 0; b < num_bins; b++) histogram[b] += local_hist[b];
                stats->pruned_pairs                += local_stats.pruned_pairs;
                stats->coarse_resolved_pairs       += local_stats.coarse_resolved_pairs;
                stats->prune_operations            += local_stats.prune_operations;
                stats->exact_distance_computations += local_stats.exact_distance_computations;
                stats->leaf_comparisons            += local_stats.leaf_comparisons;
                stats->displacement_distance_calls += local_stats.displacement_distance_calls;
                total_resolved_intervals += r_count;
                total_resolved_pairs     += r_pairs;
                total_straddler_cells    += s_count;
            }
            free(local_hist); free(Bmax); free(Bmin); free(w.vbuf); free(w.segbuf);
        }
    }

    double t_ring = get_wall_time() - t_ring0;

    free(Rk2);
    acs_big_free(in_r);
    free_leaf_grid(lg);

    printf("   Ring enumeration: %lld resolved intervals (%lld pairs),"
           " %lld straddler cells\n",
           total_resolved_intervals, total_resolved_pairs,
           total_straddler_cells);
    printf("   [diag] leaf FFT: %.6f s   ring scan: %.6f s\n",
           time_autocorr, t_ring);
    printf("   [diag] prefix sums: %.6f s\n", t_prefix);
    printf("   nD Ring method total: %.3f s\n", get_wall_time() - t_start);
}

// ============================================================================
// METHOD 2 (nD): RING WALK -- FFT BULK COUNTING + BOUNDARY CORRECTION, EXACT
// ============================================================================
// Grid G^D, cell side s = 1/G, cells indexed with the LAST axis fastest; a
// "row" is a (D-1)-prefix of cell coordinates. Provisional histogram from the
// padded FFT autocorrelation: every displacement (canonical half-space) goes
// to bin(d_snap), d_snap = s*|Delta|. Lemma: |d - d_snap| <= eps = sqrt(D) s,
// so a pair can be mis-binned only if both d and d_snap are within eps of an
// edge e_k, and then both bins are in {k-1, k}; requires eps < w_min/2 (we
// enforce G >= 4 sqrt(D) / w_min). Candidates for edge k: displacements with
// | s|Delta| - e_k | <= eps, precomputed as ARCS: for each (k, prefix
// displacement) one or two intervals of the last-axis offset. Along an arc
// bin(d_snap) is monotone in |dx| and in {k-1,k}: stored as a threshold.
// For a source cell the candidate cells on a target row are consecutive, so
// their points are ONE contiguous range of the cell-sorted array; every pair
// in it has |d - e_k| <= 2 eps <= w_min/2, so its correction is
// [bin(d) >= k] - [bin(d_snap) >= k]; the second term is a point count from
// cell_start. bin(d) >= k is decided by d^2 >= e_k^2 in float with a guard
// (error bound 8.4e-7 in 2D, ~1.1e-6 in 3D; margin RWND_FMG), a flagged source
// point is redone in double, and a 1e-12 relative margin there falls back to
// binspec_bin(sqrt(d2)) -- the same convention as the other methods, so the
// histogram is bit-identical to dualtree/autocorr exact mode.

typedef struct {
    int pre[MAX_DIM];      // prefix displacement (D-1 entries), canonical (first nonzero > 0, or all zero)
    int l, h;              // last-axis offset interval
    int k, xc, sgn;        // edge index; bin(d_snap) = k-1 + [sgn*dx >= sgn*xc]
    double kw2;            // edges[k]^2
} RWArcND;

typedef struct { long long gid_key; int a0, a1; } RWGroup;   // arcs with the same prefix displacement

static long long *g_rw_keys; static RWArcND *g_rw_arcs;
static int rwnd_cmp_order(const void *x, const void *y) {
    int i = *(const int*)x, j = *(const int*)y;
    if (g_rw_keys[i] != g_rw_keys[j]) return g_rw_keys[i] < g_rw_keys[j] ? -1 : 1;
    if (g_rw_arcs[i].k != g_rw_arcs[j].k) return g_rw_arcs[i].k - g_rw_arcs[j].k;
    return g_rw_arcs[i].l - g_rw_arcs[j].l;
}

static inline int rwnd_bin_of_snap(const BinSpec *bs, double s, double sumsq_cells) {
    return binspec_bin(bs, s * sqrt(sumsq_cells));
}

// Pair loop of one window: number of pairs (source [p0,p1) x target [b0,b1)) with
// d^2 >= e_k^2, decided in float with guard FMG and a double redo per flagged
// source point (exact convention via binspec_bin at the 1e-12 margin).
typedef struct { const float *pf[MAX_DIM]; const double *pd; const BinSpec *bs; int D; float FMG; } RWCtx;
static inline long long rwnd_up_count(const RWCtx *c, int p0, int p1, int b0, int b1, int k, double kw2, long long *redo) {
    const int D = c->D; const float kw2f = (float)kw2, FMG = c->FMG;
    const float *fx = c->pf[0], *fy = c->pf[1], *fz = (D >= 3) ? c->pf[2] : NULL;
    long long up_sum = 0;
    for (int ia = p0; ia < p1; ia++) {
        float A[MAX_DIM]; for (int d = 0; d < D; d++) A[d] = c->pf[d][ia];
        int acc = 0, near = 0;
        if (D == 2) {
            const float Ax = A[0], Ay = A[1];
            for (int ib = b0; ib < b1; ib++) {
                const float ddx = fx[ib] - Ax, ddy = fy[ib] - Ay, d2 = ddx * ddx + ddy * ddy;
                acc += (d2 >= kw2f); near |= (fabsf(d2 - kw2f) < FMG);
            }
        } else if (D == 3) {
            const float Ax = A[0], Ay = A[1], Az = A[2];
            for (int ib = b0; ib < b1; ib++) {
                const float ddx = fx[ib] - Ax, ddy = fy[ib] - Ay, ddz = fz[ib] - Az, d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                acc += (d2 >= kw2f); near |= (fabsf(d2 - kw2f) < FMG);
            }
        } else {
            for (int ib = b0; ib < b1; ib++) {
                float d2 = 0; for (int d = 0; d < D; d++) { float dd = c->pf[d][ib] - A[d]; d2 += dd * dd; }
                acc += (d2 >= kw2f); near |= (fabsf(d2 - kw2f) < FMG);
            }
        }
        if (__builtin_expect(near, 0)) {          // redo in double, exact convention
            (*redo)++; acc = 0;
            const double *Ad = c->pd + (size_t)ia * D; const double mg = kw2 * 1e-12;
            for (int ib = b0; ib < b1; ib++) {
                const double *Bd = c->pd + (size_t)ib * D; double d2 = 0;
                for (int d = 0; d < D; d++) { double dd = Bd[d] - Ad[d]; d2 += dd * dd; }
                int up = (d2 >= kw2);
                if (fabs(d2 - kw2) < mg) up = (binspec_bin(c->bs, sqrt(d2)) >= k);
                acc += up;
            }
        }
        up_sum += acc;
    }
    return up_sum;
}
// first set bit >= from in a W-word bitmap, or -1
static inline int rwnd_next_bit(const uint64_t *v, int W, int from) {
    int j = from >> 6; if (j >= W) return -1;
    uint64_t w = v[j] & (~0ULL << (from & 63));
    while (!w) { if (++j >= W) return -1; w = v[j]; }
    return (j << 6) + __builtin_ctzll(w);
}
#ifndef RW_SPARSE_PPC
#define RW_SPARSE_PPC 2.0   // sparse (bitmap) correction when points per cell is below this
#endif

// ---- general correction (grid coarser than the exactness floor) ---------------
// For a cell pair with snapped distance d_snap, every true distance lies in
// [d_snap - eps, d_snap + eps]; the true bins lie in [jlo-1, jhi] where
// e_jlo..e_jhi are the edges inside that interval. The correction is
//   H[true bin] += 1 per pair,  H[b_snap] -= n_pairs.
// Counts per bin come from a two-pass float loop (d^2 buffer, then one compare
// per edge) when there are at most RWG_MAXE edges, otherwise from a per-pair
// bin index (uniform bins: float sqrt; variable bins: double search). Any pair
// within the guard of an edge sends its source point to an exact double redo
// with binspec_bin, so the result is bit-identical to the direct methods.
#define RWG_MAXE 8
#define RWG_CHUNK 512
static inline float rwnd_d2f(const RWCtx *c, int ia, int ib) {
    float d2 = 0; for (int d = 0; d < c->D; d++) { float dd = c->pf[d][ib] - c->pf[d][ia]; d2 += dd * dd; } return d2;
}
#define RWG_LANES 8
// bc: per-thread true-bin counts, RWG_LANES copies of nbp entries (lane-private to break the
// scatter dependency chain); folded into dH once per thread by the caller.
static inline int rwnd_binpass(const RWCtx *c, int ia, int cb, int len, float invw, int *ibuf) {
    const int D = c->D; const float *fx = c->pf[0], *fy = c->pf[1]; int nr = 0;
    if (D == 3) { const float *fz = c->pf[2]; const float Ax = fx[ia], Ay = fy[ia], Az = fz[ia];
        for (int t = 0; t < len; t++) { float ddx = fx[cb + t] - Ax, ddy = fy[cb + t] - Ay, ddz = fz[cb + t] - Az; float fb = sqrtf(ddx * ddx + ddy * ddy + ddz * ddz) * invw; ibuf[t] = (int)fb; nr |= (fabsf(fb - rintf(fb)) < 1e-3f); } }
    else if (D == 2) { const float Ax = fx[ia], Ay = fy[ia];
        for (int t = 0; t < len; t++) { float ddx = fx[cb + t] - Ax, ddy = fy[cb + t] - Ay; float fb = sqrtf(ddx * ddx + ddy * ddy) * invw; ibuf[t] = (int)fb; nr |= (fabsf(fb - rintf(fb)) < 1e-3f); } }
    else for (int t = 0; t < len; t++) { float fb = sqrtf(rwnd_d2f(c, ia, cb + t)) * invw; ibuf[t] = (int)fb; nr |= (fabsf(fb - rintf(fb)) < 1e-3f); }
    return nr;
}
static inline void rwnd_scatter(long long *bc, int nbp, const int *ibuf, int len, long long delta) {
    int t = 0;
    for (; t + RWG_LANES <= len; t += RWG_LANES) {
        bc[0 * nbp + ibuf[t + 0]] += delta; bc[1 * nbp + ibuf[t + 1]] += delta; bc[2 * nbp + ibuf[t + 2]] += delta; bc[3 * nbp + ibuf[t + 3]] += delta;
        bc[4 * nbp + ibuf[t + 4]] += delta; bc[5 * nbp + ibuf[t + 5]] += delta; bc[6 * nbp + ibuf[t + 6]] += delta; bc[7 * nbp + ibuf[t + 7]] += delta;
    }
    for (; t < len; t++) bc[ibuf[t]] += delta;
}
static inline void rwnd_cellpair_general(const RWCtx *c, int p0, int p1, int b0, int b1, int self,
                                         int jlo, int jhi, int bsnap, long long *dH, long long *bc, int nbp,
                                         float *d2buf, int *ibuf, long long *redo, long long *npairs) {
    const int D = c->D, m = jhi - jlo + 1; const BinSpec *bs = c->bs; const float FMG = c->FMG;
    const float *fx = c->pf[0], *fy = c->pf[1], *fz = (D >= 3) ? c->pf[2] : NULL;
    long long n = 0;
    float e2f[RWG_MAXE]; for (int j = 0; j < m && j < RWG_MAXE; j++) { double e = bs->edges[jlo + j]; e2f[j] = (float)(e * e); }
    const float invw = bs->is_uniform ? (float)(1.0 / bs->uniform_width) : 0.f;
    for (int ia = p0; ia < p1; ia++) {
        const int ib0 = self ? ia + 1 : b0; if (ib0 >= b1) continue;
        const int cnt = b1 - ib0; n += cnt;
        int near = 0;
        if (m <= RWG_MAXE) {
            long long cj[RWG_MAXE] = {0};
            for (int cb = ib0; cb < b1; cb += RWG_CHUNK) {
                const int ce = (cb + RWG_CHUNK < b1) ? cb + RWG_CHUNK : b1, len = ce - cb;
                if (D == 2) { const float Ax = fx[ia], Ay = fy[ia];
                    for (int t = 0; t < len; t++) { float ddx = fx[cb + t] - Ax, ddy = fy[cb + t] - Ay; d2buf[t] = ddx * ddx + ddy * ddy; } }
                else if (D == 3) { const float Ax = fx[ia], Ay = fy[ia], Az = fz[ia];
                    for (int t = 0; t < len; t++) { float ddx = fx[cb + t] - Ax, ddy = fy[cb + t] - Ay, ddz = fz[cb + t] - Az; d2buf[t] = ddx * ddx + ddy * ddy + ddz * ddz; } }
                else for (int t = 0; t < len; t++) d2buf[t] = rwnd_d2f(c, ia, cb + t);
                for (int j = 0; j < m; j++) { const float e2 = e2f[j]; int acc = 0, nr = 0;
                    for (int t = 0; t < len; t++) { acc += (d2buf[t] >= e2); nr |= (fabsf(d2buf[t] - e2) < FMG); }
                    cj[j] += acc; near |= nr; }
            }
            if (!near) {
                bc[jlo - 1] += cnt - cj[0];
                for (int j = 0; j < m - 1; j++) bc[jlo + j] += cj[j] - cj[j + 1];
                bc[jhi] += cj[m - 1];
                continue;
            }
        } else if (bs->is_uniform) {
            // many edges: a vectorised pass computes each pair's bin (float sqrt) and flags pairs
            // within 1e-3*w of an edge; unflagged chunks are scattered into lane-private
            // histograms. A flagged chunk sends the source point to the exact path, after
            // undoing the chunks of this source point that were already scattered.
            int cb = ib0, nr = 0;
            for (; cb < b1; cb += RWG_CHUNK) {
                const int ce = (cb + RWG_CHUNK < b1) ? cb + RWG_CHUNK : b1, len = ce - cb;
                nr = rwnd_binpass(c, ia, cb, len, invw, ibuf);
                if (nr) break;
                rwnd_scatter(bc, nbp, ibuf, len, +1);
            }
            if (!nr) continue;
            for (int ub = ib0; ub < cb; ub += RWG_CHUNK) {   // undo the scattered chunks (same bins recomputed)
                const int ue = (ub + RWG_CHUNK < cb) ? ub + RWG_CHUNK : cb, len = ue - ub;
                rwnd_binpass(c, ia, ub, len, invw, ibuf);
                rwnd_scatter(bc, nbp, ibuf, len, -1);
            }
            near = 1;
        } else near = 1;                                   // variable bins: exact path
        // exact path for this source point
        (*redo)++;
        const double *Ad = c->pd + (size_t)ia * D;
        for (int ib = ib0; ib < b1; ib++) {
            const double *Bd = c->pd + (size_t)ib * D; double d2 = 0;
            for (int d = 0; d < D; d++) { double dd = Bd[d] - Ad[d]; d2 += dd * dd; }
            int b = binspec_bin(bs, sqrt(d2));
            if (b < jlo - 1 || b > jhi) { fprintf(stderr, "Error: general correction: true bin %d outside [%d,%d]\n", b, jlo - 1, jhi); exit(1); }
            bc[b]++;
        }
    }
    *npairs += n;
    dH[bsnap] -= n;
}

void compute_histogram_ringwalk_nD(const Point *points, int n_points, const BinSpec *bs,
                                   long long *histogram, int num_threads,
                                   double points_per_cell, Statistics *stats) {
    const int D = g_dim, nb = bs->num_bins;
    const double sqrtD = sqrt((double)D);
    // ---- grid resolution
    // Data-driven grid: points_per_cell points per cell. Gmin = 4 sqrt(D)/w_min is the
    // resolution at which the correction reduces to ONE comparison per pair (fast path).
    // Below it the correction is still exact but counts against the few edges within eps
    // of each cell pair's snapped distance (general mode), so the method degrades
    // smoothly into a vectorised cell-pair brute force instead of being forced onto a
    // grid far finer than the data. RW_FLOOR=1 restores the old behaviour (G >= Gmin);
    // RDF_G overrides G.
    int G = (int)ceil(pow((double)n_points / points_per_cell, 1.0 / D));
    if (G < 2) G = 2;
    const int Gmin = (int)ceil(4.0 * sqrtD / bs->width_min);
    { const char *e = getenv("RW_FLOOR"); if (e && atoi(e) != 0 && G < Gmin) G = Gmin; }
    { const char *e = getenv("RDF_G"); if (e && atoi(e) > 0) G = atoi(e); }
    const int general = (G < Gmin);
    if (G > 65000) { fprintf(stderr, "Error: G=%d exceeds 16-bit column index\n", G); exit(1); }
    const double s = 1.0 / G, eps = sqrtD * s;
    long long ncell = 1; for (int k = 0; k < D; k++) ncell *= G;
    const long long nrow = ncell / G;

    double t0 = get_wall_time();
    // ---- grid build: counts, cell_start, cell-sorted points (SoA float + double), column index
    int *counts = (int*)calloc(ncell, sizeof(int));
    int *cell_of = (int*)malloc((size_t)n_points * sizeof(int));
    for (int i = 0; i < n_points; i++) {
        long long c = 0;
        for (int k = 0; k < D; k++) { int ck = (int)(points[i].x[k] * G); if (ck < 0) ck = 0; if (ck >= G) ck = G - 1; c = c * G + ck; }
        cell_of[i] = (int)c; counts[c]++;
    }
    int *cs = (int*)malloc((ncell + 1) * sizeof(int));
    cs[0] = 0; for (long long c = 0; c < ncell; c++) cs[c + 1] = cs[c] + counts[c];
    double *pd = (double*)malloc((size_t)n_points * D * sizeof(double));   // AoS double, D per point
    float *pf[MAX_DIM]; for (int k = 0; k < D; k++) pf[k] = (float*)malloc((size_t)n_points * sizeof(float));
    uint16_t *cx = (uint16_t*)malloc((size_t)n_points * sizeof(uint16_t));
    int *cursor = (int*)calloc(ncell, sizeof(int));
    for (int i = 0; i < n_points; i++) {
        int c = cell_of[i]; int pos = cs[c] + cursor[c]++;
        for (int k = 0; k < D; k++) { pd[(size_t)pos * D + k] = points[i].x[k]; pf[k][pos] = (float)points[i].x[k]; }
        cx[pos] = (uint16_t)(c % G);
    }
    free(cursor); free(cell_of);
    int *nonempty = (int*)malloc(ncell * sizeof(int)); int n_nonempty = 0;
    for (long long c = 0; c < ncell; c++) if (counts[c]) nonempty[n_nonempty++] = (int)c;
    int *row_start = (int*)malloc((nrow + 1) * sizeof(int));
    { int r = 0; for (int q = 0; q <= n_nonempty; q++) { long long row = q < n_nonempty ? nonempty[q] / G : nrow; while (r <= row && r <= nrow) row_start[r++] = q; } }
    double t_grid = get_wall_time() - t0;
    printf("   Grid: %d^%d cells, side %.3g, eps %.3g, %d non-empty (%.1f%%), %.1f points/cell\n",
           G, D, s, eps, n_nonempty, 100.0 * n_nonempty / (double)ncell, (double)n_points / n_nonempty);
    printf("   Correction form: %s (single-compare floor G >= %d)\n", general ? "general multi-edge (grid below floor)" : "single compare", Gmin);

    // ---- provisional histogram via padded FFT
    t0 = get_wall_time();
    double t_fft = 0, norm = 0;
    double *in_r = compute_autocorrelation_padded_nD(counts, G, num_threads, &t_fft, &norm);
    const int padded = 2 * G;
    long long placed_disp = 0;
    #pragma omp parallel
    {
        long long *h = (long long*)calloc(nb, sizeof(long long)); long long nd = 0;
        // enumerate prefix displacements in [-(G-1), G-1]^(D-1)
        long long npre = 1; for (int k = 0; k < D - 1; k++) npre *= (2 * G - 1);
        #pragma omp for schedule(dynamic, 16)
        for (long long pi = 0; pi < npre; pi++) {
            int pre[MAX_DIM]; long long t = pi; int first_nz = 0;
            for (int k = D - 2; k >= 0; k--) { pre[k] = (int)(t % (2 * G - 1)) - (G - 1); t /= (2 * G - 1); }
            for (int k = 0; k < D - 1; k++) if (pre[k] != 0) { first_nz = pre[k]; break; }
            if (first_nz < 0) continue;                         // non-canonical half
            int dx_lo = (first_nz == 0) ? 1 : -(G - 1);
            double S = 0; for (int k = 0; k < D - 1; k++) S += (double)pre[k] * pre[k];
            long long base = 0; for (int k = 0; k < D - 1; k++) base = base * padded + ((pre[k] + padded) % padded);
            for (int dx = dx_lo; dx <= G - 1; dx++) {
                long long m = llround(in_r[base * padded + ((dx + padded) % padded)] * norm);
                if (m <= 0) continue;
                h[rwnd_bin_of_snap(bs, s, S + (double)dx * dx)] += m; nd++;
            }
        }
        #pragma omp critical
        { for (int b = 0; b < nb; b++) histogram[b] += h[b]; placed_disp += nd; }
        free(h);
    }
    acs_big_free(in_r);
    { long long intra = 0; for (int q = 0; q < n_nonempty; q++) { long long c = counts[nonempty[q]]; intra += c * (c - 1) / 2; } histogram[0] += intra; }
    stats->prune_operations += placed_disp + 1;
    double t_prov = get_wall_time() - t0;

    // ---- arcs
    t0 = get_wall_time();
    const double DELTA = sqrtD + 1e-9;
    int acap = 1 << 16, na = 0; RWArcND *arcs = (RWArcND*)malloc(acap * sizeof(RWArcND));
    for (int k = 1; k <= nb - 1; k++) {
        double ek = bs->edges[k]; if (ek - eps > sqrtD) break;
        double R = ek * G, lo = R - DELTA, hi = R + DELTA, lo2c = lo > 0 ? lo * lo : 0, hi2c = hi * hi;
        int rmax = (int)ceil(hi);
        // prefix displacements within the shell's bounding box (canonical half)
        long long npre = 1; for (int d = 0; d < D - 1; d++) npre *= (2 * rmax + 1);
        for (long long pi = 0; pi < npre; pi++) {
            int pre[MAX_DIM]; long long t = pi; int first_nz = 0;
            for (int d = D - 2; d >= 0; d--) { pre[d] = (int)(t % (2 * rmax + 1)) - rmax; t /= (2 * rmax + 1); }
            for (int d = 0; d < D - 1; d++) if (pre[d] != 0) { first_nz = pre[d]; break; }
            if (first_nz < 0) continue;
            { int oob = 0; for (int d = 0; d < D - 1; d++) if (pre[d] > G - 1 || pre[d] < -(G - 1)) oob = 1; if (oob) continue; }
            double S = 0; for (int d = 0; d < D - 1; d++) S += (double)pre[d] * pre[d];
            double ho2 = hi2c - S; if (ho2 < 0) continue;
            int ho = (int)floor(sqrt(ho2));
            double hc = lo2c - S; int hin = hc > 0 ? (int)ceil(sqrt(hc)) : 0;
            for (int side = 0; side < 2; side++) {
                int a_lo = side ? hin : -ho, a_hi = side ? ho : -hin;
                if (side == 1 && hin == 0) a_lo = 1;
                if (first_nz == 0 && side == 0) continue;
                if (a_lo > a_hi) continue;
                while (a_lo <= a_hi) { double d2 = (double)a_lo * a_lo + S; if (d2 >= lo2c && d2 <= hi2c) break; a_lo++; }
                while (a_hi >= a_lo) { double d2 = (double)a_hi * a_hi + S; if (d2 >= lo2c && d2 <= hi2c) break; a_hi--; }
                if (a_lo > a_hi) continue;
                if (na == acap) { acap *= 2; arcs = (RWArcND*)realloc(arcs, acap * sizeof(RWArcND)); }
                RWArcND *a = &arcs[na++];
                for (int d = 0; d < D - 1; d++) a->pre[d] = pre[d];
                a->l = a_lo; a->h = a_hi; a->k = k; a->kw2 = ek * ek;
                int sgn = (a_lo >= 0) ? 1 : -1; a->sgn = sgn;
                int xc = sgn > 0 ? a_hi + 1 : a_lo - 1;
                if (general) { a->xc = xc; continue; }       // segments only; k/sgn/xc unused
                for (int dx = a_lo; dx <= a_hi; dx++) {
                    int b = rwnd_bin_of_snap(bs, s, S + (double)dx * dx);
                    if (b != k - 1 && b != k) { fprintf(stderr, "Error: ring-walk arc bin outside {k-1,k} (G too coarse?)\n"); exit(1); }
                    if (b == k) { if (sgn > 0) { xc = dx; break; } else xc = dx; }
                }
                a->xc = xc;
                for (int dx = a_lo; dx <= a_hi; dx++)
                    if (rwnd_bin_of_snap(bs, s, S + (double)dx * dx) != k - 1 + (sgn * dx >= sgn * xc)) { fprintf(stderr, "Error: ring-walk arc table not monotone\n"); exit(1); }
            }
        }
    }
    // group arcs by prefix displacement; dense lookup table over [-(G-1),G-1]^(D-1)
    const int span = 2 * G - 1;
    long long ntab = 1; for (int d = 0; d < D - 1; d++) ntab *= span;
    // sort arcs by prefix key (then k, l)
    {
        // compute key
        long long *keys = (long long*)malloc((size_t)na * sizeof(long long));
        int *order = (int*)malloc((size_t)na * sizeof(int));
        for (int i = 0; i < na; i++) { long long key = 0; for (int d = 0; d < D - 1; d++) key = key * span + (arcs[i].pre[d] + G - 1); keys[i] = key; order[i] = i; }
        // simple sort by (key, k, l) via qsort on indices
        RWArcND *tmp = (RWArcND*)malloc((size_t)na * sizeof(RWArcND));
        // counting sort on key would be nicer; use qsort with a static context
        g_rw_keys = keys; g_rw_arcs = arcs;
        qsort(order, na, sizeof(int), rwnd_cmp_order);
        for (int i = 0; i < na; i++) tmp[i] = arcs[order[i]];
        memcpy(arcs, tmp, (size_t)na * sizeof(RWArcND)); free(tmp); free(order); free(keys);
    }
    int *tab_a0 = (int*)malloc(ntab * sizeof(int)), *tab_a1 = (int*)malloc(ntab * sizeof(int));
    for (long long i = 0; i < ntab; i++) { tab_a0[i] = 0; tab_a1[i] = 0; }
    for (int i = 0; i < na; ) {
        long long key = 0; for (int d = 0; d < D - 1; d++) key = key * span + (arcs[i].pre[d] + G - 1);
        int j = i; while (j < na) { long long kj = 0; for (int d = 0; d < D - 1; d++) kj = kj * span + (arcs[j].pre[d] + G - 1); if (kj != key) break; j++; }
        tab_a0[key] = i; tab_a1[key] = j;
        // within a group the arcs are disjoint intervals of dx; order them by l (insertion sort, groups are small)
        for (int u = i + 1; u < j; u++) { RWArcND t = arcs[u]; int v = u - 1; while (v >= i && arcs[v].l > t.l) { arcs[v + 1] = arcs[v]; v--; } arcs[v + 1] = t; }
        if (general) {   // shells overlap when eps > w/2: merge into disjoint segments (k is irrelevant)
            int wi = i;
            for (int u = i; u < j; u++) { if (wi > i && arcs[u].l <= arcs[wi - 1].h + 1) { if (arcs[u].h > arcs[wi - 1].h) arcs[wi - 1].h = arcs[u].h; } else arcs[wi++] = arcs[u]; }
            tab_a1[key] = wi;
        }
        i = j;
    }
    // ---- sparse mode (variant F): row bitmaps of non-empty cells and, per prefix
    // displacement group, the union of its arcs' offset intervals as a bitmap over
    // dx in [-(G-1), G-1]. For a source cell at column x the candidate target cells
    // of a target row are (union >> (G-1-x)) & rowbits: one word-op per word instead
    // of one window per arc, and only non-empty cells (merged into runs) are visited.
    // Used when the grid is sparse (points/cell < RW_SPARSE_PPC); RW_SPARSE=0/1 forces.
    int sparse = ((double)n_points / (double)ncell) < RW_SPARSE_PPC;
    { const char *e = getenv("RW_SPARSE"); if (e) sparse = atoi(e) != 0; }
#ifdef RW_LOOP_V1
    sparse = 0;
#endif
    if (general) sparse = 0;
    const int W = (G + 63) / 64, WM = (span + 63) / 64;
    uint64_t *rowbits = NULL, *gmask = NULL;
    if (sparse || general) {
        rowbits = (uint64_t*)calloc((size_t)nrow * W, sizeof(uint64_t));
        for (int q = 0; q < n_nonempty; q++) { long long c = nonempty[q]; long long row = c / G; int x = (int)(c % G); rowbits[row * W + (x >> 6)] |= 1ULL << (x & 63); }
    }
    if (sparse) {
        gmask = (uint64_t*)calloc((size_t)ntab * WM, sizeof(uint64_t));
        for (int i = 0; i < na; i++) {
            long long key = 0; for (int d = 0; d < D - 1; d++) key = key * span + (arcs[i].pre[d] + G - 1);
            // arcs may extend beyond the grid (|dx| > G-1, as windows do before clipping): clip to the mask range
            const int lc = arcs[i].l < -(G - 1) ? -(G - 1) : arcs[i].l, hcl = arcs[i].h > G - 1 ? G - 1 : arcs[i].h;
            for (int dx = lc; dx <= hcl; dx++) { int o = dx + G - 1; gmask[key * WM + (o >> 6)] |= 1ULL << (o & 63); }
        }
    }
    double t_arcs = get_wall_time() - t0;

    // ---- correction
    t0 = get_wall_time();
#ifdef RWND_FMG
    const float FMG = RWND_FMG;
#else
    const float FMG = (D <= 2) ? 2e-6f : 4e-6f;
#endif
    RWCtx ctx; for (int d = 0; d < D; d++) ctx.pf[d] = pf[d]; ctx.pd = pd; ctx.bs = bs; ctx.D = D; ctx.FMG = FMG;
    long long st_pairs = 0, st_windows = 0, st_redo = 0;
    int rmax_all = 0; for (int i = 0; i < na; i++) for (int d = 0; d < D - 1; d++) { int v = arcs[i].pre[d] < 0 ? -arcs[i].pre[d] : arcs[i].pre[d]; if (v > rmax_all) rmax_all = v; }
    #pragma omp parallel
    {
        long long *dH = (long long*)calloc(nb, sizeof(long long));
        long long l_pairs = 0, l_windows = 0, l_redo = 0;
        uint64_t *cand = sparse ? (uint64_t*)malloc((size_t)W * sizeof(uint64_t)) : NULL;
        const int nbp = nb + 1;
        long long *bc = general ? (long long*)calloc((size_t)RWG_LANES * nbp, sizeof(long long)) : NULL;
        float *d2buf = general ? (float*)malloc(RWG_CHUNK * sizeof(float)) : NULL;
        int *ibuf = general ? (int*)malloc(RWG_CHUNK * sizeof(int)) : NULL;
        if (general) {   // intra-cell pairs: provisional put them all in bin 0; true bins up to bin(eps)
            const int jhi0 = binspec_bin(bs, eps) < nb - 1 ? binspec_bin(bs, eps) : nb - 1;
            if (jhi0 >= 1) {
                #pragma omp for schedule(dynamic, 64)
                for (int q = 0; q < n_nonempty; q++) { const int cA = nonempty[q]; if (cs[cA + 1] - cs[cA] >= 2) { l_windows++; rwnd_cellpair_general(&ctx, cs[cA], cs[cA + 1], cs[cA], cs[cA + 1], 1, 1, jhi0, 0, dH, bc, nbp, d2buf, ibuf, &l_redo, &l_pairs); } }
            }
        }
        #pragma omp for schedule(dynamic, 1)
        for (long long r = 0; r < nrow; r++) {                   // source row (prefix cell)
            const int q0 = row_start[r], q1 = row_start[r + 1];
            if (q0 == q1) continue;
            int pre_src[MAX_DIM]; { long long t = r; for (int d = D - 2; d >= 0; d--) { pre_src[d] = (int)(t % G); t /= G; } }
            // enumerate canonical prefix displacements with target in range: odometer over D-1 axes
            int lo_d[MAX_DIM], hi_d[MAX_DIM], dp[MAX_DIM];
            for (int d = 0; d < D - 1; d++) { lo_d[d] = -pre_src[d]; if (lo_d[d] < -rmax_all) lo_d[d] = -rmax_all; hi_d[d] = G - 1 - pre_src[d]; if (hi_d[d] > rmax_all) hi_d[d] = rmax_all; dp[d] = lo_d[d]; }
            if (D - 1 > 0) dp[0] = (lo_d[0] > 0) ? lo_d[0] : 0;      // canonical: first prefix axis >= 0
            int done = 0, once = (D - 1 == 0);
            while (!done) {
                // canonical check: first nonzero prefix component must be > 0
                int fnz = 0; for (int d = 0; d < D - 1; d++) if (dp[d] != 0) { fnz = dp[d]; break; }
                if (fnz >= 0) {
                    long long key = 0, trow = 0;
                    for (int d = 0; d < D - 1; d++) { key = key * span + (dp[d] + G - 1); trow = trow * G + (pre_src[d] + dp[d]); }
                    const int a0 = tab_a0[key], a1 = tab_a1[key];
                    if (a1 > a0 && row_start[trow] == row_start[trow + 1]) { /* empty target row */ }
                    else if (a1 > a0 && general) {
                        const int *tcs = cs + trow * G; const uint64_t *rb = rowbits + trow * W;
                        double S = 0; for (int d = 0; d < D - 1; d++) S += (double)dp[d] * dp[d];
                        for (int ai = a0; ai < a1; ai++) {
                            const int l = arcs[ai].l, h = arcs[ai].h;
                            for (int q = q0; q < q1; q++) {
                                const int cA = nonempty[q], x = cA % G, p0 = cs[cA], p1 = cs[cA + 1];
                                const int clo = x + l < 0 ? 0 : x + l, chi = x + h > G - 1 ? G - 1 : x + h;
                                for (int cc = clo; cc <= chi; cc++) {
                                    if (!((rb[cc >> 6] >> (cc & 63)) & 1ULL)) continue;
                                    const int dx = cc - x; const double dsn = s * sqrt(S + (double)dx * dx);
                                    const int bsnap = binspec_bin(bs, dsn);
                                    int jlo = (dsn - eps <= 0) ? 1 : binspec_bin(bs, dsn - eps); if (jlo < 1) jlo = 1;
                                    int jhi = binspec_bin(bs, dsn + eps); if (jhi > nb - 1) jhi = nb - 1;
                                    if (jhi < jlo) continue;                       // no edge within eps: snapped bin is exact
                                    l_windows++;
                                    rwnd_cellpair_general(&ctx, p0, p1, tcs[cc], tcs[cc + 1], 0, jlo, jhi, bsnap, dH, bc, nbp, d2buf, ibuf, &l_redo, &l_pairs);
                                }
                            }
                        }
                    }
                    else if (a1 > a0 && sparse) {
                        const int *tcs = cs + trow * G;
                        const uint64_t *rb = rowbits + trow * W, *gm = gmask + key * WM;
                        for (int q = q0; q < q1; q++) {
                            const int cA = nonempty[q], x = cA % G, sh = G - 1 - x;
                            const int ws = sh >> 6, rs = sh & 63; uint64_t any = 0;
                            for (int j = 0; j < W; j++) {
                                const int idx = j + ws; uint64_t v = 0;
                                if (idx < WM) { v = gm[idx] >> rs; if (rs && idx + 1 < WM) v |= gm[idx + 1] << (64 - rs); }
                                v &= rb[j]; cand[j] = v; any |= v;
                            }
                            if (!any) continue;
                            const int p0 = cs[cA], p1 = cs[cA + 1];
                            int c0 = rwnd_next_bit(cand, W, 0);
                            while (c0 >= 0 && c0 < G) {
                                const int dx = c0 - x;
                                int lo_i = a0, hi_i = a1 - 1;                 // binary search: last arc with l <= dx
                                while (lo_i < hi_i) { int mid = (lo_i + hi_i + 1) >> 1; if (arcs[mid].l <= dx) lo_i = mid; else hi_i = mid - 1; }
                                const int ai = lo_i;
                                if (!(arcs[ai].l <= dx && dx <= arcs[ai].h)) { fprintf(stderr, "Error: ring-walk sparse mode: candidate cell outside every arc\n"); exit(1); }
                                const RWArcND *a = &arcs[ai];
                                const int hmax = x + a->h < G - 1 ? x + a->h : G - 1;
                                int c1 = c0;                                  // extend the run over consecutive set bits inside this arc
                                while (c1 < hmax && ((cand[(c1 + 1) >> 6] >> ((c1 + 1) & 63)) & 1ULL)) c1++;
                                const int b0 = tcs[c0], b1 = tcs[c1 + 1];
                                if (b1 > b0) {
                                    const int k = a->k, sgn = a->sgn, xc = a->xc; const double kw2 = a->kw2;
                                    l_windows++; l_pairs += (long long)(p1 - p0) * (b1 - b0);
                                    long long n_sn;
                                    if (sgn > 0) { int cc = x + xc; if (cc < c0) cc = c0; n_sn = (cc <= c1) ? tcs[c1 + 1] - tcs[cc] : 0; }
                                    else         { int cc = x + xc; if (cc > c1) cc = c1; n_sn = (cc >= c0) ? tcs[cc + 1] - tcs[c0] : 0; }
                                    const long long net = rwnd_up_count(&ctx, p0, p1, b0, b1, k, kw2, &l_redo) - n_sn * (p1 - p0);
                                    dH[k - 1] -= net; dH[k] += net;
                                }
                                c0 = rwnd_next_bit(cand, W, c1 + 1);
                            }
                        }
                    }
                    else if (a1 > a0) {
                        const int *tcs = cs + trow * G;
                        for (int ai = a0; ai < a1; ai++) {
                            const RWArcND *a = &arcs[ai];
                            const int l = a->l, h = a->h, k = a->k, xc = a->xc, sgn = a->sgn;
                            const double kw2 = a->kw2;
                            long long net = 0;
                            for (int q = q0; q < q1; q++) {
                                const int cA = nonempty[q], x = cA % G;
                                int lo = x + l, hi = x + h;
                                if (lo < 0) lo = 0;
                                if (hi > G - 1) hi = G - 1;
                                if (lo > hi) continue;
                                const int b0 = tcs[lo], b1 = tcs[hi + 1];
                                if (b0 == b1) continue;
                                const int p0 = cs[cA], p1 = cs[cA + 1];
                                l_windows++; l_pairs += (long long)(p1 - p0) * (b1 - b0);
                                long long n_sn;
                                if (sgn > 0) { int c0 = x + xc; if (c0 < lo) c0 = lo; n_sn = (c0 <= hi) ? tcs[hi + 1] - tcs[c0] : 0; }
                                else         { int c1 = x + xc; if (c1 > hi) c1 = hi; n_sn = (c1 >= lo) ? tcs[c1 + 1] - tcs[lo] : 0; }
#ifdef RW_LOOP_V1
                                // Ablation: unoptimised per-pair loop (double, per-pair histogram scatter)
                                (void)n_sn;
                                for (int ia = p0; ia < p1; ia++) {
                                    const double *Ad = pd + (size_t)ia * D;
                                    for (int ib = b0; ib < b1; ib++) {
                                        const double *Bd = pd + (size_t)ib * D; double d2 = 0;
                                        for (int d = 0; d < D; d++) { double dd = Bd[d] - Ad[d]; d2 += dd * dd; }
                                        int bt = k - 1 + (d2 >= kw2);
                                        if (fabs(d2 - kw2) < kw2 * 1e-12) bt = binspec_bin(bs, sqrt(d2));
                                        const int bsn = k - 1 + (sgn * (int)cx[ib] >= sgn * (xc + x));
                                        dH[bsn]--; dH[bt]++;
                                    }
                                }
                                continue;
#endif
                                const long long up_sum = rwnd_up_count(&ctx, p0, p1, b0, b1, k, kw2, &l_redo);
                                net += up_sum - n_sn * (p1 - p0);
                            }
                            dH[k - 1] -= net; dH[k] += net;
                        }
                    }
                }
                // odometer increment (last prefix axis fastest)
                if (once) { done = 1; continue; }
                int d = D - 2;
                while (d >= 0) { dp[d]++; if (dp[d] <= hi_d[d]) break; dp[d] = (d == 0) ? ((lo_d[0] > 0) ? lo_d[0] : 0) : lo_d[d]; d--; }
                if (d < 0) done = 1;
            }
        }
        #pragma omp critical
        {
            if (general) for (int lane = 0; lane < RWG_LANES; lane++) for (int b = 0; b < nb; b++) dH[b] += bc[lane * nbp + b];
            for (int b = 0; b < nb; b++) histogram[b] += dH[b]; st_pairs += l_pairs; st_windows += l_windows; st_redo += l_redo;
        }
        free(dH); free(cand); free(bc); free(d2buf); free(ibuf);
    }
    double t_corr = get_wall_time() - t0;

    long long total = ((long long)n_points * (n_points - 1)) / 2;
    stats->exact_distance_computations += st_pairs;
    stats->leaf_comparisons += st_windows;
    stats->pruned_pairs += total - st_pairs;
    stats->coarse_resolved_pairs += total - st_pairs;
    printf("   Correction mode: %s\n", general ? "general (per cell pair, multi-edge)" : sparse ? "sparse (row bitmaps, variant F)" : "dense (window per arc)");
    printf("   Correction: %lld windows, %lld point pairs examined, %lld source points redone in double\n", st_windows, st_pairs, st_redo);
    print_time("Grid build time:", t_grid);
    print_time("FFT + provisional time:", t_prov);
    printf("   (FFT alone: %.3f s)\n", t_fft);
    print_time("Arc table time:", t_arcs);
    print_time("Correction time:", t_corr);
    printf("   Arcs: %d\n", na);

    free(arcs); free(tab_a0); free(tab_a1); free(counts); free(cs); free(pd); free(rowbits); free(gmask);
    for (int k = 0; k < D; k++) free(pf[k]);
    free(cx); free(nonempty); free(row_start);
}

