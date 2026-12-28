"""From pieces of roof to houses: pieces that are one house are joined, small bits that stand alone are dropped."""
import numpy as np, shapely

TOUCH = .5      # metres: pieces this close are touching
PIECE = 45.     # m2: only a piece smaller than this belongs to the house it touches; two larger ones that touch are two houses of a row
BLOCK = 1500.   # m2: an outline this large with several houses inside is a plot or a block, not a house
LEAST = 20.     # m2: a bit smaller than this, alone, is a shed or an error
MOST = 250.     # m2: joined pieces never grow above this


def poly(g):
    """the polygons of a geometry, nothing else"""
    p = [q for q in shapely.get_parts(shapely.make_valid(g)) for q in ([q] if q.geom_type == 'Polygon' else shapely.get_parts(q)) if q.geom_type == 'Polygon' and q.area > .5]
    return p[0] if len(p) == 1 else shapely.multipolygons(p) if p else None


def houses(G, piece=PIECE):
    """G: outlines in metres -> list of (outline, [positions in G it is made of])."""
    G = [poly(g) for g in G]; at = [i for i, g in enumerate(G) if g is not None]; g = np.array([G[i] for i in at], object); n = len(at)
    if not n: return []
    A = shapely.area(g); own = np.arange(n)

    def top(i):
        while own[i] != i: own[i] = own[own[i]]; i = own[i]
        return i
    i, j = shapely.STRtree(g).query(g, 'dwithin', TOUCH); m = i < j; i, j = i[m], j[m]; size = A.copy(); gone = np.zeros(n, bool)
    if len(i):
        both = shapely.area(shapely.intersection(g[i], g[j])); small = np.minimum(A[i], A[j])
        twice = [(a, b) if A[a] < A[b] else (b, a) for a, b in zip(i[both > .4 * small], j[both > .4 * small])]; inside = np.bincount([b for _, b in twice], minlength=n) if twice else gone
        gone |= (A > BLOCK) & (inside >= 2)
        for a, b in twice:   # the same roof drawn twice: the larger drawing stays
            if not gone[a] and not gone[b]: gone[a if A[a] < A[b] else b] = True
        # how long the wall is that they share: what is left of one outline near the other
        wall = shapely.length(shapely.intersection(shapely.boundary(g[i]), shapely.buffer(g[j], TOUCH, quad_segs=1))); order = np.lexsort((j, i, -np.round(wall / np.sqrt(small), 2)))
        for k in order:   # the pieces that share most of their side first
            a, b = i[k], j[k]
            if gone[a] or gone[b]: continue
            a, b = top(a), top(b)
            if a != b and size[a] + size[b] <= MOST and min(size[a], size[b]) < piece: a, b = min(a, b), max(a, b); own[b] = a; size[a] += size[b]
    out = {}
    for k in range(n):
        if not gone[k]: out.setdefault(top(k), []).append(k)
    R = []
    for L in out.values():
        if sum(A[k] for k in L) < LEAST: continue
        s = g[L[0]] if len(L) == 1 else poly(shapely.buffer(shapely.union_all(shapely.buffer(g[L], TOUCH / 2, join_style='mitre')), -TOUCH / 2, join_style='mitre'))
        if s is not None: R.append((s, [at[k] for k in L]))
    return R
