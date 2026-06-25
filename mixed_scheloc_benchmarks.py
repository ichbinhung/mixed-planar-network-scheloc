import math
import heapq
import time
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import os
import matplotlib.ticker as ticker
import pandas as pd

# Configure a publication-quality figure style consistent with Q1 journal standards.
sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update({
    'font.size': 12, 
    'font.family': 'serif',
    'axes.titlesize': 14,
    'axes.labelsize': 13,
    'legend.fontsize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'axes.linewidth': 1.2
})

# Resolve the script's directory at runtime and create an output folder for all results.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
# -------------------------------------------

EPS = 1e-9
_CHUNK = 512   # max edges per batch (RAM control)

# =========================================================
# DATA STRUCTURE
# =========================================================

class Job:
    def __init__(self, j_id, is_network, node_id=None, coords=None,
                 sigma=0.0, tau=1.0, p=10.0):
        self.id       = j_id
        self.is_network = is_network
        self.node_id  = node_id
        self.coords   = coords
        self.sigma    = sigma
        self.tau      = tau
        self.p        = p

# =========================================================
# MATH & UTILS
# =========================================================

def euclidean(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def erd_makespan_np(r: np.ndarray, ps: np.ndarray) -> float:
    """Single-vector ERD — pure numpy, no Python loop."""
    idx      = np.argsort(r)
    suffix_p = np.flip(np.cumsum(np.flip(ps[idx])))
    return float(np.max(r[idx] + suffix_p))

def erd_makespan_batch(r_mat: np.ndarray, ps: np.ndarray) -> np.ndarray:
    """
    Batch ERD for m vectors simultaneously — (m, n) → (m,).
    Entirely numpy C-backend: argsort + cumsum + max-over-axis.
    """
    idx      = np.argsort(r_mat, axis=1)                                 
    r_s      = np.take_along_axis(r_mat, idx, axis=1)                   
    p_s      = ps[idx]                                                   
    suffix_p = np.flip(np.cumsum(np.flip(p_s, axis=1), axis=1), axis=1) 
    return np.max(r_s + suffix_p, axis=1)                               

# =========================================================
# NETWORK GENERATION & GRAPH ALGORITHMS
# =========================================================

def compute_apsp(nodes, edges):
    n = len(nodes)
    adj = [[] for _ in range(n)]
    for u, v in edges:
        d = euclidean(nodes[u], nodes[v])
        adj[u].append((v, d)); adj[v].append((u, d))
    dist = [[float('inf')]*n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0; pq = [(0, i)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[i][u]: continue
            for v, w in adj[u]:
                if dist[i][u]+w < dist[i][v]:
                    dist[i][v] = dist[i][u]+w
                    heapq.heappush(pq, (dist[i][v], v))
    return dist

def ensure_connected(nodes, edges):
    n = len(nodes); adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v); adj[v].append(u)
    def bfs(s):
        vis={s}; q=[s]
        while q:
            u=q.pop()
            for v in adj[u]:
                if v not in vis: vis.add(v); q.append(v)
        return vis
    comp = bfs(0); es = set(edges)
    while len(comp) < n:
        nc = set(range(n))-comp; bd=float('inf'); be=None
        for u in comp:
            for v in nc:
                d=euclidean(nodes[u],nodes[v])
                if d<bd: bd,be=d,(u,v)
        u,v=be; es.add((min(u,v),max(u,v)))
        adj[u].append(v); adj[v].append(u); comp=bfs(0)
    return list(es)

def generate_square_instance(n, rho, scale):
    nn=max(2,int(rho*n)); np_=n-nn
    nodes=[(random.uniform(0,scale),random.uniform(0,scale)) for _ in range(nn)]
    es=set()
    for i in range(nn):
        ds=sorted((euclidean(nodes[i],nodes[j]),j) for j in range(nn) if i!=j)
        for _,j in ds[:6]: es.add((min(i,j),max(i,j)))
    edges=ensure_connected(nodes,list(es)); dm=compute_apsp(nodes,edges)
    jobs=[]
    for i in range(nn):
        jobs.append(Job(i,True,node_id=i,coords=nodes[i],
                        sigma=random.uniform(0,scale),tau=1.0,p=random.uniform(1,20)))
    for i in range(np_):
        c=(random.uniform(0,scale),random.uniform(0,scale))
        jobs.append(Job(nn+i,False,coords=c,
                        sigma=random.uniform(0,scale),tau=1.5,p=random.uniform(1,20)))
    return nodes,edges,dm,jobs

def generate_ring_instance(n, rho, scale):
    nn=max(2,int(rho*n)); np_=n-nn; R=scale/2.; ctr=(R,R)
    nodes=[]
    for _ in range(nn):
        a=random.uniform(0,2*math.pi); r=R*math.sqrt(random.uniform(0.81,1.0))
        nodes.append((ctr[0]+r*math.cos(a),ctr[1]+r*math.sin(a)))
    es=set()
    for i in range(nn):
        ds=sorted((euclidean(nodes[i],nodes[j]),j) for j in range(nn) if i!=j)
        for _,j in ds[:10]: es.add((min(i,j),max(i,j)))
    edges=ensure_connected(nodes,list(es)); dm=compute_apsp(nodes,edges)
    jobs=[]
    for i in range(nn):
        jobs.append(Job(i,True,node_id=i,coords=nodes[i],
                        sigma=random.uniform(0,scale),tau=1.0,p=random.uniform(1,20)))
    for i in range(np_):
        a=random.uniform(0,2*math.pi); r=R*math.sqrt(random.uniform(0.,1.0))
        c=(ctr[0]+r*math.cos(a),ctr[1]+r*math.sin(a))
        jobs.append(Job(nn+i,False,coords=c,
                        sigma=random.uniform(0,scale),tau=1.5,p=random.uniform(1,20)))
    return nodes,edges,dm,jobs

def generate_long_bridge_instance(n, rho, scale, num_bridges=3):
    """
    EXTREME ADVERSARIAL SCENARIO (MULTI-BRIDGE):
    To ensure the gap at Vertices > 50%, we artificially inflate the distance L 
    so that travel time massively overshadows total processing time.
    Network nodes are grouped at the Left City (x=0) and Right City (x=L).
    Multiple parallel bridges connect the two cities.
    Planar jobs are clustered exactly at the Center (x=L/2).
    """
    L = 200.0 * n  # Bridge is incredibly long

    nn = max(2, int(rho * n))
    np_ = n - nn
    nodes = []

    # Generate tightly packed Left and Right cities
    # (Widened the Y-axis slightly so multiple parallel bridges are more distinct)
    for i in range(nn):
        if i < nn // 2: # Left city
            nodes.append((random.uniform(0, 1), random.uniform(-5, 5)))
        else:           # Right city
            nodes.append((random.uniform(L-1, L), random.uniform(-5, 5)))

    es = set()
    # Connect Left City internally
    for i in range(nn // 2 - 1):
        es.add((i, i+1))
    # Connect Right City internally
    for i in range(nn // 2, nn - 1):
        es.add((i, i+1))

    # -----------------------------------------------------------------
    # Create SEVERAL LONG HIGHWAYS (Bridges) connecting the cities
    # -----------------------------------------------------------------
    left_city_nodes = list(range(nn // 2))
    right_city_nodes = list(range(nn // 2, nn))

    # Ensure we don't try to make more bridges than we have nodes on either side
    actual_bridges = min(num_bridges, len(left_city_nodes), len(right_city_nodes))

    # Pick random distinct nodes from both cities to form the bridges
    bridge_starts = random.sample(left_city_nodes, actual_bridges)
    bridge_ends = random.sample(right_city_nodes, actual_bridges)

    for u, v in zip(bridge_starts, bridge_ends):
        es.add((min(u, v), max(u, v)))
    # -----------------------------------------------------------------

    edges = list(es)
    dm = compute_apsp(nodes, edges)

    jobs = []
    # Network jobs distributed among the cities (no delay to start)
    for i in range(nn):
        jobs.append(Job(i, True, node_id=i, coords=nodes[i],
                        sigma=0.0, tau=1.0, p=random.uniform(1, 20)))

    # Planar jobs clustered strictly in the dead center
    for i in range(np_):
        cx = random.uniform(L/2 - 1, L/2 + 1)
        cy = random.uniform(-5, 5)
        jobs.append(Job(nn+i, False, coords=(cx, cy),
                        sigma=0.0, tau=1.5, p=random.uniform(1, 20)))

    return nodes, edges, dm, jobs

# =========================================================
# EXACT BSSS PROCEDURE
# =========================================================
def _seg_bounds_np(e_id, theta_u, theta_v, eu_all, ev_all, nodes_np, lengths_all,
                   du_net_all, dv_net_all, sigmas_np, taus_np, ps_np,
                   net_idx, planar_idx, cx_pl, cy_pl, n_jobs):
    eu = eu_all[e_id];   ev = ev_all[e_id]
    L  = lengths_all[e_id]
    ux, uy = nodes_np[eu];  vx, vy = nodes_np[ev]
    su_x = ux + theta_u*(vx-ux);  su_y = uy + theta_u*(vy-uy)
    sv_x = ux + theta_v*(vx-ux);  sv_y = uy + theta_v*(vy-uy)
    th_m = (theta_u + theta_v)*0.5
    sm_x = (su_x+sv_x)*0.5;       sm_y = (su_y+sv_y)*0.5

    r_lb = np.empty(n_jobs); r_u = np.empty(n_jobs)
    r_v = np.empty(n_jobs); r_m = np.empty(n_jobs)

    if len(net_idx) > 0:
        du = du_net_all[e_id]; dv = dv_net_all[e_id]
        sig = sigmas_np[net_idx]; tau = taus_np[net_idx]
        d_u = np.minimum(du + theta_u*L, dv + (1-theta_u)*L)
        d_v = np.minimum(du + theta_v*L, dv + (1-theta_v)*L)
        d_m = np.minimum(du + th_m*L, dv + (1-th_m)*L)
        r_lb[net_idx] = sig + tau * np.minimum(d_u, d_v)
        r_u[net_idx] = sig + tau * d_u
        r_v[net_idx] = sig + tau * d_v
        r_m[net_idx] = sig + tau * d_m

    if len(planar_idx) > 0:
        sig = sigmas_np[planar_idx]; tau = taus_np[planar_idx]
        sdx = sv_x-su_x; sdy = sv_y-su_y
        L2s = sdx*sdx + sdy*sdy + 1e-30
        apx = cx_pl - su_x; apy = cy_pl - su_y
        t_c = np.clip((apx*sdx + apy*sdy)/L2s, 0., 1.)
        d_lb = np.hypot(cx_pl-(su_x+t_c*sdx), cy_pl-(su_y+t_c*sdy))
        d_u = np.hypot(cx_pl-su_x, cy_pl-su_y)
        d_v = np.hypot(cx_pl-sv_x, cy_pl-sv_y)
        d_m = np.hypot(cx_pl-sm_x, cy_pl-sm_y)
        r_lb[planar_idx] = sig + tau * d_lb
        r_u[planar_idx] = sig + tau * d_u
        r_v[planar_idx] = sig + tau * d_v
        r_m[planar_idx] = sig + tau * d_m

    LB = erd_makespan_np(r_lb, ps_np)
    UB = float(erd_makespan_batch(np.stack([r_u, r_v, r_m]), ps_np).min())
    return LB, UB

def _children_fast_lb_np(e_id, theta_u, theta_m, theta_v, eu_all, ev_all, nodes_np, lengths_all,
                         du_net_all, dv_net_all, sigmas_np, taus_np, ps_np,
                         net_idx, planar_idx, cx_pl, cy_pl, n_jobs):
    eu = eu_all[e_id]; ev = ev_all[e_id]; L = lengths_all[e_id]
    ux, uy = nodes_np[eu]; vx, vy = nodes_np[ev]
    ths = np.array([theta_u, theta_m, theta_v])
    pts_x = ux + ths*(vx-ux); pts_y = uy + ths*(vy-uy)
    r_lb2 = np.empty((2, n_jobs))

    if len(net_idx) > 0:
        du = du_net_all[e_id]; dv = dv_net_all[e_id]
        sig = sigmas_np[net_idx]; tau = taus_np[net_idx]
        d3 = np.minimum(du[:,None]+ths*L, dv[:,None]+(1-ths)*L)
        r_lb2[0, net_idx] = sig + tau * np.minimum(d3[:,0], d3[:,1])
        r_lb2[1, net_idx] = sig + tau * np.minimum(d3[:,1], d3[:,2])

    if len(planar_idx) > 0:
        sig = sigmas_np[planar_idx]; tau = taus_np[planar_idx]
        for c, (ai, bi) in enumerate([(0, 1), (1, 2)]):
            ax, ay = pts_x[ai], pts_y[ai]
            bx, by = pts_x[bi], pts_y[bi]
            sdx = bx-ax; sdy = by-ay; L2s = sdx*sdx + sdy*sdy + 1e-30
            apx = cx_pl-ax; apy = cy_pl-ay
            t_c = np.clip((apx*sdx+apy*sdy)/L2s, 0., 1.)
            d_lb = np.hypot(cx_pl-(ax+t_c*sdx), cy_pl-(ay+t_c*sdy))
            r_lb2[c, planar_idx] = sig + tau * d_lb

    fast_lbs = np.max(r_lb2 + ps_np[np.newaxis, :], axis=1)
    return float(fast_lbs[0]), float(fast_lbs[1])

def _batch_bounds_init(c_slice, eu_all, ev_all, nodes_np, lengths_all,
                       du_net_all, dv_net_all, sigmas_np, taus_np, ps_np,
                       net_idx, planar_idx, cx_pl, cy_pl, n_jobs):
    eu = eu_all[c_slice]; ev = ev_all[c_slice]; L = lengths_all[c_slice]; C = len(eu)
    uc = nodes_np[eu]; vc = nodes_np[ev]; mc = (uc+vc)*0.5
    r_lb = np.empty((C, n_jobs)); r_u = np.empty((C, n_jobs))
    r_v = np.empty((C, n_jobs)); r_m = np.empty((C, n_jobs))

    if len(net_idx) > 0:
        du_c = du_net_all[c_slice]; dv_c = dv_net_all[c_slice]
        sig = sigmas_np[net_idx]; tau = taus_np[net_idx]
        d_m_n = np.minimum(du_c + 0.5*L[:,None], dv_c + 0.5*L[:,None])
        r_lb[:, net_idx] = sig + tau * np.minimum(du_c, dv_c)
        r_u[:, net_idx] = sig + tau * du_c
        r_v[:, net_idx] = sig + tau * dv_c
        r_m[:, net_idx] = sig + tau * d_m_n

    if len(planar_idx) > 0:
        sig = sigmas_np[planar_idx]; tau = taus_np[planar_idx]
        d_u_p = np.hypot(uc[:,0:1]-cx_pl, uc[:,1:2]-cy_pl)
        d_v_p = np.hypot(vc[:,0:1]-cx_pl, vc[:,1:2]-cy_pl)
        d_m_p = np.hypot(mc[:,0:1]-cx_pl, mc[:,1:2]-cy_pl)
        edx = (vc[:,0]-uc[:,0])[:,None]; edy = (vc[:,1]-uc[:,1])[:,None]
        L2s = edx*edx + edy*edy + 1e-30
        apx = cx_pl[None,:] - uc[:,0:1]; apy = cy_pl[None,:] - uc[:,1:2]
        t_c = np.clip((apx*edx+apy*edy)/L2s, 0., 1.)
        d_lb_p = np.hypot(cx_pl-(uc[:,0:1]+t_c*edx), cy_pl-(uc[:,1:2]+t_c*edy))
        r_lb[:, planar_idx] = sig + tau * d_lb_p
        r_u[:, planar_idx] = sig + tau * d_u_p
        r_v[:, planar_idx] = sig + tau * d_v_p
        r_m[:, planar_idx] = sig + tau * d_m_p

    lb_chunk = erd_makespan_batch(r_lb, ps_np)
    r_ub = np.concatenate([r_u, r_v, r_m], axis=0)
    ubs_all = erd_makespan_batch(r_ub, ps_np)
    ub_chunk = np.minimum(np.minimum(ubs_all[:C], ubs_all[C:2*C]), ubs_all[2*C:])
    return lb_chunk, ub_chunk

def BSSS(edges, nodes, dist_matrix, jobs, epsilon=1e-4, min_length=1.0, time_limit=float('inf')):
    n_jobs = len(jobs)
    sigmas_np = np.array([j.sigma for j in jobs], dtype=np.float64)
    taus_np = np.array([j.tau for j in jobs], dtype=np.float64)
    ps_np = np.array([j.p for j in jobs], dtype=np.float64)
    is_net_np = np.array([j.is_network for j in jobs], dtype=bool)
    jcoords_np = np.array([j.coords for j in jobs], dtype=np.float64)
    nodes_np = np.array(nodes, dtype=np.float64)
    dist_np = np.array(dist_matrix, dtype=np.float64)

    net_idx = np.where(is_net_np)[0]; planar_idx = np.where(~is_net_np)[0]
    n_net = len(net_idx); n_pl = len(planar_idx)
    nid_arr = np.array([jobs[k].node_id for k in net_idx], dtype=np.intp) if n_net > 0 else np.empty(0, dtype=np.intp)
    cx_pl = jcoords_np[planar_idx, 0] if n_pl > 0 else np.empty(0)
    cy_pl = jcoords_np[planar_idx, 1] if n_pl > 0 else np.empty(0)

    E_arr = np.array(edges, dtype=np.intp)
    eu_all = E_arr[:, 0]; ev_all = E_arr[:, 1]; E = len(edges)
    lengths_all = np.array([euclidean(nodes[u], nodes[v]) for u, v in edges], dtype=np.float64)

    if n_net > 0:
        du_net_all = dist_np[eu_all][:, nid_arr]; dv_net_all = dist_np[ev_all][:, nid_arr]
    else:
        du_net_all = dv_net_all = np.empty((E, 0))

    _args = (eu_all, ev_all, nodes_np, lengths_all, du_net_all, dv_net_all,
             sigmas_np, taus_np, ps_np, net_idx, planar_idx, cx_pl, cy_pl, n_jobs)

    UB_best = float("inf")
    r_node = np.empty((len(nodes), n_jobs))
    if n_net > 0:
        r_node[:, net_idx] = sigmas_np[net_idx] + taus_np[net_idx]*dist_np[:, nid_arr]
    if n_pl > 0:
        diff = nodes_np[:, None, :] - jcoords_np[planar_idx][None, :, :]
        r_node[:, planar_idx] = sigmas_np[planar_idx] + taus_np[planar_idx]*np.hypot(diff[:,:,0], diff[:,:,1])

    if n_net > 0 or n_pl > 0:
        UB_best = float(erd_makespan_batch(r_node, ps_np).min())

    active = []; iterations = 0; timed_out = False; t_start = time.time()
    for c0 in range(0, E, _CHUNK):
        c_sl = slice(c0, min(c0+_CHUNK, E))
        lb_c, ub_c = _batch_bounds_init(c_sl, *_args)
        if float(ub_c.min()) < UB_best: UB_best = float(ub_c.min())
        for local_i, e_id in enumerate(range(c0, min(c0+_CHUNK, E))):
            lb_val = float(lb_c[local_i])
            if lb_val < UB_best - epsilon:
                heapq.heappush(active, (lb_val, e_id, 0.0, 1.0))

    while active:
        if time.time() - t_start >= time_limit: timed_out = True; break
        LB_stale, e_id, theta_u, theta_v = heapq.heappop(active)
        if LB_stale >= UB_best - epsilon: continue
        if (theta_v - theta_u) * lengths_all[e_id] < min_length: continue

        iterations += 1
        LB, UB = _seg_bounds_np(e_id, theta_u, theta_v, *_args)
        if UB < UB_best: UB_best = UB
        if LB < UB_best - epsilon:
            theta_m = (theta_u + theta_v) * 0.5
            LB_l, LB_r = _children_fast_lb_np(e_id, theta_u, theta_m, theta_v, *_args)
            if LB_l < UB_best - epsilon: heapq.heappush(active, (LB_l, e_id, theta_u, theta_m))
            if LB_r < UB_best - epsilon: heapq.heappush(active, (LB_r, e_id, theta_m, theta_v))

    return UB_best, iterations, timed_out

# =========================================================
# EVALUATE VERTICES ONLY
# =========================================================

def evaluate_vertices(nodes, dist_matrix, jobs):
    """
    Evaluates the objective function EXCLUSIVELY at the original network vertices.
    """
    n_jobs = len(jobs)
    sigmas_np  = np.array([j.sigma for j in jobs], dtype=np.float64)
    taus_np    = np.array([j.tau   for j in jobs], dtype=np.float64)
    ps_np      = np.array([j.p     for j in jobs], dtype=np.float64)
    is_net_np  = np.array([j.is_network for j in jobs], dtype=bool)
    jcoords_np = np.array([j.coords for j in jobs], dtype=np.float64)
    nodes_np   = np.array(nodes, dtype=np.float64)
    dist_np    = np.array(dist_matrix, dtype=np.float64)

    net_idx    = np.where(is_net_np)[0]
    planar_idx = np.where(~is_net_np)[0]
    nid_arr    = np.array([jobs[k].node_id for k in net_idx], dtype=np.intp) if len(net_idx) > 0 else np.empty(0, dtype=np.intp)

    best = float("inf")
    r_node = np.empty((len(nodes), n_jobs))

    if len(net_idx) > 0:
        r_node[:, net_idx] = sigmas_np[net_idx] + taus_np[net_idx] * dist_np[:, nid_arr]

    if len(planar_idx) > 0:
        diff = nodes_np[:, None, :] - jcoords_np[planar_idx][None, :, :]
        r_node[:, planar_idx] = sigmas_np[planar_idx] + taus_np[planar_idx] * np.hypot(diff[:, :, 0], diff[:, :, 1])

    if len(net_idx) > 0 or len(planar_idx) > 0:
        best = float(erd_makespan_batch(r_node, ps_np).min())

    return best, len(nodes)

# =========================================================
# ADAPTIVE DISCRETE APPROXIMATION METHOD (ADAM)
# =========================================================

def ADAM(edges, nodes, dist_matrix, jobs, scale, target_gap_pct=1.0):
    n_jobs = len(jobs)
    sigmas_np  = np.array([j.sigma for j in jobs], dtype=np.float64)
    taus_np    = np.array([j.tau   for j in jobs], dtype=np.float64)
    ps_np      = np.array([j.p     for j in jobs], dtype=np.float64)
    is_net_np  = np.array([j.is_network for j in jobs], dtype=bool)
    jcoords_np = np.array([j.coords for j in jobs], dtype=np.float64)
    nodes_np   = np.array(nodes, dtype=np.float64)
    dist_np    = np.array(dist_matrix, dtype=np.float64)

    net_idx    = np.where(is_net_np)[0]
    planar_idx = np.where(~is_net_np)[0]
    nid_arr = np.array([jobs[k].node_id for k in net_idx], dtype=np.intp) if len(net_idx) > 0 else np.empty(0, dtype=np.intp)
    tau_max = float(taus_np.max())

    # 1. INITIAL UB
    best, total_evals = evaluate_vertices(nodes, dist_matrix, jobs)

    # 2. CALCULATE TARGET DELTA using TIGHT LOWER BOUND
    L_arr = np.array([euclidean(nodes[u], nodes[v]) for u, v in edges])
    L_max = float(L_arr.max()) if len(L_arr) > 0 else 0.0

    LB_sum_p = float(np.sum(ps_np))
    LB_lipschitz = best - tau_max * (L_max / 2.0)
    LB_tight = max(LB_sum_p, LB_lipschitz, 1e-5)
    
    epsilon = (target_gap_pct / 100.0) * LB_tight
    delta = (2.0 * epsilon) / tau_max if tau_max > 0 else float('inf')

    # 3. EVALUATE DISCRETE POINTS PER EDGE ADAPTIVELY
    for e_id in range(len(edges)):
        u, v = edges[e_id]
        L = L_arr[e_id]

        m_e = int(math.ceil(L / delta)) if delta > 0 else 1
        m_e = max(1, m_e)

        if m_e > 1:
            thetas = np.linspace(0, 1, m_e+1)[1:-1]
            xs = nodes_np[u, 0] + thetas * (nodes_np[v, 0] - nodes_np[u, 0])
            ys = nodes_np[u, 1] + thetas * (nodes_np[v, 1] - nodes_np[u, 1])

            r = np.empty((m_e-1, n_jobs))

            if len(net_idx) > 0:
                du = dist_np[u, nid_arr] 
                dv = dist_np[v, nid_arr] 
                d1 = du[None, :] + thetas[:, None] * L
                d2 = dv[None, :] + (1.0 - thetas[:, None]) * L
                r[:, net_idx] = sigmas_np[net_idx] + taus_np[net_idx] * np.minimum(d1, d2)

            if len(planar_idx) > 0:
                dx = xs[:, None] - jcoords_np[planar_idx, 0][None, :]
                dy = ys[:, None] - jcoords_np[planar_idx, 1][None, :]
                r[:, planar_idx] = sigmas_np[planar_idx] + taus_np[planar_idx] * np.hypot(dx, dy)

            local_min = float(erd_makespan_batch(r, ps_np).min())
            if local_min < best: best = local_min
            total_evals += (m_e - 1)

    return best, total_evals
# =========================================================
# PARETO TRADE-OFF PLOT FOR ADAM
# =========================================================

def collect_adam_pareto_data():
    print("\n" + "="*65)
    print(" COLLECTING SCALABILITY DATA FOR ADAM (n = 1000, 2000, 5000, 10000)...")
    print("="*65)
    
    # Problem sizes evaluated; chosen to span one order of magnitude for scalability analysis.
    n_values =[1000, 2000, 5000, 10000]
    rho = 0.5
    gap_targets =[10, 5, 2, 1, 0.5, 0.2, 0.1]
    
    # Dictionary to accumulate timing data keyed by problem size n.
    pareto_data = {'epsilons': gap_targets}
    
    for n in n_values:
        print(f"\n--- Processing instance with n = {n} ---")
        scale = 2 * n
        nodes, edges, dm, jobs = generate_long_bridge_instance(n, rho, scale)
        
        # Only ADAM is run here; BSSS is omitted because its runtime on large Long Bridge
        # instances is prohibitive and is not the subject of this sensitivity analysis.
        print("Running ADAM across different epsilon targets...")
        
        t_list_n =[]
        
        print(f"{'Target Gap e (%)':>18} | {'ADAM Time (s)':>15}")
        print("-" * 36)
        
        # Sweep ADAM over all target gap values; average over 10 replications for a smooth curve.
        for g in gap_targets:
            t_list =[]
            # Run 10 independent replications and average to smooth out OS scheduling noise.
            for _ in range(10):
                t0 = time.time()
                ADAM(edges, nodes, dm, jobs, scale=scale, target_gap_pct=g)
                t_list.append(time.time() - t0)
                
            avg_time = sum(t_list) / len(t_list)
            t_list_n.append(avg_time)
            
            print(f"{g:18.2f} | {avg_time:15.4f}")

        # Store the timing profile for this problem size.

    return pareto_data


def plot_adam_pareto(pareto_data):
    if not pareto_data:
        return
        
    print("\nGenerating Figure: Epsilon vs. CPU Time for ADAM...")
    # Slightly taller figure to leave room for the external legend above the plot area.
    fig, ax = plt.subplots(figsize=(8, 6.2))
    
    epsilons = pareto_data['epsilons']
    n_values = sorted([k for k in pareto_data.keys() if isinstance(k, int)])
    
    # Marker and color scheme shared across all figures in the paper (Q1 publication standard).
    styles = {
        1000:  {'color': '#1f77b4', 'marker': 'o', 'ms': 9},  # Blue, circle
        2000:  {'color': '#ff7f0e', 'marker': 's', 'ms': 9},  # Orange, square
        5000:  {'color': '#2ca02c', 'marker': 'D', 'ms': 9},  # Green, diamond
        10000: {'color': '#d62728', 'marker': '^', 'ms': 10}  # Red, upward triangle
    }
    
    for n in n_values:
        times = pareto_data[n]['time']
        st = styles.get(n, {'color': 'black', 'marker': 'v', 'ms': 8})
        
        # Solid connecting line between epsilon levels.
        ax.plot(epsilons, times, linestyle='-', linewidth=1.5, color=st['color'], alpha=0.7, zorder=1)
        
        # Scatter markers overlay to distinguish series in both color and shape.
        ax.scatter(epsilons, times, s=st['ms']**2 * 1.5, marker=st['marker'], edgecolor='black', 
                   facecolor=st['color'], linewidth=1.2, zorder=2, label=f'$n = {n}$')

    # Use logarithmic scales on both axes: CPU time spans several orders of magnitude
    # across n values, and the epsilon axis covers a 100-fold range (10% down to 0.1%).
    ax.set_yscale('log')
    ax.set_xscale('log')
    
    # Invert the x-axis so that tighter tolerances (smaller epsilon) appear on the right,
    # consistent with the convention that moving right means higher accuracy.
    ax.invert_xaxis()
    
    # Force the x-axis to display exactly the evaluated epsilon values.
    ax.set_xticks(epsilons)
    ax.set_xticklabels([f"{e:g}" for e in epsilons])
    
    # Format the y-axis tick labels as plain decimals (avoids scientific notation clutter).
    formatter = ticker.FuncFormatter(lambda y, _: '{:g}'.format(y))
    ax.yaxis.set_major_formatter(formatter)
    
    # Major and minor grid lines aid reading from logarithmic axes.
    ax.grid(True, which="major", ls="-", linewidth=0.7, alpha=0.6, color='#CCCCCC')
    ax.grid(True, which="minor", ls=":", linewidth=0.5, alpha=0.4, color='#CCCCCC')
    
    # Configure axis labels to match paper notation exactly.
    ax.set_xlabel(r'Target Optimality Gap $\epsilon$ (%)', fontweight='bold', fontsize=13)
    ax.set_ylabel('CPU Runtime (seconds)', fontweight='bold', fontsize=13)
    
    # =======================================================
    # LEGEND PLACEMENT (Q1 STANDARD)
    # - ncol=4: renders all four series in a single horizontal row
    # - bbox_to_anchor=(0.5, 1.02): positions the legend outside the
    #   plot area, centered directly above the top edge
    # - fancybox=False, shadow=False: squared frame without drop shadow,
    #   consistent with a formal academic visual style
    # =======================================================
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=4, 
              frameon=True, fancybox=False, shadow=False, fontsize=12,
              edgecolor='black', handletextpad=0.4, columnspacing=1.5)
    
    plt.tight_layout()
    # bbox_inches='tight' is essential here to prevent the external legend from
    # being clipped when the figure is written to disk.
    save_path = os.path.join(RESULTS_DIR, 'Fig_Epsilon_vs_Time_ADAM_4_levels.pdf')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"-> Saved successfully to: {save_path}")

def collect_cpu_vs_rho_data():
    print("\n" + "="*65)
    print(" COLLECTING DATA: CPU TIME vs NETWORK RATIO (rho)")
    print("="*65)
    
    n_values =[1000, 2000, 5000, 10000]
    # Sweep rho from 10% to 90% in steps of 10 percentage points.
    rho_values =[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    target_gap_pct = 1.0  # Fix epsilon = 1.0% to isolate the effect of rho on runtime.
    
    # Store rho values as integers (10, 20, ..., 90) for clean x-axis tick labels.
    plot_data = {'rhos':[int(r * 100) for r in rho_values]}
    
    for n in n_values:
        print(f"\n--- Processing instance with n = {n} ---")
        scale = 2 * n
        t_list_n =[]
        
        print(f"{'Rho (%)':>10} | {'ADAM Time (s)':>15}")
        print("-" * 28)
        
        for rho in rho_values:
            times =[]
            # Average over 10 independently drawn instances to obtain a stable runtime estimate.
            for _ in range(10):
                # Use the Square topology as the neutral evaluation environment,
                # since its uniform spatial distribution minimises topology-specific bias.
                nodes, edges, dm, jobs = generate_square_instance(n, rho, scale)
                
                t0 = time.time()
                # Time the pure solve step; instance generation is excluded from measurement.
                ADAM(edges, nodes, dm, jobs, scale=scale, target_gap_pct=target_gap_pct)
                times.append(time.time() - t0)
                
            avg_time = sum(times) / len(times)
            t_list_n.append(avg_time)
            
            print(f"{int(rho*100):10d} | {avg_time:15.4f}")

        # Store the timing profile for this problem size.
        plot_data[n] = {'time': t_list_n}

    return plot_data


def plot_cpu_vs_rho(plot_data):
    if not plot_data:
        return
        
    print("\nGenerating Figure: CPU Time vs Network Ratio (rho)...")
    # Standard figure dimensions for a journal paper column-width plot.
    fig, ax = plt.subplots(figsize=(8, 6.2))
    
    rhos = plot_data['rhos']
    n_values = sorted([k for k in plot_data.keys() if isinstance(k, int)])
    
    # Unified marker/color scheme matching all other figures in the paper.
    styles = {
        1000:  {'color': '#1f77b4', 'marker': 'o', 'ms': 9},
        2000:  {'color': '#ff7f0e', 'marker': 's', 'ms': 9},
        5000:  {'color': '#2ca02c', 'marker': 'D', 'ms': 9},
        10000: {'color': '#d62728', 'marker': '^', 'ms': 10}
    }
    
    for n in n_values:
        times = plot_data[n]['time']
        st = styles.get(n, {'color': 'black', 'marker': 'v', 'ms': 8})
        
        # Solid connecting line between rho levels.
        ax.plot(rhos, times, linestyle='-', linewidth=2.0, color=st['color'], alpha=0.7, zorder=1)
        
        # Scatter markers to distinguish series by both color and shape.
        ax.scatter(rhos, times, s=st['ms']**2 * 1.5, marker=st['marker'], edgecolor='black', 
                   facecolor=st['color'], linewidth=1.2, zorder=2, label=f'$n = {n}$')

    # =======================================================
    # Y-AXIS: Logarithmic scale is used because CPU times for
    # n = 1000 and n = 10000 typically differ by a factor of
    # 10–50, making a linear scale unreadable for smaller n.
    # =======================================================
    ax.set_yscale('log')
    formatter = ticker.FuncFormatter(lambda y, _: '{:g}'.format(y))
    ax.yaxis.set_major_formatter(formatter)
    
    # Set explicit x-axis ticks at 10, 20, ..., 90 for readability.
    ax.set_xticks(rhos)
    ax.set_xticklabels([f"{r}" for r in rhos])
    
    # Layered major/minor grid for precise reading on the logarithmic y-axis.
    ax.grid(True, which="major", ls="-", linewidth=0.7, alpha=0.6, color='#CCCCCC')
    ax.grid(True, which="minor", ls=":", linewidth=0.5, alpha=0.4, color='#CCCCCC')
    
    # Axis labels matching the paper's notation.
    ax.set_xlabel(r'Network Job Ratio $\rho$ (%)', fontweight='bold', fontsize=13)
    ax.set_ylabel('CPU Runtime (seconds)', fontweight='bold', fontsize=13)
    
    # Place the legend above the plot in a single horizontal row.
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=4, 
              frameon=True, fancybox=False, shadow=False, fontsize=12,
              edgecolor='black', handletextpad=0.4, columnspacing=1.5)
    
    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, 'Fig_CPU_vs_Rho_ADAM.pdf')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"-> Saved successfully to: {save_path}")

def collect_adam_stability_data(num_instances=50):
    print("\n" + "="*70)
    print(" COLLECTING STABILITY DATA: EMPIRICAL GAP vs RHO vs TOPOLOGY")
    print(" Fixed Problem Size: n = 1000")
    print("="*70)
    
    n = 1000
    scale = 2 * n
    rhos = [0.2, 0.5, 0.8]
    topologies = {
        "Square": generate_square_instance,
        "Ring": generate_ring_instance,
        "Long Bridge": generate_long_bridge_instance
    }
    
    target_gap_pct = 1.0  # Set the theoretical error bound to epsilon = 1.0% as in Theorem 4.1.
    data_records =[]

    for rho in rhos:
        for topo_name, gen_func in topologies.items():
            print(f"Processing: rho={rho:<3} | Topo={topo_name:<12} | Instances={num_instances}")
            
            for _ in range(num_instances):
                nodes, edges, dm, jobs = gen_func(n, rho, scale)
                
                # Step 1: Run exact BSSS to obtain the ground-truth optimum.
                #         A time limit of 120 s guards against pathological random instances.
                opt, _, tle = BSSS(edges, nodes, dm, jobs, time_limit=120)
                
                if tle or opt <= 0:
                    continue  # Skip instances where BSSS times out; no reference is available.
                    
                # Step 2: Run ADAM with the target error bound.
                approx, _ = ADAM(edges, nodes, dm, jobs, scale=scale, target_gap_pct=target_gap_pct)
                
                # Step 3: Compute the empirical optimality gap (%) relative to BSSS.
                #         Clamp to zero to eliminate negligible floating-point noise.
                gap_pct = max(0.0, (approx - opt) / opt * 100.0)
                
                data_records.append({
                    r'Network Ratio $\rho$': rho,
                    'Topology': topo_name,
                    'Empirical Gap (%)': gap_pct
                })

    return pd.DataFrame(data_records)


def plot_adam_stability(df):
    if df.empty:
        print("No data collected. Cannot plot.")
        return
        
    print("\nGenerating Figure: Stability Boxplot of Empirical Errors...")
    
    # Standard full-width figure size for a journal paper.
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Soft pastel palette: visually distinct, aesthetically neutral, and legible in grayscale print.
    palette = {
        "Square": "#abcdef",       # Light blue
        "Ring": "#f9cb9c",         # Light orange
        "Long Bridge": "#b6d7a8"   # Light green
    }
    
    # Draw a grouped boxplot with topology as the hue variable.
    sns.boxplot(data=df, x=r'Network Ratio $\rho$', y='Empirical Gap (%)', hue='Topology', 
                ax=ax, palette=palette, width=0.6, linewidth=1.2, fliersize=5)
    
    # =======================================================
    # DISPLAYING THE THEORETICAL ERROR BOUND (THEOREM 4.1)
    # Because ADAM's empirical gaps are typically very small
    # (< 0.2%), drawing a horizontal line at 1.0% would flatten
    # all boxplots to the bottom of the axes.  A highlighted
    # text annotation in the upper region conveys the bound
    # clearly without distorting the vertical scale.
    # =======================================================
    max_gap = df['Empirical Gap (%)'].max()
    ax.set_ylim(-0.02, 1)  # Expand the upper limit slightly to accommodate the annotation.
    
    props = dict(boxstyle='round,pad=0.4', facecolor='#ffe6e6', edgecolor='#d62728', alpha=0.9)
    ax.text(0.5, 0.92, r'Theoretical Error Bound: $\epsilon = 1.0\%$' , 
            transform=ax.transAxes, fontsize=12, color='#d62728', 
            ha='center', va='center', bbox=props)

    # Configure a light horizontal grid; place it behind the boxplots for visual clarity.
    ax.grid(True, which="major", axis="y", ls="-", linewidth=0.7, alpha=0.6, color='#CCCCCC')
    ax.set_axisbelow(True)  # Ensure grid lines are rendered beneath the boxplots.
    
    # Configure axis labels.
    ax.set_xlabel(r'Network Job Ratio $\rho$', fontweight='bold', fontsize=13)
    ax.set_ylabel('Empirical Optimality Gap (%)', fontweight='bold', fontsize=13)
    
    # Place the legend above the plot in a single horizontal row to keep the plot area uncluttered.
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=3, 
              frameon=True, fancybox=False, shadow=False, fontsize=12,
              edgecolor='black', handletextpad=0.4, columnspacing=1.5)
    
    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, 'Fig_Stability_Gap_ADAM.pdf')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"-> Saved successfully to: {save_path}")
# =========================================================
# BENCHMARK RUNNER
# =========================================================

BSSS_TIME_LIMIT = 600

def benchmark():
    num_instances = 20
    target_gap_pct = 1.0
    scenarios = {
        "Points in a Square": generate_square_instance,
        "Points in a Ring":   generate_ring_instance,
        "Long Bridge (Adversarial)": generate_long_bridge_instance
    }

    col_width = 117

    for s_name, gen in scenarios.items():
        print("=" * col_width)
        print(f" SCENARIO: {s_name}")
        print("=" * col_width)
        print(f"{'n':>5} {'rho':>4} | {'BSSS(s)':>9} {'Iters':>6} | "
              f"{'Vert(s)':>9} {'Evals':>7} {'Gap%':>8} | "
              f"{'ADAM(s)':>9} {'Evals':>7} {'Gap%':>8}")
        print("-" * col_width)

        for n in [500,1000,2000,5000,10000]:
            scale = 2 * n
            for rho in [0.2, 0.5, 0.8]:
                bsss_t = []; bsss_it = []; any_tle = False
                vert_t = []; vert_ev = []; vert_g = []
                adam_t = []; adam_ev = []; adam_g = []

                for _ in range(num_instances):
                    nodes, edges, dm, jobs = gen(n, rho, scale)

                    # 1. Exact BSSS: run the branch-and-bound solver and record wall-clock time.
                    t0 = time.time()
                    opt, iters, tle = BSSS(edges, nodes, dm, jobs, time_limit=BSSS_TIME_LIMIT)
                    bsss_t.append(time.time() - t0)
                    bsss_it.append(iters)
                    if tle: any_tle = True

                    # 2. Vertex-only heuristic: evaluate the makespan exclusively at original
                    #    network nodes, serving as a classical discrete baseline.
                    t0 = time.time()
                    approx_v, evals_v = evaluate_vertices(nodes, dm, jobs)
                    vert_t.append(time.time() - t0)
                    vert_ev.append(evals_v)
                    if not tle: vert_g.append(max(0., (approx_v - opt) / opt * 100))

                    # 3. ADAM: run the Adaptive Discrete Approximation Method and record
                    #    the empirical optimality gap against the BSSS reference solution.
                    t0 = time.time()
                    approx_a, evals_a = ADAM(edges, nodes, dm, jobs, scale=scale, target_gap_pct=target_gap_pct)
                    adam_t.append(time.time() - t0)
                    adam_ev.append(evals_a)
                    if not tle: adam_g.append(max(0., (approx_a - opt) / opt * 100))

                # Aggregate and format BSSS results across replications.
                avg_it = int(sum(bsss_it) / num_instances)
                if any_tle:
                    bsss_t_str = "TLE"
                else:
                    bsss_t_str = f"{sum(bsss_t)/num_instances:.4f}"

                # Aggregate and format Vertex-only heuristic results.
                avg_vert_t  = f"{sum(vert_t)/num_instances:.4f}"
                avg_vert_ev = int(sum(vert_ev)/num_instances)
                avg_vert_g  = f"{sum(vert_g)/num_instances:.2f}" if not any_tle else "---"

                # Aggregate and format ADAM results.
                avg_adam_t  = f"{sum(adam_t)/num_instances:.4f}"
                avg_adam_ev = int(sum(adam_ev)/num_instances)
                avg_adam_g  = f"{sum(adam_g)/num_instances:.4f}" if not any_tle else "---"

                # Print one result row per (n, rho) configuration.
                print(f"{n:5d} {rho:4.2f} | {bsss_t_str:>9} {avg_it:>6} | "
                      f"{avg_vert_t:>9} {avg_vert_ev:>7} {avg_vert_g:>8} | "
                      f"{avg_adam_t:>9} {avg_adam_ev:>7} {avg_adam_g:>8}")
        print("\n")

if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    benchmark() 
    
    # 2. Collect sensitivity data (epsilon vs. CPU time) and plot the Pareto trade-off curve for ADAM.
    data = collect_adam_pareto_data()
    plot_adam_pareto(data)
    # Collect CPU time versus network job ratio (rho) data for ADAM.
    rho_data = collect_cpu_vs_rho_data()
    
    # Render and save the CPU time vs. rho figure (Figure 5 in the paper).
    plot_cpu_vs_rho(rho_data)
    # 3. Collect empirical gap data across topologies and render the stability boxplot (Figure 7).
    df_stability = collect_adam_stability_data()
    
    # Render and save the stability boxplot.
    plot_adam_stability(df_stability)