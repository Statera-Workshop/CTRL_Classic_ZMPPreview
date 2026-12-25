"""nb_ctrl.py - Phase 5 control baselines (non-learning, CPU), first-pass check (S-run).

    python p5/nb_ctrl.py --model dwa      # dwa zmp_preview cbf
dwa          100 scenes 12 x 12 m with 10 disc obstacles, unicycle robot (radius 0.3 m, 1 m/s, 1.5 rad/s).
             Metric: goal reached without a collision within 60 s. Reference: the go-to-goal controller alone.
zmp_preview  20 random walks of 10 steps, cart-table model (centre of mass 0.8 m, 100 Hz).
             Metric: RMS error to the reference ZMP (m). Reference: the same servo controller without preview.
cbf          200 scenes, double-integrator robot with a PD go-to-goal controller among 6 disc obstacles.
             Metric: runs without a collision. Reference: the same PD controller without the filter.
"""
import numpy as np

from navkit import run_model

NOTES = {
    "dwa": "Dynamic Window Approach (Fox et al. 1997): own Python implementation, 9 x 21 velocity samples, 2 s "
           "circular-arc roll-out, admissible-velocity test; score = goal distance + 0.5 heading + 0.3 clearance + 0.1 "
           "speed (the paper scores heading, distance and speed only); no global plan and no recovery behaviour, so "
           "dead ends end as time-outs; not the Nav2 DWB plugin",
    "zmp_preview": "ZMP preview control (Kajita et al. 2003): LQ integral servo with 1.6 s preview, gains from the "
                   "discrete Riccati equation (scipy)",
    "cbf": "Control barrier function filter (Ames et al. 2017; exponential CBF of relative degree 2, Nguyen & "
           "Sreenath 2016): closest acceleration to the PD command under one linear constraint per obstacle, 2D QP "
           "solved exactly by enumerating active sets",
}


def scene(rng, size, k, rr, r_robot, gap):
    while True:
        s, g = rng.uniform(1, size - 1, (2, 2))
        if np.linalg.norm(s - g) > 0.6 * size:
            break
    obs = []
    for _ in range(1000):
        c, r = rng.uniform(0.5, size - 0.5, 2), rng.uniform(*rr)
        if min(np.linalg.norm(c - s), np.linalg.norm(c - g)) > r + r_robot + 0.5 and \
                all(np.linalg.norm(c - o[:2]) > r + o[2] + 2 * r_robot + gap for o in obs):
            obs.append(np.array([*c, r]))
            if len(obs) == k:
                break
    return s, g, np.array(obs)


def m_dwa(rng, run):
    N, dt, R = 100, 0.1, 0.3
    vmax, wmax, av, aw, Th = 1.0, 1.5, 1.5, 4.0, 2.0
    ts = np.arange(1, int(Th / dt) + 1) * dt

    def drive(s, g, obs, th, how):
        x, v, w = np.array([*s, th]), 0.0, 0.0
        for k in range(600):
            if np.linalg.norm(x[:2] - g) < 0.3:
                return "reached", k * dt
            if (np.linalg.norm(obs[:, :2] - x[:2], axis=1) < obs[:, 2] + R).any():
                return "collision", k * dt
            if how == "goal":
                e = np.arctan2(g[1] - x[1], g[0] - x[0]) - x[2]
                e = np.arctan2(np.sin(e), np.cos(e))
                tv, tw = vmax * max(0, np.cos(e)), np.clip(2 * e, -wmax, wmax)
                v, w = np.clip(tv, v - av * dt, v + av * dt), np.clip(tw, w - aw * dt, w + aw * dt)
            else:
                V, W = np.meshgrid(np.linspace(max(0, v - av * dt), min(vmax, v + av * dt), 9),
                                   np.linspace(max(-wmax, w - aw * dt), min(wmax, w + aw * dt), 21), indexing="ij")
                V, W = V.ravel(), W.ravel()
                Wz = np.where(np.abs(W) < 1e-6, 1e-6, W)
                a = x[2] + Wz[:, None] * ts
                X = x[0] + (V / Wz)[:, None] * (np.sin(a) - np.sin(x[2]))
                Y = x[1] - (V / Wz)[:, None] * (np.cos(a) - np.cos(x[2]))
                d = np.sqrt((X[..., None] - obs[:, 0]) ** 2 + (Y[..., None] - obs[:, 1]) ** 2) - obs[:, 2] - R
                dm = d.min(2)
                now = (np.linalg.norm(obs[:, :2] - x[:2], axis=1) - obs[:, 2] - R).min()
                near = dm < min(0.05, 0.9 * now)                                 # inside the margin: may still leave it
                hit = np.where(near.any(1), near.argmax(1), len(ts))
                free_len = V * hit * dt                                         # arc length before contact
                adm = (V <= np.sqrt(2 * av * np.maximum(free_len, 0))) | (hit == len(ts))
                h = 9                                                            # heading error after 1 s
                e = np.arctan2(g[1] - Y[:, h], g[0] - X[:, h]) - a[:, h]
                head = 1 - np.abs(np.arctan2(np.sin(e), np.cos(e))) / np.pi
                goal = np.sqrt((X - g[0]) ** 2 + (Y - g[1]) ** 2)
                goal[np.arange(len(ts)) >= hit[:, None]] = np.linalg.norm(x[:2] - g)   # only up to the contact
                goal = goal.min(1)
                score = -goal + 0.5 * head + 0.3 * np.minimum(dm.min(1), 0.5) + 0.1 * V
                score[~adm] = -np.inf
                if np.isfinite(score).any():
                    j = int(np.argmax(score))
                    v, w = V[j], W[j]
                else:                                                            # brake
                    v, w = max(0.0, v - av * dt), 0.0
            x = x + dt * np.array([v * np.cos(x[2] + w * dt / 2), v * np.sin(x[2] + w * dt / 2), w])
        return "timeout", 60.0

    from collections import Counter
    C = {"dwa": Counter(), "goal": Counter()}
    T = []
    for i in range(N):
        s, g, obs = scene(rng, 12.0, 10, (0.3, 0.8), R, 0.3)
        th = rng.uniform(-np.pi, np.pi)
        for how in C:
            o, t = drive(s, g, obs, th, how)
            C[how][o] += 1
            if how == "dwa" and o == "reached":
                T.append(t)
        run.log(i, success=C["dwa"]["reached"] / (i + 1))
    v, r = C["dwa"]["reached"] / N, C["goal"]["reached"] / N
    return dict(ok=v > r, value=v, ref=r, metric="collision-free goal rate",
                reason="above go-to-goal without avoidance" if v > r else "not above go-to-goal without avoidance",
                notes=f"{N} scenes, DWA {dict(C['dwa'])}, go-to-goal {dict(C['goal'])}, mean time {np.mean(T):.1f} s")


def m_zmp(rng, run):
    from scipy.linalg import solve_discrete_are
    dt, zc, G = 0.01, 0.8, 9.81
    A = np.array([[1, dt, dt ** 2 / 2], [0, 1, dt], [0, 0, 1]])
    B = np.array([[dt ** 3 / 6], [dt ** 2 / 2], [dt]])
    C = np.array([[1, 0, -zc / G]])
    Bt = np.r_[C @ B, B]
    It = np.array([[1.0], [0], [0], [0]])
    Ft = np.r_[C @ A, A]
    At = np.c_[It, Ft]
    Q, Rr, Np = np.diag([1.0, 0, 0, 0]), np.array([[1e-6]]), 160
    P = solve_discrete_are(At, Bt, Q, Rr)
    K = np.linalg.inv(Rr + Bt.T @ P @ Bt)
    Gi, Gx = float((K @ Bt.T @ P @ It)[0, 0]), K @ Bt.T @ P @ Ft
    Ac = At - Bt @ K @ Bt.T @ P @ At
    X, Gd = -Ac.T @ P @ It, np.zeros(Np)
    Gd[0] = -Gi
    for k in range(1, Np):
        Gd[k] = float((K @ Bt.T @ X)[0, 0])
        X = Ac.T @ X

    def track(ref, preview):
        n = len(ref) - Np
        x, e, out, com = np.array([[ref[0]], [0.0], [0.0]]), 0.0, np.empty(n), np.empty(n)
        for k in range(n):
            y = float((C @ x)[0, 0])
            e += y - ref[k]
            u = -Gi * e - float((Gx @ x)[0, 0]) - (float(Gd @ ref[k + 1:k + 1 + Np]) if preview else Gd.sum() * ref[k])
            x = A @ x + B * u
            out[k], com[k] = y, x[0, 0]
        return out, com

    E = {True: [], False: []}
    worst, dev = 0.0, []
    for i in range(20):
        lx, ly = rng.uniform(0.2, 0.35, 10), rng.uniform(0.08, 0.12)
        fx = np.r_[0, 0, np.cumsum(lx), np.sum(lx)]
        fy = np.r_[0, ly * (-1.0) ** np.arange(11), 0]
        for f in (fx, fy):
            ref = np.r_[np.repeat(f, 80), np.full(Np + 200, f[-1])]
            for pv in E:
                z, com = track(ref, pv)
                er = z - ref[:len(z)]
                E[pv].append(np.sqrt(np.mean(er ** 2)))
                if pv:
                    worst = max(worst, float(np.abs(er).max()))
                    dev.append(abs(com[-1] - f[-1]))
        run.log(i, zmp_rms=float(np.mean(E[True][-2:])))
    v, r = float(np.mean(E[True])), float(np.mean(E[False]))
    ok = v < r and max(dev) < 0.02
    return dict(ok=ok, value=v, ref=r, metric="ZMP RMS error m (lower is better)",
                reason="below the servo without preview, final centre of mass on the last foot" if ok else
                "not below the servo without preview, or the centre of mass does not settle",
                notes=f"20 walks x 2 axes, largest ZMP error {worst:.3f} m, largest final centre-of-mass error "
                      f"{max(dev):.4f} m")


def project(u, A, b):
    """argmin |z - u|^2 s.t. A z >= b in 2D, exact. Returns (z, feasible)."""
    if (A @ u >= b - 1e-9).all():
        return u, True
    n2 = (A ** 2).sum(1)
    c = [u + A[i] * (b[i] - A[i] @ u) / n2[i] for i in range(len(A)) if A[i] @ u < b[i]]
    for i in range(len(A)):
        for j in range(i):
            D = A[i, 0] * A[j, 1] - A[i, 1] * A[j, 0]
            if abs(D) > 1e-9:
                c.append(np.array([b[i] * A[j, 1] - A[i, 1] * b[j], A[i, 0] * b[j] - b[i] * A[j, 0]]) / D)
    c = np.array(c)
    viol = (b[None] - c @ A.T).max(1)
    f = viol <= 1e-7
    if f.any():
        return c[f][((c[f] - u) ** 2).sum(1).argmin()], True
    return c[viol.argmin()], False


def m_cbf(rng, run):
    N, dt, R, k1, k2 = 200, 0.02, 0.3, 4.0, 4.0                                  # h'' + k2 h' + k1 h >= 0
    safe, goal, hmin, infeas = {"cbf": 0, "pd": 0}, {"cbf": 0, "pd": 0}, [], 0
    inter = []
    for i in range(N):
        s, g, obs = scene(rng, 8.0, 6, (0.4, 0.9), R, 0.3)
        r2 = (obs[:, 2] + R + 0.02) ** 2
        for how in safe:
            p, v, hm, nact = s.copy(), np.zeros(2), np.inf, 0
            for k in range(1500):
                u = np.clip(1.0 * (g - p), -1.5, 1.5) - 1.8 * v
                if how == "cbf":
                    d = p - obs[:, :2]
                    h = (d ** 2).sum(1) - r2
                    z, f = project(u, 2 * d, -(2 * v @ v + k2 * 2 * d @ v + k1 * h))
                    infeas += not f
                    nact += np.linalg.norm(z - u) > 1e-6
                    u = z
                p = p + v * dt + 0.5 * u * dt ** 2
                v = v + u * dt
                hm = min(hm, float((np.linalg.norm(p - obs[:, :2], axis=1) - obs[:, 2] - R).min()))
                if np.linalg.norm(p - g) < 0.1 and np.linalg.norm(v) < 0.1:
                    goal[how] += 1
                    break
            safe[how] += hm >= 0
            if how == "cbf":
                hmin.append(hm)
                inter.append(nact / (k + 1))
        run.log(i, safe=safe["cbf"] / (i + 1), min_clearance=hmin[-1])
    v, r = safe["cbf"] / N, safe["pd"] / N
    return dict(ok=v > r, value=v, ref=r, metric="collision-free rate",
                reason="above the unfiltered controller" if v > r else "not above the unfiltered controller",
                notes=f"{N} scenes, goal reached {goal['cbf'] / N:.2f} with the filter and {goal['pd'] / N:.2f} "
                      f"without it (counting runs with collisions), smallest clearance {min(hmin):.3f} m, filter active "
                      f"{np.mean(inter):.2f} of the time, {infeas} infeasible steps")


if __name__ == "__main__":
    run_model({"dwa": m_dwa, "zmp_preview": m_zmp, "cbf": m_cbf}, NOTES, "nbc", "NAV_N")
