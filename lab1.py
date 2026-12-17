from collections import deque
from pathlib import Path
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = mj.MjModel.from_xml_string(
    (ROOT / 'arm.xml').read_text(encoding='utf-8-sig'))
DT = MODEL.opt.timestep
LIMIT = 0.03


def ik(x, z, a=0.4, b=0.3):
    c = (x*x + z*z - a*a - b*b) / (2*a*b)
    if abs(c) > 1:
        raise ValueError('Цель недостижима')
    q2 = np.arccos(c)
    q1 = np.arctan2(z, x) - np.arctan2(b*np.sin(q2), a+b*c)
    return np.array([q1, q2])


TARGET = ik(0.5, 0.3)


def simulate(period=2, delay=0, fault=False, protect=False,
             seed=9, seconds=10, control=True, offset=0):
    d = mj.MjData(MODEL)
    d.qpos[:] = TARGET
    mj.mj_forward(MODEL, d)
    gravity = d.qfrc_bias.copy()
    d.qpos[0] += offset
    rng = np.random.default_rng(seed)
    n = round(seconds / DT)
    noise = rng.normal(size=(n, 4))
    buffer = deque(maxlen=delay+1)
    window = deque(maxlen=20)
    estimate = d.qpos.copy()
    history = deque(maxlen=20)
    switch = None
    log = []
    for k in range(n):
        q = d.qpos.copy()
        sigma = 0.1 if fault and k >= 1000 else 0.02
        enc = q + sigma*noise[k, :2]
        speed = d.qvel + 0.005*noise[k, 2:]
        buffer.append((enc, speed))
        raw, vel = buffer[0]
        if k > delay:
            estimate += vel*DT
        if protect and switch is None:
            history.append((estimate.copy(), vel.copy()))
            window.append(raw.copy())
            if len(window) == 20 and np.var(window, axis=0).max() > 0.003:
                switch = k*DT
                estimate = history[0][0].copy()
                for _, v in list(history)[1:]:
                    estimate += v*DT
        if switch is None and k >= delay:
            estimate += 0.35*(raw-estimate)
        if control and k % period == 0:
            d.ctrl[:] = gravity + 200*(TARGET-estimate) - 7*vel
        log.append((k*DT, *q, enc[0], raw[0], *estimate))
        mj.mj_step(MODEL, d)
    log.append((n*DT, *d.qpos, np.nan, np.nan, *estimate))
    return np.array(log), switch


def metrics(log):
    error = np.abs(log[:, 1:3]-TARGET).max(axis=1)
    hits = np.flatnonzero(error > LIMIT)
    return (log[hits[0], 0] if hits.size else None,
            np.sqrt(np.mean(error**2)), error.max())


if __name__ == '__main__':
    from plots import experiments
    experiments(simulate, metrics, TARGET, LIMIT, ROOT)

