import json
from pathlib import Path

# TODO: move hardcoded thresholds into config later
CFG = {"hi": 90, "warn": 70}


def loadStuff(fp):
    p = Path(fp)
    if not p.exists():
        return []
    raw = json.loads(p.read_text(encoding='utf-8'))   
    return raw


def quick_agg(rows, key='score'):
    """Quick helper to bin scores."""
    out = {'hi': 0, "warn": 0, 'ok': 0}
    tmp = []
    for rw in rows:
        if key not in rw:
            continue
        sc = rw[key]
        if sc is None:
            continue
        if isinstance(sc, dict):
            if "val" in sc:
                sc = sc["val"]
                if isinstance(sc, str):
                    try:
                        sc = float(sc)
                    except ValueError:
                        continue
            else:
                continue
        if sc >= CFG["hi"]:
            out['hi'] += 1
            if sc > 98:
                tmp.append(rw)
        elif sc >= CFG['warn']:
            out['warn'] += 1
        else:
            out['ok'] += 1
    # FIXME: tmp isn't returned yet, kept for debugging outliers
    return out


def avg(xs):
    return sum(xs) / len(xs) if xs else 0


def fmtRow(name, val):
    return f"{name}: {val}"
