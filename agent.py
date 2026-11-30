import joblib
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

from common import BRAIN_FILE, CLASSES, FEATURES ,TEST_FILE, load


# Agent settings
CONFIDENT = 0.70        # "sure" means at least 70% confidence
BLOCK_AT = 3            # 3rd violation -> temporary block
BAN_AT = 5              # 5th violation -> permanent ban
BLOCK_LENGTH = 1000     # a temporary block lasts 1,000 connections
SEVERE = {"DoS", "Access Attacks", "Privilege Attacks"}
PER_ATTACKER = 20      # connections per attacker IP
QUIET = False          # True = hide admin ban notices

STOP = {"block", "drop", "ban"}   # actions that stop a connection

def load_brain(path=BRAIN_FILE):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run 'python train.py' first.")

    brain = joblib.load(path)

    if set(brain["pipeline"].classes_) != set(CLASSES):
        raise ValueError(f"Brain classes {list(brain['pipeline'].classes_)} "
                         f"do not match {CLASSES}")
    return brain


def traffic_stream(df, per_attacker=20, seed=42):
    """Give every connection a made up source IP, then shuffle into a stream."""

    rng = np.random.default_rng(seed)
    df = df.copy()
    df["src_ip"] = ""


    office = [f"192.168.{i // 256}.{i % 256}" for i in range(2000)] # office IP address pool
    is_normal = df["category"] == "Normal"
    df.loc[is_normal, "src_ip"] = rng.choice(office, size=is_normal.sum()) 

    n=0
    for _, rows in df[~is_normal].groupby("attack"):
        for start in range(0, len(rows), per_attacker):
            group = rows.index[start:start + per_attacker]
            df.loc[group, "src_ip"] = f"10.66.{n // 256}.{n % 256}"
            n += 1

    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def perceive(brain, stream):
    """Ask the brain about every connection: predicted class and confidence."""
    pipe = brain["pipeline"]
    proba = pipe.predict_proba(stream[FEATURES])  # 5 probabilities per connection

    stream = stream.copy()
    stream["pred"] = pipe.classes_[proba.argmax(axis=1)]  # most likely class
    stream["conf"] = proba.max(axis=1)                    # how likely (0 to 1)
    return stream



def decide(ip_memory, pred, conf, t):
    """Choose an action for one connection, using (and updating) this IP's memory.

    ip_memory: {"violations": 0, "blocked_until": 0, "banned": False}
    t: position of this connection in the stream (a clock)
    """
    # Already blocked or banned: drop it, don't use the brain's answer
    if ip_memory["banned"] or t < ip_memory["blocked_until"]:
        return "drop"

    # Normal and sure: let it through
    if pred == "Normal" and conf >= CONFIDENT:
        return "allow"

    # Anything else counts against this IP
    ip_memory["violations"] += 1
    v = ip_memory["violations"]

    if v >= BAN_AT:
        ip_memory["banned"] = True
        return "ban"
    if v >= BLOCK_AT or (pred in SEVERE and conf >= CONFIDENT):
        ip_memory["blocked_until"] = t + BLOCK_LENGTH
        return "block"
    return "watch"

