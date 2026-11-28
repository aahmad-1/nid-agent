import joblib
import numpy as np

from common import BRAIN_FILE, CLASSES



def load_brain(path=BRAIN_FILE):
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found. Run 'python train.py' first.")

    brain = joblib.load(path)

    if set(brain["pipeline"].classes_) != set(CLASSES):
        raise ValueError(f"Brain classes {list(brain['pipeline'].classes_)} "
                         f"do not match {CLASSES}")
    return brain


def traffic_stream(df, per_attacker=20, seed=42):
    """Give every connection a made-up source IP, then shuffle into a stream."""

    rng = np.random.default_rng(seed)
    df = df.copy()
    df["src_ip"] = ""


    office = [f"192.168.{i // 256}.{i % 256}" for i in range(2000)] # office IP address pool
    is_normal = df["category"] == "Normal"
    df.loc[is_normal, "src_ip"] = rng.choice(office, size=is_normal.sum()) 

    n=0
    for attack, rows in df[not is_normal].groupby("attack"):
        for start in range(0, len(rows), per_attacker):
            group = rows.index[start:start + per_attacker]
            df.loc[group, "src_ip"] = f"10.66.{n // 256}.{n % 256}"
            n += 1

    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


