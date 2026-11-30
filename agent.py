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
QUIET = True          # True = hide admin ban notices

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



def run_agent(stream, quiet=False):
    """The agent loop: for each connection, decide with the IP's memory, act, and log it."""
    memory = {}   # src_ip -> that IP's memory
    log = []      # one entry per connection

    for t, row in enumerate(stream.itertuples(index=False)):
        # First time we see this IP: give it a fresh, empty memory
        if row.src_ip not in memory:
            memory[row.src_ip] = {"violations": 0, "blocked_until": 0, "banned": False}

        # Decide (perceive was done earlier: row.pred and row.conf)
        action = decide(memory[row.src_ip], row.pred, row.conf, t)

        # Act: a ban also notifies the admin
        if action == "ban" and not quiet:
            print(f"ADMIN NOTICE: {row.src_ip} permanently banned (connection {t})")

        # Log everything, including the true label, for grading later
        log.append({"t": t, "src_ip": row.src_ip, "attack": row.attack,
                    "category": row.category, "pred": row.pred,
                    "conf": row.conf, "action": action})

    return pd.DataFrame(log), memory


def evaluate(log, memory):
    """Grade the agent against the true labels & compare it with the brain alone."""
    log = log.copy()
    log["brain_stop"] = log["pred"] != "Normal"     # brain alone: stops anything it calls an attack
    log["agent_stop"] = log["action"].isin(STOP)    # agent: stops if block / drop / ban
    is_attack = log["category"] != "Normal"         # the true answer

    # Share of attacks stopped, per attack category (for Figure 2b)
    per_type = log[is_attack].groupby("category")[["brain_stop", "agent_stop"]].mean()

    office = [ip for ip in memory if ip.startswith("192.168.")]
    attackers = [ip for ip in memory if ip.startswith("10.66.")]

    summary = {
        "attacks stopped, brain alone": log.loc[is_attack, "brain_stop"].mean(),
        "attacks stopped, agent": log.loc[is_attack, "agent_stop"].mean(),
        "normal wrongly stopped, brain alone": log.loc[~is_attack, "brain_stop"].mean(),
        "normal wrongly stopped, agent": log.loc[~is_attack, "agent_stop"].mean(),
        "office IPs ever blocked": sum(memory[ip]["blocked_until"] > 0 for ip in office),
        "office IPs banned": sum(memory[ip]["banned"] for ip in office),
        "attacker IPs banned": sum(memory[ip]["banned"] for ip in attackers),
    }
    return summary, per_type


def plot_stopped(per_type, path="outputs/agent_vs_brain_per_type.png"):
    """Figure 1 : share of attacks stopped per category, brain alone vs agent."""
    os.makedirs("outputs", exist_ok=True)       # create outputs/ if missing
    per_type = per_type.reindex(CLASSES[1:])    # bars in order: DoS, Probe, Access, Privilege

    ax = (per_type * 100).plot.bar(color=["#257de0", "#f47230"], width=0.7,
                                   edgecolor="white", linewidth=2, figsize=(7, 4.5), rot=0)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.0f%%", fontsize=10)   # e.g. "68%" on top of each bar

    ax.legend(["Brain alone", "Agent (brain + memory + rules)"], frameon=False)
    ax.set_ylabel("Attacks stopped (%)")
    ax.set_xlabel("")
    ax.set_ylim(0, 110)
    ax.set_title("Attacks stopped per category on KDDTest+")
    ax.spines[["top", "right"]].set_visible(False)       

    plt.tight_layout()
    plt.savefig(path, dpi=200)   
    plt.close()


def main():
    brain = load_brain()
    print(f"Brain: {brain['model_name']}")

    stream = traffic_stream(load(TEST_FILE), per_attacker=PER_ATTACKER)
    stream = perceive(brain, stream)
    log, memory = run_agent(stream, quiet=QUIET)
    summary, per_type = evaluate(log, memory)

    print("\nResults")
    for name, value in summary.items():
        if isinstance(value, float):
            print(f"  {name}: {value:.1%}")   # 0.684 -> 68.4%
        else:
            print(f"  {name}: {value}")       # counts stay as numbers
    print()
    print(per_type.round(2))

    os.makedirs("logs", exist_ok=True)
    log.to_csv("logs/decisions.csv", index=False)
    plot_stopped(per_type)
    print("\nSaved logs/decisions.csv and outputs/agent_vs_brain_per_type.png")


if __name__ == "__main__":
    main()
