"""Collect results/runs/*.json into tables and figures."""
import glob, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ARMS = ["plain", "zkp", "select", "zkp_ot"]
NAMES = {"plain": "Plain FedAvg", "zkp": "FedAvg + ZKP", "select": "Select, no crypto (ablation)", "zkp_ot": "FedAvg + ZKP + OT"}
runs = {}
for f in glob.glob("results/runs/*__s0.json"):
    r = json.load(open(f)); runs[(r["arm"], r["scenario"])] = r

# ---------------------------------------------------------------- headline table: clean run, all metrics and overheads
rows = []
for a in ARMS:
    r = runs[(a, "clean")]; f, l = r["final"], r["log"]
    cr = l["client_rounds"]; P = r["n_params"]; m = r["cfg"]["m_sel"]
    down = {"plain": P * 4, "zkp": P * 4, "select": m * 260, "zkp_ot": l["ot_bytes"] / cr}[a]
    up = P * 4 if a in ("plain", "select") else (l["proof_bytes"] + l["payload_bytes"]) / cr
    rows.append({
        "method": NAMES[a], "accuracy": f["accuracy"],
        "precision_macro": f["precision_macro"], "precision_weighted": f["precision_weighted"],
        "recall_macro": f["recall_macro"], "recall_weighted": f["recall_weighted"],
        "f1_macro": f["f1_macro"], "f1_weighted": f["f1_weighted"],
        "prove_ms_per_client_round": l["prove_s"] / cr * 1e3,
        "verify_ms_per_client_round": l["verify_s"] / cr * 1e3,
        "secagg_ms_per_client_round": (l["mask_s"] + l["agg_s"]) / cr * 1e3,
        "ot_ms_per_client_round": l["ot_s"] / cr * 1e3,
        "proof_KB_per_client_round": l["proof_bytes"] / cr / 1024,
        "uplink_KB_per_client_round": up / 1024, "downlink_KB_per_client_round": down / 1024,
        "wall_s_total": r["wall_s"],
    })
main = pd.DataFrame(rows)
main.to_csv("results/metrics_table_clean.csv", index=False)
print(main.round(4).T.to_string())

# ---------------------------------------------------------------- attack table
rows = []
for (a, s), r in sorted(runs.items(), key=lambda kv: (ARMS.index(kv[0][0]) if kv[0][0] in ARMS else 9, kv[0][1])):
    f, l = r["final"], r["log"]
    mal, hon = l["mal_sub"], l["hon_sub"]
    rows.append({"method": NAMES[a], "scenario": s, "accuracy": f["accuracy"], "f1_macro": f["f1_macro"], "f1_weighted": f["f1_weighted"],
                 "malicious_submitted": mal, "malicious_rejected": l["mal_rej"],
                 "malicious_rejection_rate": (l["mal_rej"] / mal) if mal else None,
                 "honest_submitted": hon, "honest_rejected": l["hon_rej"],
                 "honest_false_rejection_rate": (l["hon_rej"] / hon) if hon else None,
                 "rounds_dropped": l["rounds_dropped"]})
att = pd.DataFrame(rows)
att.to_csv("results/attack_table.csv", index=False)
print(att.round(4).to_string(index=False))

# ---------------------------------------------------------------- figures
colors = {"plain": "#4c78a8", "zkp": "#f58518", "select": "#9ecae9", "zkp_ot": "#54a24b"}
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), sharey=True)
titles = {"clean": "No attacker", "scale": "1 of 5 clients boosts a flipped update (x10)", "bounded": "1 of 5 clients flips its update at the norm bound"}
for ax, sc in zip(axes, ["clean", "scale", "bounded"]):
    for a in ARMS:
        h = pd.DataFrame(runs[(a, sc)]["history"])
        ax.plot(h["round"], h["accuracy"], marker="o", ms=3, label=NAMES[a], color=colors[a],
                ls="--" if a == "select" else "-", lw=2 if a != "select" else 1.5)
    ax.set_title(titles[sc], fontsize=10); ax.set_xlabel("communication round")
axes[0].set_ylabel("test accuracy"); axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig("results/03_accuracy_vs_round.png", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
parts = [("prove_ms_per_client_round", "ZKP prove (client)"), ("verify_ms_per_client_round", "ZKP verify (server)"),
         ("secagg_ms_per_client_round", "secure aggregation"), ("ot_ms_per_client_round", "oblivious transfer")]
bottom = [0] * len(main)
for key, lab in parts:
    axes[0].bar(main["method"], main[key], bottom=bottom, label=lab)
    bottom = [b + v for b, v in zip(bottom, main[key])]
axes[0].set_ylabel("ms per client per round"); axes[0].set_title("Computation overhead added by the protocol")
axes[0].tick_params(axis="x", rotation=20, labelsize=8); axes[0].legend(fontsize=8)
w = 0.38; x = range(len(main))
axes[1].bar([i - w / 2 for i in x], main["uplink_KB_per_client_round"], w, label="uplink (client to server)")
axes[1].bar([i + w / 2 for i in x], main["downlink_KB_per_client_round"], w, label="downlink (server to client)")
axes[1].set_xticks(list(x)); axes[1].set_xticklabels(main["method"], rotation=20, fontsize=8)
axes[1].set_yscale("log"); axes[1].set_ylabel("KB per client per round (log)"); axes[1].set_title("Communication overhead"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig("results/04_overhead_breakdown.png", dpi=150)

sel = att[att["method"].isin([NAMES["zkp"], NAMES["zkp_ot"]]) & att["malicious_submitted"].gt(0)]
fig, ax = plt.subplots(figsize=(7, 3.8))
lab = [f"{m.replace('FedAvg + ','')}\n{s}" for m, s in zip(sel["method"], sel["scenario"])]
ax.bar(lab, sel["malicious_rejection_rate"], color=["#d9534f" if v > 0 else "#999999" for v in sel["malicious_rejection_rate"]])
ax.set_ylim(0, 1.05); ax.set_ylabel("malicious updates rejected"); ax.set_title("Malicious update rejection rate")
plt.xticks(fontsize=8); plt.tight_layout(); plt.savefig("results/05_rejection_rate.png", dpi=150)
