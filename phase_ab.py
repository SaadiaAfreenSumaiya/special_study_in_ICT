"""Phase A (ZKP) and Phase B (OT) stand-alone experiments. Writes tables and figures into results/."""
import json, os, random, time
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from zkfl.zkp import prove, verify, proof_size_bytes
from zkfl.ot import OTSender, OTReceiver, run_ot
from zkfl.ecgroup import G, mul, add, ser, N, commit, rand_scalar

os.makedirs("results", exist_ok=True)
rnd = random.Random(0)
BITS, TRIALS, M = 9, 10, 24

# ------------------------------------------------------------------ Phase A: valid vs forged proofs
def vec(lim=200):
    return [rnd.randint(-lim, lim) for _ in range(M)]

rows = []
def trial(kind):
    u = vec()
    B = sum(x * x for x in u) + 50
    ctx = b"c-r"
    if kind == "valid":
        p, _ = prove(u, B, ctx, BITS)
    elif kind == "norm too large (coords in range)":
        Bs = sum(x * x for x in u) // 2
        p, _ = prove(u, Bs, ctx, BITS, cheat=True); B = Bs
    elif kind == "one coordinate out of range":
        u[rnd.randrange(M)] = rnd.choice([-1, 1]) * rnd.randint(300, 2000)
        B = sum(x * x for x in u) + 50
        p, _ = prove(u, B, ctx, BITS, cheat=True)
    elif kind == "boosted x10 update":
        u = [10 * x for x in u]
        Bs = B
        p, _ = prove(u, Bs, ctx, BITS, cheat=True)
    elif kind == "tampered commitment":
        p, _ = prove(u, B, ctx, BITS); p["C"][rnd.randrange(M)] = ser(commit(rnd.randint(1, 99), rand_scalar()))
    elif kind == "tampered response":
        p, _ = prove(u, B, ctx, BITS); p["zu"][rnd.randrange(M)] += 1
    elif kind == "replayed proof (other client/round)":
        p, _ = prove(u, B, b"other-client", BITS)
    elif kind == "proof reused with tighter bound":
        p, _ = prove(u, B, ctx, BITS); B = B - 51
    return verify(p, B, ctx, BITS)

kinds = ["valid", "norm too large (coords in range)", "one coordinate out of range", "boosted x10 update",
         "tampered commitment", "tampered response", "replayed proof (other client/round)", "proof reused with tighter bound"]
for k in kinds:
    res = [trial(k) for _ in range(TRIALS)]
    acc = sum(r[0] for r in res)
    rows.append({"proof submitted": k, "trials": TRIALS, "accepted": acc, "rejected": TRIALS - acc,
                 "rejection rate": (TRIALS - acc) / TRIALS, "reject reasons": dict(Counter(r[1] for r in res if not r[0]))})
zkp_forge = pd.DataFrame(rows)
zkp_forge.to_csv("results/zkp_valid_vs_forged.csv", index=False)
print(zkp_forge.to_string(index=False))

# ------------------------------------------------------------------ Phase A: cost vs vector length
rows = []
for m in [16, 32, 64, 128, 256, 512, 650]:
    u = [rnd.randint(-200, 200) for _ in range(m)]
    B = sum(x * x for x in u) + 50
    t = time.time(); p, _ = prove(u, B, b"x", BITS); tp = time.time() - t
    t = time.time(); ok, _ = verify(p, B, b"x", BITS); tv = time.time() - t
    assert ok
    rows.append({"coordinates": m, "prove_s": tp, "verify_s": tv, "proof_KB": proof_size_bytes(p) / 1024})
zkp_cost = pd.DataFrame(rows)
zkp_cost.to_csv("results/zkp_cost_vs_size.csv", index=False)
print(zkp_cost.round(3).to_string(index=False))

# ------------------------------------------------------------------ Phase B: OT correctness and privacy
import os as _os
items = [_os.urandom(260) for _ in range(10)]
correct = sum(run_ot(items, c)[0] == items[c] for c in range(10) for _ in range(10))

blocked, attempts = 0, 0                       # sender privacy: can the receiver open any unchosen item?
for _ in range(20):
    c = rnd.randrange(10)
    s = OTSender(items); r = OTReceiver(c, 10)
    cts = s.respond(r.second_message(s.first_message()))
    assert r.retrieve(cts) == items[c]
    for i in range(10):
        if i != c:
            attempts += 1
            try:
                r.try_decrypt(cts, i)
            except ValueError:
                blocked += 1

consistent, total = 0, 0                       # receiver privacy: every choice explains the sender's view
for _ in range(20):
    c = rnd.randrange(10)
    s = OTSender(items); r = OTReceiver(c, 10)
    Bb = r.second_message(s.first_message())
    for alt in range(10):
        b_alt = (r.b + (c - alt) * s.a) % N
        total += 1
        consistent += ser(add(mul(G, b_alt), mul(s.A, alt))) == Bb

def bucket_counts(c, n=3000):
    cnt = Counter()
    for _ in range(n):
        s = OTSender(items)
        cnt[OTReceiver(c, 10).second_message(s.first_message())[1] >> 5] += 1
    return [cnt[i] for i in range(8)]
c0, c9 = bucket_counts(0), bucket_counts(9)
exp = 3000 / 8
chi0 = sum((x - exp) ** 2 / exp for x in c0); chi9 = sum((x - exp) ** 2 / exp for x in c9)
ot_priv = pd.DataFrame([
    {"property": "correctness (retrieved item equals chosen item)", "result": f"{correct}/100 OK"},
    {"property": "sender privacy (unchosen items cannot be opened)", "result": f"{blocked}/{attempts} decryptions failed"},
    {"property": "receiver privacy (any choice explains the sender view)", "result": f"{consistent}/{total} alternative choices consistent"},
    {"property": "receiver message uniformity, choice 0 (chi2, 7 dof, limit 24.3)", "result": f"{chi0:.1f}"},
    {"property": "receiver message uniformity, choice 9 (chi2, 7 dof, limit 24.3)", "result": f"{chi9:.1f}"},
])
ot_priv.to_csv("results/ot_privacy_checks.csv", index=False)
print(ot_priv.to_string(index=False))

# ------------------------------------------------------------------ Phase B: OT overhead vs N
rows = []
for n in [2, 4, 8, 16, 32, 64]:
    its = [_os.urandom(260) for _ in range(n)]
    reps = 100
    t = time.time()
    for _ in range(reps):
        _, wire = run_ot(its, rnd.randrange(n))
    rows.append({"N": n, "ms_per_transfer": (time.time() - t) / reps * 1e3, "bytes_per_transfer": wire,
                 "item_bytes": 260, "overhead_factor": wire / 260})
ot_cost = pd.DataFrame(rows)
ot_cost.to_csv("results/ot_cost_vs_N.csv", index=False)
print(ot_cost.round(3).to_string(index=False))

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(zkp_cost.coordinates, zkp_cost.prove_s, "o-", label="prove (client)")
ax[0].plot(zkp_cost.coordinates, zkp_cost.verify_s, "s-", label="verify (server)")
ax[0].set_xlabel("update length (coordinates)"); ax[0].set_ylabel("seconds"); ax[0].set_title("ZKP time"); ax[0].legend()
ax[1].plot(zkp_cost.coordinates, zkp_cost.proof_KB, "o-", color="tab:green")
ax[1].set_xlabel("update length (coordinates)"); ax[1].set_ylabel("KB"); ax[1].set_title("ZKP proof size")
ax[2].plot(ot_cost.N, ot_cost.ms_per_transfer, "o-", color="tab:red")
ax[2].set_xlabel("N items"); ax[2].set_ylabel("ms per 1-of-N transfer"); ax[2].set_title("OT time (260 B items)")
plt.tight_layout(); plt.savefig("results/01_zkp_ot_overhead.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(range(len(zkp_forge)), zkp_forge["rejection rate"], color=["#5cb85c"] + ["#d9534f"] * (len(zkp_forge) - 1))
ax.set_xticks(range(len(zkp_forge))); ax.set_xticklabels([k.replace(" (", "\n(") for k in zkp_forge["proof submitted"]], rotation=60, ha="right", fontsize=7)
ax.set_ylabel("rejection rate"); ax.set_title("Valid proofs vs forged proofs (green is a valid proof, so 0 is correct)")
plt.tight_layout(); plt.savefig("results/02_zkp_forgery_rejection.png", dpi=150)
