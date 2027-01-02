# Zero-Knowledge Proofs and Oblivious Transfer in Federated Learning

A federated learning prototype where clients prove that their model update is small without revealing it (zero-knowledge proof), and fetch the model slices they want to train without the server learning which ones (oblivious transfer). Everything cryptographic is implemented from scratch on top of the secp256k1 curve (via `coincurve` for the group arithmetic only). This is teaching code and has not been audited.

## Setup

- Data: scikit-learn Digits (1797 images, 8x8 pixels, 10 classes), split 75/25 into train and a held-out global test set.
- Model: one-vs-rest logistic regression, a 10 x 65 weight matrix (650 parameters). Each class is its own row, so a row can be trained and shipped alone. That is what makes class "slices" possible.
- Federation: 5 clients, Dirichlet(alpha = 1.0) non-IID split, 10 rounds, 3 local epochs, uniform averaging.
- Quantisation: updates are clipped to L2 norm 3.0 and turned into integers with scale 128, each coordinate fits in 9 signed bits. The public bound is B = (3.0 x 128)^2.

I used a small model on purpose. A zero-knowledge proof costs a few milliseconds per coordinate, so a 26k-parameter CNN like Assignment 2 would take minutes per client per round on a CPU.

## Protocol design

Four arms are compared.

| Arm | What happens |
|---|---|
| Plain FedAvg | Clients send float updates in the clear. The server averages them. |
| FedAvg + ZKP | Clients send commitments and a norm-bound proof. The server verifies every proof, and only accepted clients join a pairwise-masked secure aggregation. The server sees the sum and nothing else. |
| Select, no crypto | Ablation. Each client trains only 5 of the 10 class rows (chosen at random, weighted by its local class counts) and the server aggregates per row. No privacy. |
| FedAvg + ZKP + OT | Same selection as the ablation, but the 5 rows are fetched with 1-out-of-10 OT, so the server never learns which classes a client picked. Updates go through ZKP and secure aggregation. |

The ablation exists to separate two effects. Training only some rows changes learning a little, and the crypto should not change it any further. The results confirm this: the ablation and the ZKP + OT arm have identical final scores.

### Phase A: the zero-knowledge proof (`zkfl/zkp.py`)

The client holds an integer vector u (its quantised update) and publishes Pedersen commitments C_i = u_i G + r_i H, where H is a second generator derived by hashing so nobody knows log_G(H). It proves three things, made non-interactive with Fiat-Shamir:

1. Square proof. For each coordinate it commits D_i = u_i^2 G + t_i H and proves, with a two-equation sigma protocol, that D_i really is the square of the value inside C_i. Summing the D_i homomorphically gives a commitment to s = sum of u_i^2.
2. Norm bound. It proves B - s lies in [0, 2^L) with a bit decomposition. Every bit commitment gets a Cramer-Damgard-Schoenmakers OR proof (the committed value is 0 or 1), and a Schnorr proof links the recomposed bits to the commitment of B - s. This shows s <= B.
3. Per-coordinate range. Each u_i is also range-proved to 9 bits. This is needed for soundness: without it a cheater could pick huge field elements whose squares wrap around modulo the group order and look small.

The proof is bound to a context string (client id and round), so a valid proof cannot be replayed by another client or in another round. For the selection arms the client also commits to a one-hot vector of its chosen slices, proves each entry is a bit, and reveals the sum of the randomness so the server can check that exactly 5 slices were chosen without learning which.

### Phase B: oblivious transfer (`zkfl/ot.py`)

1-out-of-N OT in the style of Chou and Orlandi. The sender sends A = aG. The receiver with choice c replies B = bG + cA. The sender derives a key per item from a(B - iA) and encrypts item i with it (hash-based stream cipher plus an HMAC tag). Only the receiver can compute the key for item c, since a(B - cA) = bA. Per-item keys also bind A, B and the index.

Two properties are checked in `tests/test_ot.py` and `phase_ab.py`:
- Receiver privacy: B is uniformly distributed whatever c is. Concretely, for every alternative choice c' there is a b' = b + (c - c')a that produces exactly the same B, so the sender's view is explained equally well by any choice. I check this algebraically and also with a chi-square test on the message bytes.
- Sender privacy: the receiver cannot open any other item, because the other keys need a Diffie-Hellman value it cannot compute. In the experiments every attempt to decrypt an unchosen item failed the authentication tag.

### Secure aggregation tied to the proofs (`zkfl/secagg.py`)

The server must not see individual updates, but it also must not accept an update that differs from what was proven. Each pair of clients derives a shared secret by ECDH, and client k adds or subtracts a PRG expansion of it, so the masks cancel in the sum. A client masks both its integer vector u and the commitment randomness r. The server sums the masked values to get (U, R) and checks that the product of all commitments equals U G + R H for every coordinate. Two phases are used so that the masks cancel: phase 1 is commit, prove, verify, and fixes the accepted set. Phase 2 is the masked opening among accepted clients only.

## Security assumptions and threat model

- Discrete log is hard on secp256k1. Pedersen commitments are binding under this assumption and perfectly hiding. The proofs are sound under it, in the random oracle model for Fiat-Shamir. The sigma protocols are honest-verifier zero-knowledge, which Fiat-Shamir turns into non-interactive zero-knowledge in the random oracle model.
- OT is secure against a semi-honest sender and receiver as tested here. The Chou-Orlandi construction is analysed against malicious receivers under CDH, I did not re-prove that.
- Malicious clients may submit anything. The server is assumed to follow the protocol (semi-honest). Only the updates of at least two accepted clients are aggregated, because with one client the sum would reveal its update.
- A malicious server that wants to learn a client's update from the masked payload learns nothing as long as the other clients in the accepted set are honest and do not collude with it.

## What ZKP does not stop

- Bounded poisoning. An attacker who keeps the flipped update exactly at the norm bound passes the proof. The results below show how much damage that still does.
- Denial of service. If an accepted client sends an opening that does not match its proven commitments, the aggregate check fails and the round is dropped. The server cannot tell which client cheated because the payloads are masked. This is a known limitation of this design.
- The proof only bounds the norm. It says nothing about whether the update is useful, and it cannot tell whether the client trained on real data.
- In the OT arm, a malicious client could put non-zero values in rows it did not select. The norm bound limits the effect, but the proof does not enforce that unselected rows are zero.
- Resilience to dropouts after phase 1 is not handled.
- Pixel standardisation uses a fixed constant (divide by 16), so no statistics are shared.

## Results

All numbers are from one seed (0), 10 rounds, 5 clients, and a test set of 450 images, so differences of a few tenths of a percent are within noise. Tables are in `results/` as CSV.

### Phase A: valid vs forged proofs (`results/zkp_valid_vs_forged.csv`)

Ten trials each, vectors of 24 coordinates.

| Proof submitted | Accepted | Rejection rate | Failing check |
|---|---|---|---|
| Valid proof | 10 / 10 | 0.0 | none |
| Norm too large, coordinates in range | 0 / 10 | 1.0 | norm bound |
| One coordinate out of range | 0 / 10 | 1.0 | range |
| Update boosted x10 | 0 / 10 | 1.0 | range |
| Tampered commitment | 0 / 10 | 1.0 | square proof |
| Tampered response | 0 / 10 | 1.0 | square proof |
| Proof replayed for another client or round | 0 / 10 | 1.0 | square proof |
| Proof reused with a tighter bound | 0 / 10 | 1.0 | square proof |

Cost grows linearly with the number of coordinates (`results/zkp_cost_vs_size.csv`). For the 650-coordinate update used in the federated runs: proving takes 1.27 s, verifying takes 1.43 s, and the proof is 1.3 MB.

### Phase B: OT checks and cost (`results/ot_privacy_checks.csv`, `results/ot_cost_vs_N.csv`)

| Check | Result |
|---|---|
| Retrieved item equals the chosen item | 100 / 100 |
| Unchosen items opened by the receiver | 0 / 180 (all failed authentication) |
| Alternative choices consistent with the sender's view | 200 / 200 |
| Chi-square of receiver message, choice 0 and choice 9 | 11.3 and 2.8 (limit 24.3) |

One 1-out-of-10 transfer of a 260-byte slice takes about 0.7 ms and sends 2.8 KB. The cost is linear in N because the sender sends all N ciphertexts.

### Phase C: federated training, no attacker (`results/metrics_table_clean.csv`)

| Method | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---|---|---|---|---|
| Plain FedAvg | 0.9467 | 0.9507 | 0.9462 | 0.9472 | 0.9474 |
| FedAvg + ZKP | 0.9444 | 0.9483 | 0.9440 | 0.9449 | 0.9451 |
| Select, no crypto | 0.9444 | 0.9468 | 0.9435 | 0.9438 | 0.9441 |
| FedAvg + ZKP + OT | 0.9444 | 0.9468 | 0.9435 | 0.9438 | 0.9441 |

Weighted precision and recall for each method are in the CSV. The cryptography costs almost nothing in accuracy. The 0.2 point gap to plain FedAvg is one test image and comes from quantisation and from training only half the rows.

Overhead per client per round:

| Method | Prove | Verify | Secure aggregation | OT | Uplink | Downlink |
|---|---|---|---|---|---|---|
| Plain FedAvg | 0 | 0 | 0 | 0 | 2.5 KB | 2.5 KB |
| FedAvg + ZKP | 1260 ms | 1426 ms | 15 ms | 0 | 1344 KB | 2.5 KB |
| FedAvg + ZKP + OT | 1250 ms | 1422 ms | 15 ms | 3.7 ms | 1347 KB | 13.8 KB |

The proof dominates everything: about 99% of the added time and 99.8% of the added bandwidth. OT is cheap in comparison, though it multiplies the downlink about five times against a plain download of the same slices (13.8 KB instead of 1.3 KB) because the sender must send all N items.

### Phase C: attacks (`results/attack_table.csv`)

One of the five clients is malicious in every round (10 malicious submissions in total per run).

| Method | Scenario | Accuracy | F1 macro | Malicious rejected | Honest falsely rejected | Rounds dropped |
|---|---|---|---|---|---|---|
| Plain FedAvg | boosted x10 | 0.129 | 0.059 | 0 / 10 | 0 / 40 | 0 |
| FedAvg + ZKP | boosted x10 | 0.936 | 0.937 | 10 / 10 | 0 / 40 | 0 |
| FedAvg + ZKP + OT | boosted x10 | 0.936 | 0.935 | 10 / 10 | 0 / 40 | 0 |
| Plain FedAvg | flipped at the bound | 0.847 | 0.819 | 0 / 10 | 0 / 40 | 0 |
| FedAvg + ZKP | flipped at the bound | 0.840 | 0.802 | 0 / 10 | 0 / 40 | 0 |
| FedAvg + ZKP + OT | flipped at the bound | 0.822 | 0.804 | 0 / 10 | 0 / 40 | 0 |
| FedAvg + ZKP | proof and opening mismatch | 0.100 | 0.018 | 10 / 10 | 0 / 40 | 10 |

The boosting attack destroys plain FedAvg (accuracy 13%) and is fully rejected by the proof, so the ZKP arms stay at 93.6%. The attacker who stays inside the bound is not rejected and still costs about 10 points of accuracy, so the proof limits the damage rather than removing it. The mismatch attack is always detected, but because the server cannot say who cheated, all ten rounds were dropped and the model never trained.

Figures: `results/03_accuracy_vs_round.png`, `results/04_overhead_breakdown.png`, `results/05_rejection_rate.png`, `results/01_zkp_ot_overhead.png`, `results/02_zkp_forgery_rejection.png`.

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q tests            # 24 unit tests: ZKP, OT, secure aggregation
python phase_ab.py                   # Phase A and B experiments, about 30 s
# the four arms and scenarios, one run each (the crypto runs take about 2 minutes each on one CPU core)
for a in plain select; do for s in clean scale bounded; do python run_experiments.py $a $s; done; done
for a in zkp zkp_ot; do for s in clean scale bounded; do python run_experiments.py $a $s; done; done
python run_experiments.py zkp mismatch
python make_report.py                # tables and figures in results/
```

Saved raw runs are in `results/runs/`.

## Repository layout

```
zkfl/ecgroup.py    curve helpers, Pedersen commitments
zkfl/zkp.py        prover and verifier (square, bit, range and norm proofs)
zkfl/ot.py         1-out-of-N oblivious transfer
zkfl/secagg.py     pairwise-mask secure aggregation with commitment check
zkfl/data.py       dataset, model, local training, metrics
zkfl/fl.py         federated loop for the four arms and the attack scenarios
tests/             unit tests
phase_ab.py        ZKP and OT stand-alone experiments
run_experiments.py one federated run
make_report.py     tables and figures
```

## Limitations

- Single seed and a small test set, so small differences are not meaningful.
- The proof costs over a second per client per round for 650 parameters, so this design does not scale to large networks as is. Bulletproofs or similar would cut the proof size a lot.
- The group has about 128 bits of security, the code is not constant-time, and it has had no review. Do not use it to protect real data.
