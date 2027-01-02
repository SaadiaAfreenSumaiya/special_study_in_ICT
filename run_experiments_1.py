"""Run one (arm, scenario) combination and save it under results/runs/. Example: python run_experiments.py zkp scale"""
import json, os, sys, time
from zkfl.fl import run

if __name__ == "__main__":
    arm, scenario = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    os.makedirs("results/runs", exist_ok=True)
    t0 = time.time()
    out = run(arm, scenario, seed=seed, verbose=(arm in ("zkp", "zkp_ot")))
    out["wall_s"] = time.time() - t0
    path = f"results/runs/{arm}__{scenario}__s{seed}.json"
    json.dump(out, open(path, "w"), indent=1, default=float)
    f = out["final"]; l = out["log"]
    print(f"{arm}/{scenario}/seed{seed}: acc={f['accuracy']:.4f} macroF1={f['f1_macro']:.4f} wall={out['wall_s']:.0f}s "
          f"mal {l['mal_rej']}/{l['mal_sub']} rejected, honest {l['hon_rej']}/{l['hon_sub']} rejected, dropped rounds {l['rounds_dropped']}")
