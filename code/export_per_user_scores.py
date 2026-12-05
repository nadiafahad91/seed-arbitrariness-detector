# Export per-user detector inputs, labels and scores as compressed TSV (results/per_user/)
import os, glob, numpy as np, pandas as pd, lightgbm as lgb
from google.colab import drive
drive.mount('/content/drive')

D = "/content/drive/MyDrive/pcr_rec_gate1b"
OUT = os.path.join(D, "per_user_export"); os.makedirs(OUT, exist_ok=True)
PARTITIONS = ["B"]          # the setting of Section 5.5; use ["A", "B", "C", "D"] to export all four
FEATS = ["S1_log_hist_len", "S2_hist_popularity", "S3_d_entropy", "S4_d_one_minus_maxp", "S5_d_neg_margin",
         "S6_g_gap10_raw", "S7_g_gap10_norm", "S8_g_top20_flat", "MC5"]
LGB = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
           random_state=42, n_jobs=-1, verbose=-1)

n = 0
for part in PARTITIONS:
    for p in sorted(glob.glob(os.path.join(D, f"rev_feat_{part}_*.npz"))):
        with np.load(p) as z:
            F = {k: z[k] for k in z.files}
        hB = F["half_B"].astype(bool)
        X = np.column_stack([F[k] for k in FEATS])
        H = np.full(len(hB), np.nan)
        H[hB] = lgb.LGBMRegressor(**LGB).fit(X[~hB], F["y"][~hB]).predict(X[hB])   # fitted on half A, scored on half B
        T = pd.DataFrame({k: F[k] for k in FEATS})
        T.insert(0, "half_B", hB)
        T["dis10_label"] = F["y"]; T["P2"] = F["P2"]; T["H_in_domain"] = H
        name = os.path.basename(p)[len("rev_feat_"):-4]
        T.to_csv(os.path.join(OUT, f"per_user_{name}.tsv.gz"), sep="\t", index=False)
        n += 1
        print(f"{name:40s} users {len(T):,}")
print(f"{n} files ->", OUT)
