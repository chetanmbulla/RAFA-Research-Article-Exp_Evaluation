"""Create small synthetic files with the IEEE-CIS and PaySim schemas.
Used ONLY to smoke-test the pipeline. Never report results from these files."""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
os.makedirs("tests/data/ieee-cis", exist_ok=True)
os.makedirs("tests/data/paysim", exist_ok=True)

n = 30000
card = rng.integers(1000, 3000, n)
fraud_cards = set(rng.choice(np.arange(1000, 3000), 60, replace=False))
y = np.array([(c in fraud_cards and rng.random() < 0.35) or rng.random() < 0.004 for c in card]).astype(int)
tx = pd.DataFrame({
    "TransactionID": np.arange(n) + 2987000, "isFraud": y,
    "TransactionDT": np.sort(rng.integers(86400, 86400 * 60, n)),
    "TransactionAmt": np.round(rng.lognormal(3.5, 1, n) * (1 + 2 * y), 2),
    "ProductCD": rng.choice(list("WHCSR"), n), "card1": card,
    "card4": rng.choice(["visa", "mastercard", None], n, p=[.6, .35, .05]),
    "addr1": rng.choice([100, 200, 300, np.nan], n),
    "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", "anonymous.com", None], n),
})
for i in range(1, 6):
    tx[f"C{i}"] = rng.poisson(1 + 3 * y)
for i in range(1, 11):
    v = rng.normal(y * 0.8, 1, n)
    v[rng.random(n) < 0.3] = np.nan
    tx[f"V{i}"] = v
tx.to_csv("tests/data/ieee-cis/train_transaction.csv", index=False)
ids = tx.sample(frac=0.3, random_state=0)[["TransactionID"]].copy()
ids["id_01"] = rng.normal(0, 1, len(ids))
ids["DeviceType"] = rng.choice(["desktop", "mobile"], len(ids))
ids["DeviceInfo"] = rng.choice(["Windows", "iOS Device", "MacOS"], len(ids))
ids.to_csv("tests/data/ieee-cis/train_identity.csv", index=False)

m = 40000
step = np.sort(rng.integers(1, 300, m))
typ = rng.choice(["TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT"], m, p=[.3, .4, .25, .05])
yf = ((np.isin(typ, ["TRANSFER", "CASH_OUT"])) & (rng.random(m) < 0.01)).astype(int)
amt = np.round(rng.lognormal(10, 1.2, m), 2)
old = np.round(amt * rng.uniform(0.5, 3, m), 2)
old[yf == 1] = amt[yf == 1]
new = np.clip(old - amt, 0, None)
noise = rng.random(m) < 0.2
new[noise] = old[noise]
pay = pd.DataFrame({"step": step, "type": typ, "amount": amt,
    "nameOrig": [f"C{x}" for x in rng.integers(0, 30000, m)], "oldbalanceOrg": old, "newbalanceOrig": new,
    "nameDest": [f"C{x}" for x in rng.integers(0, 4000, m)],
    "oldbalanceDest": np.round(rng.lognormal(11, 1, m), 2), "newbalanceDest": 0.0,
    "isFraud": yf, "isFlaggedFraud": 0})
pay["newbalanceDest"] = pay["oldbalanceDest"] + pay["amount"] * (1 - yf * 0.9)
pay.to_csv("tests/data/paysim/PS_20174392719_1491204439457_log.csv", index=False)
print("synthetic files written", tx.isFraud.mean(), pay.isFraud.mean())
