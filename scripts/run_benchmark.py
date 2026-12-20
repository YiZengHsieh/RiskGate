"""Re-run 20 scikit-learn classifiers on device and cloud features (record-disjoint split 0,
at most 20 000 training and 20 000 test samples). Writes results/benchmark.json."""
import time
from multiprocessing import Pool

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression, Perceptron, RidgeClassifier, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from _common import CACHE, save
from riskgate.data import DATASETS, load_cached
from riskgate.models import Int8LogReg, fit_cloud
from riskgate.pipeline import split_indices
from riskgate.policies import balanced_accuracy

CLASSIFIERS = {
    "Logistic regression": lambda: LogisticRegression(max_iter=2000),
    "Ridge classifier": lambda: RidgeClassifier(),
    "LDA": lambda: LinearDiscriminantAnalysis(),
    "QDA": lambda: QuadraticDiscriminantAnalysis(reg_param=0.01),
    "Gaussian NB": lambda: GaussianNB(),
    "Nearest centroid": lambda: NearestCentroid(),
    "kNN (k=5)": lambda: KNeighborsClassifier(5),
    "kNN (k=25)": lambda: KNeighborsClassifier(25),
    "Linear SVM": lambda: LinearSVC(dual="auto", max_iter=5000),
    "RBF SVM": lambda: SVC(kernel="rbf", cache_size=1000),
    "SGD (hinge)": lambda: SGDClassifier(random_state=0),
    "Perceptron": lambda: Perceptron(random_state=0),
    "Decision tree": lambda: DecisionTreeClassifier(min_samples_leaf=5, random_state=0),
    "Random forest": lambda: RandomForestClassifier(200, n_jobs=1, random_state=0),
    "Extra trees": lambda: ExtraTreesClassifier(200, n_jobs=1, random_state=0),
    "Gradient boosting": lambda: GradientBoostingClassifier(random_state=0),
    "AdaBoost": lambda: AdaBoostClassifier(random_state=0),
    "Bagging (trees)": lambda: BaggingClassifier(n_estimators=50, random_state=0),
    "MLP (64-64)": lambda: MLPClassifier((64, 64), max_iter=300, early_stopping=True, random_state=0),
    "HistGB (default)": lambda: HistGradientBoostingClassifier(random_state=0),
}
MAXN = 20000


def job(args):
    key, feat, name = args
    d = load_cached(CACHE, key)
    tr, pool, _ = split_indices(d, key, 0)
    rng = np.random.default_rng(3)
    tr = rng.choice(tr, min(MAXN, len(tr)), replace=False)
    te = rng.choice(pool, min(MAXN, len(pool)), replace=False)
    X = d["Xd"] if feat == "device" else d["Xc"]
    y = d["y"]
    t = time.time()
    if name == "Int8 LR (RiskGate device)":
        m = Int8LogReg().fit(X[tr], y[tr])
        yhat = (m.predict_proba1(X[te]) > 0.5).astype(int)
    elif name == "Balanced HistGB (RiskGate cloud)":
        yhat = fit_cloud(X[tr], y[tr]).predict(X[te])
    else:
        m = make_pipeline(StandardScaler(), CLASSIFIERS[name]()).fit(X[tr], y[tr])
        yhat = m.predict(X[te])
    return key, feat, name, balanced_accuracy(y[te], yhat), time.time() - t


if __name__ == "__main__":
    names = list(CLASSIFIERS) + ["Int8 LR (RiskGate device)", "Balanced HistGB (RiskGate cloud)"]
    jobs = [(k, f, n) for k in DATASETS for f in ("device", "cloud") for n in names]
    out = {}
    with Pool(4) as p:
        for k, f, n, b, sec in p.imap_unordered(job, jobs):
            out.setdefault(k, {}).setdefault(f, {})[n] = b
            print(f"{k:7s} {f:6s} {n:32s} {b:.3f} {sec:.0f}s", flush=True)
    save("benchmark.json", out)
