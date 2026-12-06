"""
Author: Olivia BenAoumeur
CINF 625 Final Project

This program is all of my models: 14 total, built using scikit learn's classifiers, PyTorch's torch.nn module
for creating my sequence models, and the three new methods (I downloaded LightGBM and CatBoost to my local 
env using pip install lightgbm catboost. tabicl i downloaded the the v2 algo by cloning the 
repository on https://github.com/soda-inria/tabicl)

I funnel these models into my forecasting.py to run them.
"""
import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from xgboost import XGBClassifier  
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from tabicl import TabICLClassifier, TabICLRegressor
from sklearn.model_selection import train_test_split

#my personal computer has NVIDIA 4070 RTX GPU which makes things easier, 
# if it gets too slow I'll outsource this to a SLURM job but for now my laptop is sufficient.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  
KNN_MAX_TRAIN = 150_000    #KNN is subsampled on very large training sets (speed)


CLASSICAL = ["tabicl","lightgbm", "catboost","decision_tree", "logistic_regression", "knn", "bagging",
             "random_forest", "adaboost", "xgboost"]
NEURAL = ["ANN", "LSTM", "BiLSTM", "CNN1D"]
ALL_MODELS = CLASSICAL + NEURAL


def set_seed(seed=12):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


#my neural networks are created via classes using the torch.nn module to create the different layers for each model
class MLP(nn.Module):
    """
    ANN: feed-forward net on the LAST fix of each window (no temporal modelling).
    """
    def __init__(self, input_dim, n_classes=3, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, n_classes))

    def forward(self, x):
        return self.net(x[:, -1, :])


class LSTMModel(nn.Module):
    """
    LSTM / Bi-LSTM over the whole window; classifies from the final hidden state(s).
    """
    def __init__(self, input_dim, n_classes=3, hidden=64, bidirectional=False):
        super().__init__()
        self.bi = bidirectional
        self.lstm = nn.LSTM(input_dim, hidden, batch_first=True, bidirectional=bidirectional)
        self.fc = nn.Linear(hidden * (2 if bidirectional else 1), n_classes)

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        h = torch.cat([hn[-2], hn[-1]], dim=1) if self.bi else hn[-1]
        return self.fc(h)


class CNN1D(nn.Module):
    """
    1D convolutions over the time axis, then global max pooling.
    """
    def __init__(self, input_dim, n_classes=3, channels=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, channels, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(channels, channels * 2, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1), nn.Flatten())
        self.fc = nn.Linear(channels * 2, n_classes)

    def forward(self, x):
        return self.fc(self.conv(x.transpose(1, 2)))   #Conv1d wants (B, F, T)


NETS = {
    "ANN":    lambda f: MLP(f),
    "LSTM":   lambda f: LSTMModel(f),
    "BiLSTM": lambda f: LSTMModel(f, bidirectional=True), #easy way to create the bidirectional LSTM
    "CNN1D":  lambda f: CNN1D(f),
}


class SeqScaler:
    """
    StandardScaler for (N, T, F) arrays; statistics computed over N*T rows.
    Where: N = number of samples, T = timesteps, and F = features
    """
    def fit(self, X):
        self.sc = StandardScaler().fit(X.reshape(-1, X.shape[-1]))
        return self

    def transform(self, X):
        n, t, f = X.shape
        return self.sc.transform(X.reshape(-1, f)).reshape(n, t, f)


class TorchClassifier:
    """
    wrapper for my NN classifiers: predict / predict_proba on (N, T, F) arrays.
    """
    def __init__(self, net, scaler, batch_size=8192):
        self.net, self.scaler, self.batch_size = net, scaler, batch_size

    def predict_proba(self, X):
        self.net.eval()
        xt = torch.FloatTensor(self.scaler.transform(X))
        probs = []
        with torch.no_grad():
            for i in range(0, len(xt), self.batch_size):
                logits = self.net(xt[i:i + self.batch_size].to(DEVICE))
                probs.append(torch.softmax(logits, dim=1).cpu())
        return torch.cat(probs).numpy().astype(np.float64)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

#tabicl also needs a class because it doesn't have its own class weights parameter
# to handle my class imbalances so i worked around that here:
class TabICLWeighted:
    """TabICL has no class_weight option. Apply the weights to the predicted
    probabilities instead (equivalent to a prior/cost shift)."""
    def __init__(self, class_weights=None, **kw):
        self.cw = class_weights
        self.clf = TabICLClassifier(**kw)

    def fit(self, X, y):
        self.clf.fit(X, y)
        self.classes_ = self.clf.classes_
        return self

    def predict_proba(self, X):
        p = self.clf.predict_proba(X)
        if self.cw is not None:
            w = np.array([self.cw.get(int(c), 1.0) for c in self.classes_])
            p = p * w
            p = p / p.sum(axis=1, keepdims=True)
        return p

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def _train_torch(name, X_tr, y_tr, X_va, y_va, class_weights, num_epochs=40,
                 batch_size=2048, lr=1e-3, patience=5, n_classes=3):
    scaler = SeqScaler().fit(X_tr)             #fit on train only
    xt = torch.FloatTensor(scaler.transform(X_tr))
    yt = torch.LongTensor(y_tr)

    net = NETS[name](xt.shape[-1]).to(DEVICE)
    w = torch.FloatTensor([class_weights.get(i, 1.0) for i in range(n_classes)]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=w)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(xt, yt), batch_size=batch_size, shuffle=True)

    clf = TorchClassifier(net, scaler)
    best_f1, best_state, bad = -1.0, None, 0

    for epoch in range(num_epochs):
        net.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(net(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * xb.size(0)

        #early stopping on validation macro-F1
        val_f1 = f1_score(y_va, clf.predict(X_va), average="macro")
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"    {name} epoch {epoch+1:02d} | loss {total/len(yt):.4f} | val macro-F1 {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1, best_state, bad = val_f1, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                print(f"    {name}: early stop at epoch {epoch+1}")
                break

    net.load_state_dict(best_state)
    return clf



#Classical models use the last time step of each window so they are evaluated
# on exactly the same rows as the sequence models.
class TabWrapper:
    def __init__(self, model):
        self.model = model

    def predict(self, X):
        return self.model.predict(X[:, -1, :])

    def predict_proba(self, X):
        return self.model.predict_proba(X[:, -1, :])


def _sample_weights(y, class_weights):
    return np.array([class_weights.get(int(c), 1.0) for c in y])


def train_model(model_name, X_tr, y_tr, X_va, y_va, class_weights):
    """
    X_* are (N, T, F) arrays. Returns a fitted object with predict / predict_proba.
    Where: N = number of samples, T = timesteps, and F = features
    """
    #for my neural nets!
    if model_name in NETS:
        return _train_torch(model_name, X_tr, y_tr, X_va, y_va, class_weights)

    X_flat, y_fit = X_tr[:, -1, :], y_tr
    cw = class_weights

    #here are the rest of the machine learning classifiers from sklearn, they have pretty simple
    #implementation compared to the neural nets lol
    if model_name == "decision_tree":
        model = DecisionTreeClassifier(max_depth=8, class_weight=cw, random_state=12)
        model.fit(X_flat, y_fit)

    elif model_name == "logistic_regression":
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(class_weight=cw, max_iter=500))
        model.fit(X_flat, y_fit)

    elif model_name == "knn":
        # KNN has no class_weight option, so it is the one model trained unweighted.
        if len(X_flat) > KNN_MAX_TRAIN:
            idx = np.random.default_rng(0).choice(len(X_flat), KNN_MAX_TRAIN, replace=False)
            X_flat, y_fit = X_flat[idx], y_fit[idx]
        model = make_pipeline(StandardScaler(),
                              KNeighborsClassifier(n_neighbors=15, n_jobs=-1))
        model.fit(X_flat, y_fit)

    elif model_name == "bagging":
        model = BaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=10, class_weight=cw),
            n_estimators=30, n_jobs=-1, random_state=12)
        model.fit(X_flat, y_fit)

    elif model_name == "random_forest":
        model = RandomForestClassifier(max_depth=10, n_estimators=50, random_state=12,
                                       class_weight=cw, n_jobs=-1)
        model.fit(X_flat, y_fit)

    elif model_name == "adaboost":
        model = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=3),
                                   n_estimators=50, random_state=12)
        model.fit(X_flat, y_fit, sample_weight=_sample_weights(y_fit, cw))

    elif model_name == "xgboost":
        if XGBClassifier is None:
            raise ImportError("xgboost is not installed: pip install xgboost") #this is me troubleshooting because i didn't have xgboost installed at first
        model = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", objective="multi:softprob",
            eval_metric="mlogloss", early_stopping_rounds=15, n_jobs=-1, random_state=12)
        model.fit(X_flat, y_fit, sample_weight=_sample_weights(y_fit, cw),
                  eval_set=[(X_va[:, -1, :], y_va)], verbose=False)   #this has early stopping fyi
    
    # I PUT MY NEW MODELS HERE (LightGBM; CatBoost; Tabicl)
    elif model_name == "lightgbm":
        model = LGBMClassifier(max_depth=10, n_estimators=30, class_weight=cw)
        model.fit(X_flat, y_fit) #make sure installed first because i didn't originally

    elif model_name == "catboost":
        model = CatBoostClassifier(max_depth=10, n_estimators=30, class_weights=cw)
        model.fit(X_flat, y_fit) #same with this one

    elif model_name == "tabicl":
        MAX_TRAIN = 20_000
        if len(X_flat) > MAX_TRAIN:
            X_flat, _, y_fit, _ = train_test_split(
                X_flat, y_fit, train_size=MAX_TRAIN,
                stratify=y_fit, random_state=0)
        model = TabICLWeighted(class_weights=cw, n_estimators=4, kv_cache=True) #pulls from the class i created above
        model.fit(X_flat, y_fit)

    else:
        raise ValueError(f"Unknown model name: '{model_name}'")

    return TabWrapper(model)