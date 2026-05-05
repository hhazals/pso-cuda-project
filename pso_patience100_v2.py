#!/usr/bin/env python
# coding: utf-8
"""
pso_patience100_v2.py
CNN + Hybrid-ML + PSO Hyperparameter Search
  - 3× NVIDIA RTX A4000, spawn-based multi-GPU PSO workers
  - PSO_PARTICLES=30, PSO_ITERATIONS=300, PSO_PATIENCE=100
  - checkpoint / resume, Agg backend, all outputs -> outputs/

Environment knobs (set before launch):
  STRICT_GPU=1          abort if TF sees 0 GPUs (recommended)
  FORCE_FRESH_PSO=1     ignore existing checkpoint, start fresh
  PSO_PARALLEL_GPU=1    use 3 spawn workers (one per GPU); 0=sequential
  PSO_GPU_IDS=0,1,2     which physical GPUs to assign to workers
  ENABLE_XGBOOST_GPU=1  allow XGBoost GPU training (off by default)
  RF_NJOBS=2            n_jobs for RandomForest (default 2)

Background run:
  nohup python -u pso_patience100_v2.py > outputs/run_$(date +%F_%H%M%S).log 2>&1 &
"""

# ── matplotlib MUST be configured before any other plt import ──
import matplotlib
matplotlib.use("Agg")

import os
import sys
import time
import threading
import pickle
import json
import random
import subprocess
import warnings
import multiprocessing as mp

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import logging

from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, f1_score,
                              confusion_matrix, classification_report)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


# ══════════════════════════════════════════════════════════════
#  PSO WORKER FUNCTIONS  (module level — required for pickling)
# ══════════════════════════════════════════════════════════════

_PSO_W_GPU_ID = None   # set by _pso_worker_init in each worker
_PSO_W_DATA   = None   # set by _pso_worker_init in each worker


def _pso_worker_init(gpu_id_queue, shared_data):
    """
    Called ONCE per spawned worker process.
    Pops a GPU ID from the queue, sets CUDA_VISIBLE_DEVICES,
    then imports TensorFlow so CUDA binds to that GPU only.
    """
    global _PSO_W_GPU_ID, _PSO_W_DATA

    try:
        gpu_id = gpu_id_queue.get(timeout=60)
    except Exception as e:
        print(f"[PSO-Worker] Failed to get GPU ID: {e}", flush=True)
        gpu_id = 0

    # Set BEFORE TF import — this is the critical ordering requirement
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")

    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError:
            pass

    _PSO_W_GPU_ID = gpu_id
    _PSO_W_DATA   = shared_data

    print(
        f"[PSO-Worker] GPU={gpu_id} PID={os.getpid()} "
        f"TF_GPUs={len(gpus)} initialized",
        flush=True,
    )


def _pso_worker_task(task_args):
    """
    Called per-particle in the worker process.
    Builds a small CNN, runs PSO_SEARCH_FOLDS-fold CV, returns result dict.
    """
    global _PSO_W_GPU_ID, _PSO_W_DATA

    particle_idx, params, task_start = task_args

    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, backend as K, regularizers
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score
    import numpy as np

    data        = _PSO_W_DATA
    X_raw       = data["X_raw"]
    y           = data["y"]
    N_FEATURES  = data["N_FEATURES"]
    N_CLASSES   = data["N_CLASSES"]
    SEED        = data["SEED"]
    N_FOLDS     = data["PSO_SEARCH_FOLDS"]
    BATCH_SIZE  = data["BATCH_SIZE"]

    f1v, f2v, ks, dr, du, lr_val = params

    skf       = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_accs = []

    for fi, (tr, te) in enumerate(skf.split(X_raw, y)):
        np.random.seed(SEED + fi)
        tf.random.set_seed(SEED + fi)

        sc    = MinMaxScaler()
        Xtr_s = sc.fit_transform(X_raw[tr]).astype(np.float32)
        Xte_s = sc.transform(X_raw[te]).astype(np.float32)

        # Augmentation: 2 noisy copies
        px, py = [Xtr_s], [y[tr]]
        for _ in range(2):
            noise = np.random.normal(0, 0.02, Xtr_s.shape).astype(np.float32)
            px.append(np.clip(Xtr_s + noise, 0, 1))
            py.append(y[tr])
        Xtr_aug = np.vstack(px)
        ytr_aug = np.concatenate(py)

        inp = keras.Input(shape=(N_FEATURES, 1))
        x = layers.Conv1D(int(f1v), kernel_size=int(ks),
                          padding="same", activation=None)(inp)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling1D(pool_size=2)(x)
        x = layers.Conv1D(int(f2v), kernel_size=int(ks),
                          padding="same", activation=None)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Flatten()(x)
        x = layers.Dropout(dr)(x)
        x = layers.Dense(int(du), activation="relu",
                         kernel_regularizer=regularizers.l2(1e-4))(x)
        out = layers.Dense(N_CLASSES, activation="softmax")(x)

        mdl = keras.Model(inp, out)
        mdl.compile(
            optimizer=keras.optimizers.Adam(lr_val),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        es  = keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=80,
            restore_best_weights=True, verbose=0)
        lrc = keras.callbacks.ReduceLROnPlateau(
            monitor="val_accuracy", factor=0.5,
            patience=30, min_lr=1e-5, verbose=0)

        mdl.fit(
            Xtr_aug.reshape(-1, N_FEATURES, 1), ytr_aug,
            validation_split=0.10, epochs=300,
            batch_size=BATCH_SIZE, callbacks=[es, lrc], verbose=0,
        )
        preds = np.argmax(
            mdl.predict(Xte_s.reshape(-1, N_FEATURES, 1), verbose=0), axis=1)
        fold_accs.append(float(accuracy_score(y[te], preds)))
        K.clear_session()

    return {
        "particle_idx": particle_idx,
        "params":       params,
        "fold_accs":    fold_accs,
        "mean_acc":     float(np.mean(fold_accs)),
        "gpu_id":       _PSO_W_GPU_ID,
        "elapsed_s":    time.time() - task_start,
    }


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main():
    warnings.filterwarnings("ignore")

    # ── Paths ──────────────────────────────────────────────────
    BASE           = os.path.join(os.path.expanduser("~"), "project")
    OUTPUT_DIR     = f"{BASE}/outputs"
    CHECKPOINT_DIR = f"{BASE}/checkpoints"
    os.makedirs(OUTPUT_DIR,     exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    DATA_CSV          = f"{BASE}/data.csv"
    IMEI_CSV          = f"{BASE}/imei_summary.csv"
    GRADE_CSV         = f"{BASE}/driver_risk_grades_axa.csv"

    PSO_CKPT_PATH     = f"{CHECKPOINT_DIR}/pso_checkpoint.pkl"
    PSO_LOG_CSV       = f"{OUTPUT_DIR}/pso_particle_log.csv"
    PSO_ITER_LOG_CSV  = f"{OUTPUT_DIR}/pso_iter_log.csv"

    print("Project folder:", BASE)
    try:
        print("Files:", os.listdir(BASE))
    except Exception:
        pass

    # ── Environment-variable controls ─────────────────────────
    STRICT_GPU          = int(os.environ.get("STRICT_GPU",          "0"))
    FORCE_FRESH_PSO     = int(os.environ.get("FORCE_FRESH_PSO",     "0"))
    PSO_PARALLEL_GPU    = int(os.environ.get("PSO_PARALLEL_GPU",    "1"))
    ENABLE_XGBOOST_GPU  = int(os.environ.get("ENABLE_XGBOOST_GPU",  "0"))
    RF_NJOBS            = int(os.environ.get("RF_NJOBS",             "2"))

    _gpu_ids_raw = os.environ.get("PSO_GPU_IDS", "0,1,2")
    PSO_GPU_IDS  = [int(x.strip()) for x in _gpu_ids_raw.split(",")
                    if x.strip().lstrip("-").isdigit()]
    if not PSO_GPU_IDS:
        PSO_GPU_IDS = [0, 1, 2]

    # ── Logging ────────────────────────────────────────────────
    logging.basicConfig(
        filename=f"{OUTPUT_DIR}/pso_run.log",
        level=logging.INFO,
        format="%(asctime)s  %(message)s",
        datefmt="%H:%M:%S",
    )

    def log(msg):
        print(msg, flush=True)
        logging.info(msg)

    # ── Keep-alive (prevents idle kills on some clusters) ──────
    if not globals().get("_KEEP_ALIVE_STARTED", False):
        def _keep_alive():
            while True:
                print(f"[keep-alive] {time.strftime('%H:%M:%S')} running…",
                      flush=True)
                time.sleep(300)
        threading.Thread(target=_keep_alive, daemon=True).start()
        globals()["_KEEP_ALIVE_STARTED"] = True

    # ── nvidia-smi helper ──────────────────────────────────────
    def log_nvidia_smi(label=""):
        try:
            r = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=index,name,temperature.gpu,"
                 "utilization.gpu,memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10,
            )
            if r.returncode == 0:
                log(f"[nvidia-smi] {label}")
                for line in r.stdout.strip().split("\n"):
                    log(f"  {line}")
        except Exception as e:
            log(f"[nvidia-smi] unavailable: {e}")

    # ── TensorFlow import + GPU readiness check ────────────────
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, backend as K, regularizers

    tf.get_logger().setLevel("ERROR")

    # Enable memory growth so parent does not pre-allocate all VRAM
    _parent_gpus = tf.config.list_physical_devices("GPU")
    for _g in _parent_gpus:
        try:
            tf.config.experimental.set_memory_growth(_g, True)
        except RuntimeError:
            pass

    log(f"TensorFlow version : {tf.__version__}")
    log(f"Python executable  : {sys.executable}")
    log(f"Parent-visible GPUs: {len(_parent_gpus)}")
    for _i, _g in enumerate(_parent_gpus):
        try:
            _det = tf.config.experimental.get_device_details(_g)
            _dn  = _det.get("device_name", "unknown")
        except Exception:
            _dn = "unknown"
        log(f"  GPU {_i}: {_g.name}  [{_dn}]")
    log(f"PSO GPU IDs requested: {PSO_GPU_IDS}")
    log_nvidia_smi("startup")

    if STRICT_GPU and len(_parent_gpus) == 0:
        log("FATAL: STRICT_GPU=1 and TF sees 0 GPUs. Aborting.")
        log("Run cuda_diagnostic.py to diagnose the environment.")
        sys.exit(1)
    elif len(_parent_gpus) == 0:
        log("WARNING: TF sees 0 GPUs — running on CPU only.")
        log("Set STRICT_GPU=1 to abort instead of running on CPU.")

    TIMING = {}
    SEED   = 42
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    # ══════════════════════════════════════════════════════════
    #  CELL 1 — LOAD & CLEAN RAW GPS DATA
    # ══════════════════════════════════════════════════════════
    log("\n=== CELL 1: Load & clean raw GPS data ===")
    df = pd.read_csv(DATA_CSV, encoding="utf-8", engine="python")
    log(f"Original columns: {list(df.columns)}")

    df["imei"]      = df["imei"].astype(str).str.strip()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["speed"]     = pd.to_numeric(df["speed"], errors="coerce")

    for col in ["direction", "mileage", "satellite", "acceleration", "deceleration"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["imei", "timestamp", "speed"]).copy()
    log(f"After cleaning shape: {df.shape}")

    agg_dict = {"speed": "mean"}
    for col, agg in [("direction","mean"), ("mileage","max"), ("satellite","mean"),
                     ("acceleration","mean"), ("deceleration","mean"),
                     ("speed_violation","last"), ("road_type","last")]:
        if col in df.columns:
            agg_dict[col] = agg

    df = df.groupby(["imei", "timestamp"], as_index=False).agg(agg_dict)
    log(f"After dedup shape: {df.shape}  |  Unique drivers: {df['imei'].nunique()}")

    # ══════════════════════════════════════════════════════════
    #  CELL 2 — PARAMETERS & ACCEL RECOMPUTE
    # ══════════════════════════════════════════════════════════
    TRIP_GAP_SECONDS = 300
    MIN_TRIP_RECORDS = 20
    MIN_MOVING_SHARE = 0.10
    HARSH_A          = 3.0
    HARSH_B          = 3.0
    SEVERE_B         = 5.0
    MAX_GAP_S        = 300
    NIGHT_HOURS      = set(range(22, 24)) | set(range(0, 6))
    SPEED_THRESH     = 120

    df = df.sort_values(["imei", "timestamp"]).copy()
    df["dt_s"]      = df.groupby("imei")["timestamp"].diff().dt.total_seconds()
    df["dv_kmh"]    = df.groupby("imei")["speed"].diff()
    df["dv_ms"]     = df["dv_kmh"] / 3.6
    df["accel_ms2"] = np.where(
        (df["dt_s"] > 0) & (df["dt_s"] <= TRIP_GAP_SECONDS),
        df["dv_ms"] / df["dt_s"], np.nan,
    )
    df["accel_abs"] = df["accel_ms2"].abs()
    log(f"Accel recomputed. Max={df['accel_ms2'].max():.3f}  Min={df['accel_ms2'].min():.3f}")

    # ══════════════════════════════════════════════════════════
    #  CELL 3 — TRIP SEGMENTATION
    # ══════════════════════════════════════════════════════════
    df = df.sort_values(["imei", "timestamp"]).copy()
    df["gap_to_prev"] = df.groupby("imei")["timestamp"].diff().dt.total_seconds().fillna(0)
    df["new_trip"]    = (df["gap_to_prev"] > TRIP_GAP_SECONDS).astype(int)
    df["trip_id"]     = df.groupby("imei")["new_trip"].cumsum() + 1
    df["hour"]        = df["timestamp"].dt.hour
    df["is_night"]    = df["hour"].isin(NIGHT_HOURS)

    def trip_features(g):
        n       = len(g)
        moving  = (g["speed"] > 0).mean()
        dt      = g["timestamp"].diff().dt.total_seconds().clip(upper=MAX_GAP_S).fillna(0)
        dist_km = (g["speed"] / 3.6 * dt).sum() / 1000
        dur_min = dt.sum() / 60
        spd_kmh = g["speed"]
        accel   = g["accel_ms2"].dropna()
        pos_acc = accel[accel > 0]
        neg_acc = accel[accel < 0].abs()
        night_r = g.loc[g["speed"] > 0, "is_night"].mean() if (g["speed"] > 0).any() else 0.0
        return pd.Series({
            "trip_start"      : g["timestamp"].min(),
            "trip_end"        : g["timestamp"].max(),
            "n_records"       : n,
            "moving_share"    : moving,
            "night_ratio"     : night_r,
            "speed_mean_kmh"  : spd_kmh.mean(),
            "speed_p95_kmh"   : spd_kmh.quantile(0.95),
            "accel_p95"       : pos_acc.quantile(0.95) if len(pos_acc) else 0.0,
            "brake_p95"       : neg_acc.quantile(0.95) if len(neg_acc) else 0.0,
            "decel_kmhps_p95" : (neg_acc * 3.6).quantile(0.95) if len(neg_acc) else 0.0,
            "harsh_accel_cnt" : (pos_acc >= HARSH_A).sum(),
            "harsh_brake_cnt" : (neg_acc >= HARSH_B).sum(),
            "severe_brake_cnt": (neg_acc >= SEVERE_B).sum(),
            "dist_km"         : dist_km,
            "duration_min"    : dur_min,
        })

    trip_summary = (
        df.groupby(["imei", "trip_id"]).apply(trip_features).reset_index()
    )
    trip_summary["is_meaningful_trip"] = (
        (trip_summary["n_records"]    >= MIN_TRIP_RECORDS) &
        (trip_summary["moving_share"] >= MIN_MOVING_SHARE)
    )
    log(f"Trip summary shape: {trip_summary.shape}")

    # ══════════════════════════════════════════════════════════
    #  CELL 4 — DRIVER FEATURE MATRIX
    # ══════════════════════════════════════════════════════════
    tsm = trip_summary[trip_summary["is_meaningful_trip"]].copy()
    eps = 1e-6

    imei_summary = (
        tsm.groupby("imei", as_index=False).agg(
            n_trips                 =("trip_id",        "nunique"),
            total_km                =("dist_km",         "sum"),
            total_duration_min      =("duration_min",    "sum"),
            avg_trip_distance       =("dist_km",         "mean"),
            avg_trip_duration       =("duration_min",    "mean"),
            mean_speed              =("speed_mean_kmh",  "mean"),
            p95_speed               =("speed_p95_kmh",   "mean"),
            mean_accel_p95          =("accel_p95",       "mean"),
            mean_brake_p95          =("brake_p95",       "mean"),
            mean_decel_kmhps        =("decel_kmhps_p95", "mean"),
            harsh_accel_total       =("harsh_accel_cnt", "sum"),
            harsh_brake_total       =("harsh_brake_cnt", "sum"),
            severe_brake_total      =("severe_brake_cnt","sum"),
            speed_std_between_trips =("speed_mean_kmh",  "std"),
            brake_std_between_trips =("brake_p95",       "std"),
            accel_std_between_trips =("accel_p95",       "std"),
            duration_std            =("duration_min",    "std"),
            mean_moving_share       =("moving_share",    "mean"),
            night_ratio             =("night_ratio",     "mean"),
        )
    )
    imei_summary["harsh_brake_per_100km"]  = (
        imei_summary["harsh_brake_total"]  / (imei_summary["total_km"] + eps) * 100)
    imei_summary["harsh_accel_per_100km"]  = (
        imei_summary["harsh_accel_total"]  / (imei_summary["total_km"] + eps) * 100)
    imei_summary["severe_brake_per_100km"] = (
        imei_summary["severe_brake_total"] / (imei_summary["total_km"] + eps) * 100)
    log(f"imei_summary shape: {imei_summary.shape}  drivers: {len(imei_summary)}")

    # ══════════════════════════════════════════════════════════
    #  CELL 5 — pct_above_120 & night_driving_h
    # ══════════════════════════════════════════════════════════
    df_s = df.sort_values(["imei", "timestamp"]).copy()
    df_s["gap_s"] = (
        df_s.groupby("imei")["timestamp"]
        .diff().dt.total_seconds().clip(upper=MAX_GAP_S).fillna(0)
    )
    df_s["is_fast"]   = df_s["speed"] > SPEED_THRESH
    df_s["is_night2"] = df_s["timestamp"].dt.hour.isin(NIGHT_HOURS)

    feat_speed = (
        df_s.groupby("imei")
        .apply(lambda g: pd.Series({
            "total_driving_s"  : g["gap_s"].sum(),
            "time_above_120_s" : g.loc[g["is_fast"],    "gap_s"].sum(),
            "time_night_s"     : g.loc[g["is_night2"],  "gap_s"].sum(),
        }))
        .reset_index()
    )
    feat_speed["pct_above_120"]   = np.where(
        feat_speed["total_driving_s"] > 0,
        feat_speed["time_above_120_s"] / feat_speed["total_driving_s"] * 100, 0.0,
    )
    feat_speed["night_driving_h"] = feat_speed["time_night_s"] / 3600
    imei_summary = imei_summary.merge(
        feat_speed[["imei", "pct_above_120", "night_driving_h"]],
        on="imei", how="left",
    )
    imei_summary[["pct_above_120", "night_driving_h"]] = (
        imei_summary[["pct_above_120", "night_driving_h"]].fillna(0)
    )

    # ══════════════════════════════════════════════════════════
    #  CELL 6 — AXA RISK SCORE → A-E LABELS
    # ══════════════════════════════════════════════════════════
    LABEL_FEATURES = ["p95_speed", "harsh_brake_per_100km",
                      "mean_accel_p95", "speed_std_between_trips"]
    AXA_WEIGHTS    = {"p95_speed": 0.30, "harsh_brake_per_100km": 0.30,
                      "mean_accel_p95": 0.20, "speed_std_between_trips": 0.20}

    df_label = imei_summary[["imei"] + LABEL_FEATURES].copy()
    df_label = df_label[df_label["p95_speed"] > 0].reset_index(drop=True)
    df_label[LABEL_FEATURES] = df_label[LABEL_FEATURES].fillna(0)

    sc_label = MinMaxScaler()
    normed   = pd.DataFrame(
        sc_label.fit_transform(df_label[LABEL_FEATURES]), columns=LABEL_FEATURES)
    df_label["risk_score"] = sum(
        normed[c] * AXA_WEIGHTS[c] for c in LABEL_FEATURES)
    df_label["grade"], bin_edges = pd.qcut(
        df_label["risk_score"], q=5,
        labels=["A", "B", "C", "D", "E"],
        retbins=True, duplicates="drop",
    )
    log(f"AXA grade distribution:\n{df_label['grade'].value_counts().sort_index()}")
    df_label.to_csv(GRADE_CSV, index=False)

    # ══════════════════════════════════════════════════════════
    #  CELL 7 — EXTENDED FEATURE MATRIX
    # ══════════════════════════════════════════════════════════
    FEATURES = {
        "A_Exposure"   : ["total_km", "n_trips", "total_duration_min", "avg_trip_distance"],
        "B_Aggression" : ["p95_speed", "mean_accel_p95", "mean_brake_p95",
                          "harsh_brake_per_100km", "harsh_accel_per_100km",
                          "severe_brake_per_100km"],
        "C_Variability": ["speed_std_between_trips", "brake_std_between_trips",
                          "accel_std_between_trips", "duration_std"],
        "D_Context"    : ["night_ratio", "mean_moving_share", "pct_above_120"],
    }
    ALL_FEATURES = [f for grp in FEATURES.values() for f in grp]
    log(f"Total features: {len(ALL_FEATURES)}")

    df_model = (
        imei_summary[["imei"] + ALL_FEATURES]
        .merge(df_label[["imei", "grade"]], on="imei", how="inner")
        .dropna(subset=["grade"])
        .reset_index(drop=True)
    )
    df_model[ALL_FEATURES] = df_model[ALL_FEATURES].fillna(0)

    # ── 3-class remapping ─────────────────────────────────────
    GRADE_MAP = {"A": "Low", "B": "Low", "C": "Medium", "D": "High", "E": "High"}
    df_model["grade"] = df_model["grade"].astype(str).map(GRADE_MAP)
    log(f"3-class remapping applied. Distribution:\n{df_model['grade'].value_counts().sort_index()}")
    log(f"Final driver count: {len(df_model)}")

    # ══════════════════════════════════════════════════════════
    #  PREPARE X and y
    # ══════════════════════════════════════════════════════════
    X_raw      = df_model[ALL_FEATURES].values.astype(np.float32)
    le         = LabelEncoder()
    y          = le.fit_transform(df_model["grade"])
    N_FEATURES = X_raw.shape[1]
    N_CLASSES  = len(le.classes_)
    CLASS_NAMES = list(le.classes_)
    GRADE_LABELS = CLASS_NAMES

    log(f"X shape : {X_raw.shape}  Classes: {le.classes_}  Per-class: {np.bincount(y)}")

    # ══════════════════════════════════════════════════════════
    #  MODEL / CV HELPERS
    # ══════════════════════════════════════════════════════════
    N_SPLITS   = 10
    MAX_EPOCHS = 1000
    BATCH_SIZE = 32

    ES       = keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=80,
        restore_best_weights=True, verbose=0)
    LR_REDUCE = keras.callbacks.ReduceLROnPlateau(
        monitor="val_accuracy", factor=0.5,
        patience=30, min_lr=1e-5, verbose=0)

    def rbf_activation(x):
        return K.exp(-K.square(x))

    def build_cnn(cnn_act="relu", fc_act="linear",
                  filters_1=32, filters_2=64, kernel_size=3,
                  dropout=0.3, dense_units=64, lr=1e-3):
        inp = keras.Input(shape=(N_FEATURES, 1))
        x = layers.Conv1D(filters_1, kernel_size=kernel_size,
                          padding="same", activation=None, name="conv1")(inp)
        x = layers.BatchNormalization()(x)
        x = layers.Activation(cnn_act)(x)
        x = layers.MaxPooling1D(pool_size=2, name="pool1")(x)
        x = layers.Conv1D(filters_2, kernel_size=kernel_size,
                          padding="same", activation=None, name="conv2")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation(cnn_act)(x)
        x = layers.Flatten(name="flatten")(x)
        x = layers.Dropout(dropout, name="dropout")(x)
        if fc_act == "rbf":
            x = layers.Dense(dense_units,
                kernel_initializer=keras.initializers.TruncatedNormal(stddev=0.01),
                kernel_regularizer=regularizers.l2(1e-4), name="fc")(x)
            x = layers.Lambda(rbf_activation, name="rbf_act")(x)
        else:
            x = layers.Dense(dense_units, activation=fc_act,
                kernel_regularizer=regularizers.l2(1e-4), name="fc")(x)
        out = layers.Dense(N_CLASSES, activation="softmax", name="softmax")(x)
        m   = keras.Model(inp, out)
        m.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return m

    def augment(X, y_arr, noise_std=0.02, copies=2):
        parts_X, parts_y = [X], [y_arr]
        for _ in range(copies):
            noise = np.random.normal(0, noise_std, X.shape).astype(np.float32)
            parts_X.append(np.clip(X + noise, 0, 1))
            parts_y.append(y_arr)
        return np.vstack(parts_X), np.concatenate(parts_y)

    def cv_cnn_softmax(cnn_act="relu", fc_act="linear", label="",
                       collect_preds=False, collect_history=False):
        if not label:
            label = f"CNN-Softmax {cnn_act}+{fc_act}"
        log(f"\n[{label}]")
        _t0 = time.time()
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        accs, all_true, all_pred, fold_histories = [], [], [], []
        for fold, (tr, te) in enumerate(skf.split(X_raw, y)):
            np.random.seed(SEED + fold)
            tf.random.set_seed(SEED + fold)
            sc    = MinMaxScaler()
            Xtr_s = sc.fit_transform(X_raw[tr]).astype(np.float32)
            Xte_s = sc.transform(X_raw[te]).astype(np.float32)
            Xtr_aug, ytr_aug = augment(Xtr_s, y[tr])
            m = build_cnn(cnn_act=cnn_act, fc_act=fc_act)
            hist = m.fit(
                Xtr_aug.reshape(-1, N_FEATURES, 1), ytr_aug,
                validation_split=0.10, epochs=MAX_EPOCHS,
                batch_size=BATCH_SIZE, callbacks=[ES, LR_REDUCE], verbose=0,
            )
            if collect_history:
                fold_histories.append(hist.history["val_accuracy"])
            preds = np.argmax(
                m.predict(Xte_s.reshape(-1, N_FEATURES, 1), verbose=0), axis=1)
            acc = round(accuracy_score(y[te], preds), 3)
            accs.append(acc)
            if collect_preds:
                all_true.extend(y[te]); all_pred.extend(preds)
            log(f"  Fold {fold+1:2d}: {acc:.3f}")
            K.clear_session()
        _elapsed = time.time() - _t0
        TIMING[label] = _elapsed
        log(f"  -- Average: {np.mean(accs):.3f}  Time: {_elapsed:.1f}s ({_elapsed/60:.1f} min)")
        if collect_preds and collect_history:
            return accs, np.array(all_true), np.array(all_pred), fold_histories
        if collect_preds:
            return accs, np.array(all_true), np.array(all_pred)
        if collect_history:
            return accs, fold_histories
        return accs

    def cv_svm(collect_preds=False):
        log("\n[SVM - RBF kernel]")
        _t0 = time.time()
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        accs, all_true, all_pred = [], [], []
        for fold, (tr, te) in enumerate(skf.split(X_raw, y)):
            np.random.seed(SEED + fold)
            sc  = MinMaxScaler()
            clf = SVC(kernel="rbf", random_state=SEED)
            clf.fit(sc.fit_transform(X_raw[tr]), y[tr])
            preds = clf.predict(sc.transform(X_raw[te]))
            acc   = round(accuracy_score(y[te], preds), 3)
            accs.append(acc)
            if collect_preds:
                all_true.extend(y[te]); all_pred.extend(preds)
            log(f"  Fold {fold+1:2d}: {acc:.3f}")
        _elapsed = time.time() - _t0
        TIMING["SVM"] = _elapsed
        log(f"  -- Average: {np.mean(accs):.3f}  Time: {_elapsed:.1f}s")
        if collect_preds:
            return accs, np.array(all_true), np.array(all_pred)
        return accs

    def _make_xgb(use_gpu=False):
        """Return an XGBClassifier with explicit CPU or GPU params."""
        params = dict(
            n_estimators=200, learning_rate=0.1,
            max_depth=4, eval_metric="mlogloss",
            random_state=SEED, verbosity=0,
        )
        if use_gpu:
            params["device"]      = "cuda"
            params["tree_method"] = "hist"
        else:
            params["device"]      = "cpu"
            params["tree_method"] = "hist"
        return XGBClassifier(**params)

    def cv_xgboost(collect_preds=False):
        if not XGBOOST_AVAILABLE:
            log("\n[XGBoost - standalone]  SKIPPED (not installed)")
            nans = [float("nan")] * N_SPLITS
            if collect_preds:
                return nans, np.array([]), np.array([])
            return nans

        log("\n[XGBoost - standalone]")
        if not ENABLE_XGBOOST_GPU:
            log("  (CPU-only mode; set ENABLE_XGBOOST_GPU=1 to allow GPU)")
        _t0 = time.time()
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        accs, all_true, all_pred = [], [], []
        for fold, (tr, te) in enumerate(skf.split(X_raw, y)):
            np.random.seed(SEED + fold)
            sc = MinMaxScaler()
            try:
                clf = _make_xgb(use_gpu=bool(ENABLE_XGBOOST_GPU))
                clf.fit(sc.fit_transform(X_raw[tr]), y[tr])
                preds = clf.predict(sc.transform(X_raw[te]))
                acc   = round(accuracy_score(y[te], preds), 3)
            except Exception as e:
                log(f"  Fold {fold+1:2d}: XGBoost ERROR — {e} → NaN")
                acc   = float("nan")
                preds = np.full(len(te), -1)
            accs.append(acc)
            if collect_preds:
                all_true.extend(y[te]); all_pred.extend(preds)
            log(f"  Fold {fold+1:2d}: {acc}")
        _elapsed = time.time() - _t0
        TIMING["XGBoost"] = _elapsed
        valid = [a for a in accs if not np.isnan(a)]
        log(f"  -- Average: {np.nanmean(accs):.3f}  Time: {_elapsed:.1f}s"
            + ("" if len(valid) == N_SPLITS else f"  ({N_SPLITS-len(valid)} folds failed)"))
        if collect_preds:
            return accs, np.array(all_true), np.array(all_pred)
        return accs

    def cv_shared_hybrid(cnn_act="relu", k_knn=5, n_rf=200,
                         filters_1=32, filters_2=64, kernel_size=3,
                         dropout=0.3, dense_units=64, lr=1e-3):
        log(f"\n[Shared CNN Extractor  cnn_act={cnn_act}]")
        log(f"  SVM(RBF) + RF(n={n_rf},n_jobs={RF_NJOBS}) + kNN(k={k_knn}) + XGBoost(CPU)")
        _t0 = time.time()
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        res = {k: {"accs": [], "true": [], "pred": []}
               for k in ["cnn_svm", "cnn_rf", "cnn_knn", "cnn_xgb"]}

        for fold, (tr, te) in enumerate(skf.split(X_raw, y)):
            np.random.seed(SEED + fold)
            tf.random.set_seed(SEED + fold)
            sc        = MinMaxScaler()
            Xtr_s     = sc.fit_transform(X_raw[tr]).astype(np.float32)
            Xte_s     = sc.transform(X_raw[te]).astype(np.float32)
            Xtr_aug, ytr_aug = augment(Xtr_s, y[tr])
            Xtr_aug_r = Xtr_aug.reshape(-1, N_FEATURES, 1)
            Xtr_r     = Xtr_s.reshape(-1, N_FEATURES, 1)
            Xte_r     = Xte_s.reshape(-1, N_FEATURES, 1)

            cnn = build_cnn(cnn_act=cnn_act, fc_act="relu",
                            filters_1=filters_1, filters_2=filters_2,
                            kernel_size=kernel_size, dropout=dropout,
                            dense_units=dense_units, lr=lr)
            cnn.fit(Xtr_aug_r, ytr_aug, validation_split=0.10,
                    epochs=500, batch_size=BATCH_SIZE,
                    callbacks=[ES, LR_REDUCE], verbose=0)
            ext = keras.Model(inputs=cnn.input,
                              outputs=cnn.get_layer("fc").output)
            Ftr = ext(Xtr_r, training=False).numpy()
            Fte = ext(Xte_r, training=False).numpy()
            K.clear_session()

            clfs = {
                "cnn_svm": SVC(kernel="rbf", random_state=SEED),
                "cnn_rf" : RandomForestClassifier(
                    n_estimators=n_rf, random_state=SEED, n_jobs=RF_NJOBS),
                "cnn_knn": KNeighborsClassifier(n_neighbors=k_knn),
            }

            fold_accs = {}
            for name, clf in clfs.items():
                clf.fit(Ftr, y[tr])
                preds = clf.predict(Fte)
                acc   = round(accuracy_score(y[te], preds), 3)
                res[name]["accs"].append(acc)
                res[name]["true"].extend(y[te])
                res[name]["pred"].extend(preds)
                fold_accs[name] = acc

            # XGBoost hybrid (CPU-only unless flag set)
            xgb_acc = float("nan")
            if XGBOOST_AVAILABLE:
                try:
                    xgb_clf = _make_xgb(use_gpu=bool(ENABLE_XGBOOST_GPU))
                    xgb_clf.fit(Ftr, y[tr])
                    xgb_preds = xgb_clf.predict(Fte)
                    xgb_acc   = round(accuracy_score(y[te], xgb_preds), 3)
                    res["cnn_xgb"]["true"].extend(y[te])
                    res["cnn_xgb"]["pred"].extend(xgb_preds)
                except Exception as e:
                    log(f"  Fold {fold+1} cnn_xgb ERROR: {e}")
                    xgb_preds = np.full(len(te), -1)
                    res["cnn_xgb"]["true"].extend(y[te])
                    res["cnn_xgb"]["pred"].extend(xgb_preds)
            else:
                res["cnn_xgb"]["true"].extend(y[te])
                res["cnn_xgb"]["pred"].extend(np.full(len(te), -1))
            res["cnn_xgb"]["accs"].append(xgb_acc)
            fold_accs["cnn_xgb"] = xgb_acc

            log(f"  Fold {fold+1:2d}: "
                f"SVM={fold_accs['cnn_svm']:.3f}  "
                f"RF={fold_accs['cnn_rf']:.3f}  "
                f"kNN={fold_accs['cnn_knn']:.3f}  "
                f"XGB={fold_accs['cnn_xgb']}")

        _elapsed = time.time() - _t0
        TIMING["Shared_CNN_hybrid"] = _elapsed
        log(f"  -- Hybrid total: {_elapsed:.1f}s ({_elapsed/60:.1f} min)")
        for name in res:
            res[name]["true"] = np.array(res[name]["true"])
            res[name]["pred"] = np.array(res[name]["pred"])
            log(f"  -- {name} avg: {np.nanmean(res[name]['accs']):.3f}")
        return res

    def make_table(fold_results, title):
        df_t = pd.DataFrame({"Data set": list(range(1, N_SPLITS + 1))})
        for col, vals in fold_results.items():
            df_t[col] = vals
        avg = {"Data set": "Average accuracy"}
        for col, vals in fold_results.items():
            avg[col] = round(np.nanmean(vals), 3)
        df_t = pd.concat([df_t, pd.DataFrame([avg])], ignore_index=True)
        log(f"\n{'='*65}\n{title}\n{'='*65}")
        log(df_t.to_string(index=False))
        return df_t

    def _accs(R, k):
        v = R[k]
        return v[0] if isinstance(v, tuple) else v

    # ══════════════════════════════════════════════════════════
    #  BASELINE CNN RUNS
    # ══════════════════════════════════════════════════════════
    log("\n=== Tab.3  CNN ACTIVATION COMPARISON ===")
    log_nvidia_smi("before CNN baseline")
    R = {}
    H = {}

    R["cnn_relu"],    H["relu"]    = cv_cnn_softmax(
        "relu",    "relu",    label="CNN reLU",    collect_history=True)
    R["cnn_sigmoid"], H["sigmoid"] = cv_cnn_softmax(
        "sigmoid", "sigmoid", label="CNN Sigmoid", collect_history=True)
    R["cnn_tanh"],    H["tanh"]    = cv_cnn_softmax(
        "tanh",    "tanh",    label="CNN Tanh",    collect_history=True)

    log("\n=== Tab.5  CNN-SOFTMAX FC LAYER ===")
    R["cnn_relu_linear"] = cv_cnn_softmax(
        "relu", "linear", label="CNN-Softmax reLU+Linear", collect_preds=True)
    R["cnn_relu_rbf"]    = cv_cnn_softmax(
        "relu", "rbf",    label="CNN-Softmax reLU+RBF")

    log("\n=== BASELINES (SVM / XGBoost) ===")
    R["svm"]     = cv_svm(collect_preds=True)
    R["xgboost"] = cv_xgboost(collect_preds=True)

    log("\n=== SHARED CNN EXTRACTOR ===")
    hybrid = cv_shared_hybrid(cnn_act="relu", k_knn=5, n_rf=200)
    R["cnn_svm"] = (hybrid["cnn_svm"]["accs"],
                    hybrid["cnn_svm"]["true"], hybrid["cnn_svm"]["pred"])
    R["cnn_rf"]  = (hybrid["cnn_rf"]["accs"],
                    hybrid["cnn_rf"]["true"],  hybrid["cnn_rf"]["pred"])
    R["cnn_knn"] = (hybrid["cnn_knn"]["accs"],
                    hybrid["cnn_knn"]["true"], hybrid["cnn_knn"]["pred"])
    R["cnn_xgb"] = (hybrid["cnn_xgb"]["accs"],
                    hybrid["cnn_xgb"]["true"], hybrid["cnn_xgb"]["pred"])

    log("\n=== CLASSIFIER BLOCK COMPLETE ===")
    for k in ["cnn_relu","cnn_sigmoid","cnn_tanh","cnn_relu_linear","cnn_relu_rbf",
              "svm","xgboost","cnn_svm","cnn_rf","cnn_knn","cnn_xgb"]:
        log(f"  {k:<22} avg={np.nanmean(_accs(R, k)):.3f}")

    # ══════════════════════════════════════════════════════════
    #  TABLES 3, 5, 8
    # ══════════════════════════════════════════════════════════
    tab3 = make_table(
        {"Accuracy (reLU)"   : _accs(R, "cnn_relu"),
         "Accuracy (Sigmoid)": _accs(R, "cnn_sigmoid"),
         "Accuracy (Tanh)"   : _accs(R, "cnn_tanh")},
        title="Tab. 3  CNN accuracy: reLU vs Sigmoid vs Tanh",
    )

    tab5 = make_table(
        {"Accuracy (Linear)": _accs(R, "cnn_relu_linear"),
         "Accuracy (RBF)"   : _accs(R, "cnn_relu_rbf")},
        title="Tab. 5  CNN-Softmax accuracy when CNN activation = reLU",
    )

    tab8 = make_table(
        {"CNN"        : _accs(R, "cnn_relu"),
         "CNN-Softmax": _accs(R, "cnn_relu_linear"),
         "SVM"        : _accs(R, "svm"),
         "XGBoost"    : _accs(R, "xgboost"),
         "CNN-SVM"    : _accs(R, "cnn_svm"),
         "CNN-RF"     : _accs(R, "cnn_rf"),
         "CNN-kNN"    : _accs(R, "cnn_knn"),
         "CNN-XGBoost": _accs(R, "cnn_xgb")},
        title="Tab. 8  Accuracy of user driving behaviour judgement",
    )

    # ══════════════════════════════════════════════════════════
    #  ANALYSIS — CONFUSION MATRICES, F1, ACTIVATION CHART
    # ══════════════════════════════════════════════════════════
    def _preds(k):
        return R[k][1], R[k][2]

    cm_models = [
        ("SVM",                     "svm"),
        ("XGBoost",                 "xgboost"),
        ("CNN-SVM",                 "cnn_svm"),
        ("CNN-RF",                  "cnn_rf"),
        ("CNN-kNN",                 "cnn_knn"),
        ("CNN-XGBoost",             "cnn_xgb"),
        ("CNN-Softmax\n(reLU+Lin)", "cnn_relu_linear"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(28, 12))
    fig.suptitle("Confusion Matrices — 10-Fold Aggregated Predictions",
                 fontsize=13, fontweight="bold")
    for ax, (name, key) in zip(axes.flatten(), cm_models):
        y_t, y_p = _preds(key)
        valid_mask = (y_p != -1)
        if valid_mask.sum() == 0:
            ax.set_title(f"{name}\n(skipped)")
            ax.axis("off")
            continue
        cm_n = confusion_matrix(y_t[valid_mask], y_p[valid_mask]).astype(float)
        row_sums = cm_n.sum(axis=1, keepdims=True)
        cm_n = np.divide(cm_n, row_sums, where=row_sums > 0)
        sns.heatmap(cm_n, annot=True, fmt=".2f",
                    xticklabels=GRADE_LABELS, yticklabels=GRADE_LABELS,
                    cmap="Blues", ax=ax, vmin=0, vmax=1, linewidths=0.5)
        acc_val = accuracy_score(y_t[valid_mask], y_p[valid_mask])
        ax.set_title(f"{name}\nAcc={acc_val:.3f}",
                     fontweight="bold", fontsize=10)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()
    log(f"Saved: {OUTPUT_DIR}/confusion_matrices.png")

    f1_records = []
    for name, key in cm_models:
        y_t, y_p = _preds(key)
        valid_mask = (y_p != -1)
        if valid_mask.sum() == 0:
            row = {"Model": name.replace("\n", " ")}
            for g in GRADE_LABELS:
                row[f"F1-{g}"] = float("nan")
            row["Macro F1"] = float("nan"); row["Weighted F1"] = float("nan")
            f1_records.append(row); continue
        f1_per = f1_score(y_t[valid_mask], y_p[valid_mask], average=None,
                          labels=list(range(len(GRADE_LABELS))))
        row = {"Model": name.replace("\n", " ")}
        for i, g in enumerate(GRADE_LABELS):
            row[f"F1-{g}"] = round(f1_per[i], 3) if i < len(f1_per) else float("nan")
        row["Macro F1"]    = round(f1_score(y_t[valid_mask], y_p[valid_mask], average="macro"), 3)
        row["Weighted F1"] = round(f1_score(y_t[valid_mask], y_p[valid_mask], average="weighted"), 3)
        f1_records.append(row)
        log(f"\n{name.replace(chr(10),' ')}")
        log(classification_report(y_t[valid_mask], y_p[valid_mask],
                                  target_names=GRADE_LABELS, digits=3))

    f1_df = pd.DataFrame(f1_records)
    f1_df.to_csv(f"{OUTPUT_DIR}/f1_scores_per_grade.csv", index=False)

    f1_cols = [f"F1-{g}" for g in GRADE_LABELS]
    fig, ax = plt.subplots(figsize=(10, 4))
    plot_data = f1_df.set_index("Model")[f1_cols].astype(float)
    sns.heatmap(plot_data, annot=True, fmt=".3f",
                cmap="RdYlGn", vmin=0, vmax=1,
                linewidths=0.5, ax=ax)
    ax.set_title("Per-Grade F1 Score by Model", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/f1_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    log(f"Saved: {OUTPUT_DIR}/f1_heatmap.png")

    act_data = {
        "CNN reLU"       : (np.nanmean(_accs(R, "cnn_relu")),        "#2ecc71"),
        "CNN Sigmoid"    : (np.nanmean(_accs(R, "cnn_sigmoid")),     "#e74c3c"),
        "CNN Tanh"       : (np.nanmean(_accs(R, "cnn_tanh")),        "#3498db"),
        "SM reLU+Linear" : (np.nanmean(_accs(R, "cnn_relu_linear")), "#27ae60"),
        "SM reLU+RBF"    : (np.nanmean(_accs(R, "cnn_relu_rbf")),    "#e67e22"),
    }
    labels_a = list(act_data.keys())
    vals_a   = [act_data[k][0] for k in labels_a]
    cols_a   = [act_data[k][1] for k in labels_a]
    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.bar(labels_a, vals_a, color=cols_a, edgecolor="white")
    for bar, v in zip(bars, vals_a):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.008,
                f"{v:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    baseline = round(1/N_CLASSES, 3)
    ax.axhline(baseline, color="gray", linestyle="--", linewidth=1, alpha=0.6,
               label=f"Random baseline (1/{N_CLASSES}={baseline})")
    ax.set_ylim(0, 0.8)
    ax.set_title("Activation Function Comparison", fontweight="bold", fontsize=12)
    ax.set_ylabel("Avg 10-Fold Accuracy")
    ax.set_xticklabels(labels_a, rotation=15, ha="right", fontsize=10)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/activation_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    log(f"Saved: {OUTPUT_DIR}/activation_comparison.png")

    def avg_history(fold_curves):
        max_len = max(len(c) for c in fold_curves)
        padded  = [c + [c[-1]] * (max_len - len(c)) for c in fold_curves]
        return np.mean(padded, axis=0)

    if H:
        fig, ax = plt.subplots(figsize=(10, 5))
        for key, label_h, color in [
            ("relu",    "CNN reLU",    "#2ecc71"),
            ("sigmoid", "CNN Sigmoid", "#e74c3c"),
            ("tanh",    "CNN Tanh",    "#3498db"),
        ]:
            if key in H:
                avg = avg_history(H[key])
                ax.plot(range(1, len(avg)+1), avg,
                        label=label_h, color=color, linewidth=2)
        bl = round(1/N_CLASSES, 3)
        ax.axhline(bl, color="gray", linestyle="--", linewidth=1, alpha=0.7,
                   label=f"Random baseline (1/{N_CLASSES}={bl})")
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel("Avg Val Accuracy (10 folds)", fontsize=11)
        ax.set_title("CNN Activation Functions — Val Accuracy vs Epoch",
                     fontsize=12, fontweight="bold")
        ax.legend(fontsize=10); ax.set_ylim(0, 1.05); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/training_curves_activation.png",
                    dpi=150, bbox_inches="tight")
        plt.close()
        log(f"Saved: {OUTPUT_DIR}/training_curves_activation.png")

    # ══════════════════════════════════════════════════════════
    #  SUMMARY DASHBOARD
    # ══════════════════════════════════════════════════════════
    summary = pd.DataFrame({
        "Model": [
            "CNN (reLU)","CNN (Sigmoid)","CNN (Tanh)",
            "CNN-Softmax reLU+Linear","CNN-Softmax reLU+RBF",
            "SVM","XGBoost","CNN-SVM","CNN-RF","CNN-kNN","CNN-XGBoost",
        ],
        "Avg Acc": [
            round(np.nanmean(_accs(R, "cnn_relu")),        3),
            round(np.nanmean(_accs(R, "cnn_sigmoid")),     3),
            round(np.nanmean(_accs(R, "cnn_tanh")),        3),
            round(np.nanmean(_accs(R, "cnn_relu_linear")), 3),
            round(np.nanmean(_accs(R, "cnn_relu_rbf")),    3),
            round(np.nanmean(_accs(R, "svm")),             3),
            round(np.nanmean(_accs(R, "xgboost")),         3),
            round(np.nanmean(_accs(R, "cnn_svm")),         3),
            round(np.nanmean(_accs(R, "cnn_rf")),          3),
            round(np.nanmean(_accs(R, "cnn_knn")),         3),
            round(np.nanmean(_accs(R, "cnn_xgb")),         3),
        ],
    }).sort_values("Avg Acc", ascending=False).reset_index(drop=True)

    log(f"\n====  BASELINE SUMMARY  ====")
    log(f"Features: {N_FEATURES}  Drivers: {len(df_model)}  Folds: {N_SPLITS}")
    log(summary.to_string(index=False))
    best_baseline = summary.iloc[0]
    log(f"Best baseline: {best_baseline['Model']}  → {best_baseline['Avg Acc']:.3f}")

    colors_s = ["#e74c3c" if r["Model"] == best_baseline["Model"] else "#3498db"
                for _, r in summary.iterrows()]
    fig, ax = plt.subplots(figsize=(14, 5))
    bars = ax.bar(summary["Model"], summary["Avg Acc"],
                  color=colors_s, edgecolor="white", linewidth=0.8)
    for bar, acc in zip(bars, summary["Avg Acc"]):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                f"{acc:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    baseline_r = round(1/N_CLASSES, 3)
    ax.axhline(baseline_r, color="gray", linestyle=":", linewidth=1, alpha=0.7)
    ax.axhline(summary["Avg Acc"].max(), color="red", linestyle="--",
               linewidth=1, alpha=0.5)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Average 10-Fold Accuracy")
    ax.set_title(f"UBI Driver Classification | {N_FEATURES} features, "
                 f"{len(df_model)} drivers", fontsize=12, fontweight="bold")
    ax.set_xticklabels(summary["Model"], rotation=30, ha="right", fontsize=9)
    ax.legend(handles=[
        mpatches.Patch(color="#e74c3c", label="Best model"),
        mpatches.Patch(color="#3498db", label="Other models"),
        mpatches.Patch(color="gray",    label=f"Random baseline (1/{N_CLASSES}={baseline_r})"),
    ], fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/model_comparison_final.png",
                dpi=150, bbox_inches="tight")
    plt.close()
    log(f"Saved: {OUTPUT_DIR}/model_comparison_final.png")

    tab3.to_csv(f"{OUTPUT_DIR}/table3_activation_comparison.csv", index=False)
    tab5.to_csv(f"{OUTPUT_DIR}/table5_cnnsoftmax_relu.csv",        index=False)
    tab8.to_csv(f"{OUTPUT_DIR}/table8_full_comparison.csv",        index=False)
    summary.to_csv(f"{OUTPUT_DIR}/summary_baseline.csv",           index=False)
    log("Baseline CSVs saved.")

    # ══════════════════════════════════════════════════════════
    #  PSO HYPERPARAMETER SEARCH
    #  30 particles × 300 iterations, patience=100
    # ══════════════════════════════════════════════════════════
    log("\n" + "="*60)
    log("PSO HYPERPARAMETER SEARCH")
    log("="*60)
    log_nvidia_smi("before PSO")

    PSO_SEARCH_FOLDS = 3
    PSO_PARTICLES    = 30
    PSO_ITERATIONS   = 300
    PSO_W_COEF       = 0.7
    PSO_C1           = 1.5
    PSO_C2           = 1.5
    PSO_PATIENCE     = 100

    PSO_SPACE = [
        [16, 32, 64, 128],         # filters_1
        [64, 128, 256],            # filters_2
        [3, 5],                    # kernel_size
        [0.1, 0.2, 0.3, 0.5],     # dropout
        [64, 128, 256],            # dense_units
        [1e-4, 5e-4, 1e-3, 5e-3], # lr
    ]
    PARAM_NAMES = ["filters_1","filters_2","kernel_size",
                   "dropout","dense_units","lr"]
    N_DIMS = len(PSO_SPACE)

    def snap(position):
        return [PSO_SPACE[d][int(np.clip(round(position[d]), 0,
                                         len(PSO_SPACE[d])-1))]
                for d in range(N_DIMS)]

    # Sequential fallback (runs in parent process, uses parent's TF)
    def pso_objective_sequential(params):
        f1v, f2v, ks, dr, du, lr_val = params
        skf   = StratifiedKFold(n_splits=PSO_SEARCH_FOLDS,
                                shuffle=True, random_state=SEED)
        accs  = []
        for fold_i, (tr, te) in enumerate(skf.split(X_raw, y)):
            np.random.seed(SEED + fold_i)
            tf.random.set_seed(SEED + fold_i)
            sc    = MinMaxScaler()
            Xtr_s = sc.fit_transform(X_raw[tr]).astype(np.float32)
            Xte_s = sc.transform(X_raw[te]).astype(np.float32)
            Xtr_aug, ytr_aug = augment(Xtr_s, y[tr])
            cnn = build_cnn(cnn_act="relu", fc_act="relu",
                            filters_1=int(f1v), filters_2=int(f2v),
                            kernel_size=int(ks), dropout=dr,
                            dense_units=int(du), lr=lr_val)
            cnn.fit(Xtr_aug.reshape(-1, N_FEATURES, 1), ytr_aug,
                    validation_split=0.10, epochs=300,
                    batch_size=BATCH_SIZE, callbacks=[ES, LR_REDUCE], verbose=0)
            preds = np.argmax(
                cnn.predict(Xte_s.reshape(-1, N_FEATURES, 1), verbose=0), axis=1)
            accs.append(accuracy_score(y[te], preds))
            K.clear_session()
        return float(np.mean(accs))

    # ── Checkpoint load ────────────────────────────────────────
    def save_pso_checkpoint(state):
        with open(PSO_CKPT_PATH, "wb") as f:
            pickle.dump(state, f)

    def load_pso_checkpoint():
        if (not FORCE_FRESH_PSO) and os.path.exists(PSO_CKPT_PATH):
            with open(PSO_CKPT_PATH, "rb") as f:
                return pickle.load(f)
        return None

    random.seed(SEED); np.random.seed(SEED)
    ckpt = load_pso_checkpoint()

    if ckpt is not None:
        positions   = ckpt["positions"]
        velocities  = ckpt["velocities"]
        pbest_pos   = ckpt["pbest_pos"]
        pbest_val   = ckpt["pbest_val"]
        gbest_pos   = ckpt["gbest_pos"]
        gbest_val   = ckpt["gbest_val"]
        pso_particle_log = ckpt.get("pso_particle_log", [])
        pso_iter_log     = ckpt.get("pso_iter_log",     [])
        start_iter  = ckpt["next_iter"]
        _no_improve = ckpt.get("no_improve", 0)
        _prev_best  = ckpt.get("prev_best", gbest_val)
        _pso_start  = time.time() - ckpt.get("elapsed_seconds", 0)
        random.setstate(ckpt["random_state"])
        np.random.set_state(ckpt["numpy_random_state"])
        log(f"Resuming PSO from checkpoint: iter {start_iter+1}/{PSO_ITERATIONS}, "
            f"best={gbest_val:.4f}")
    else:
        positions  = [[random.randint(0, len(PSO_SPACE[d])-1)
                        for d in range(N_DIMS)]
                       for _ in range(PSO_PARTICLES)]
        velocities = [[random.uniform(-1, 1) for _ in range(N_DIMS)]
                       for _ in range(PSO_PARTICLES)]
        pbest_pos  = [p[:] for p in positions]
        pbest_val  = [-np.inf] * PSO_PARTICLES
        gbest_pos  = None
        gbest_val  = -np.inf
        pso_particle_log = []
        pso_iter_log     = []
        start_iter  = 0
        _pso_start  = time.time()
        _no_improve = 0
        _prev_best  = -np.inf
        log("Starting fresh PSO search")

    log(f"PSO: {PSO_PARTICLES} particles × {PSO_ITERATIONS} iters, patience={PSO_PATIENCE}")
    log(f"Parallel GPU mode : {bool(PSO_PARALLEL_GPU)}")
    log(f"GPU IDs for workers: {PSO_GPU_IDS}")
    log(f"Each eval: {PSO_SEARCH_FOLDS}-fold CV")
    log(f"Total planned evals: {PSO_PARTICLES * PSO_ITERATIONS}")
    log(f"Checkpoint path: {PSO_CKPT_PATH}")

    # ── Build worker pool (if parallel mode) ──────────────────
    pso_pool = None
    if PSO_PARALLEL_GPU and len(_parent_gpus) > 0:
        log(f"Creating spawn worker pool: {len(PSO_GPU_IDS)} workers…")
        try:
            _spawn_ctx  = mp.get_context("spawn")
            _gpu_q      = _spawn_ctx.Queue()
            for _gid in PSO_GPU_IDS:
                _gpu_q.put(_gid)

            _shared_data = {
                "X_raw":           X_raw,
                "y":               y,
                "N_FEATURES":      N_FEATURES,
                "N_CLASSES":       N_CLASSES,
                "SEED":            SEED,
                "PSO_SEARCH_FOLDS":PSO_SEARCH_FOLDS,
                "BATCH_SIZE":      BATCH_SIZE,
            }

            pso_pool = _spawn_ctx.Pool(
                processes=len(PSO_GPU_IDS),
                initializer=_pso_worker_init,
                initargs=(_gpu_q, _shared_data),
            )
            log(f"Worker pool ready ({len(PSO_GPU_IDS)} workers).")
        except Exception as _pe:
            log(f"WARNING: Failed to create worker pool: {_pe}")
            log("Falling back to sequential PSO evaluation.")
            pso_pool = None
    else:
        if PSO_PARALLEL_GPU and len(_parent_gpus) == 0:
            log("WARNING: PSO_PARALLEL_GPU=1 but no GPUs visible — using sequential mode.")

    # ── PSO main loop ─────────────────────────────────────────
    try:
        for it in range(start_iter, PSO_ITERATIONS):
            _iter_start = time.time()
            log(f"\n=== PSO Iteration {it+1}/{PSO_ITERATIONS} "
                f"(no_improve={_no_improve}/{PSO_PATIENCE}) ===")
            log(f"  gbest so far: {gbest_val:.4f}")

            if pso_pool is not None:
                # ── Parallel evaluation ────────────────────────
                tasks = [
                    (p, snap(positions[p]), time.time())
                    for p in range(PSO_PARTICLES)
                ]
                iter_results = pso_pool.map(_pso_worker_task, tasks)
                # iter_results is ordered by particle index (pool.map preserves order)
                for res in iter_results:
                    p       = res["particle_idx"]
                    val     = res["mean_acc"]
                    gpu_id  = res["gpu_id"]
                    params  = res["params"]
                    msg = (f"  Particle {p+1:2d}/{PSO_PARTICLES}: "
                           f"{dict(zip(PARAM_NAMES, params))} "
                           f"→ acc={val:.4f}  GPU={gpu_id}  "
                           f"({res['elapsed_s']:.0f}s)")
                    log(msg)
                    if val > pbest_val[p]:
                        pbest_val[p] = val
                        pbest_pos[p] = positions[p][:]
                    if val > gbest_val:
                        gbest_val = val
                        gbest_pos = positions[p][:]
                    pso_particle_log.append({
                        "iteration":  it + 1,
                        "particle":   p + 1,
                        "filters_1":  params[0],
                        "filters_2":  params[1],
                        "kernel_size":params[2],
                        "dropout":    params[3],
                        "dense_units":params[4],
                        "lr":         params[5],
                        "fold_accs":  str(res["fold_accs"]),
                        "mean_acc":   round(val, 4),
                        "gpu_id":     gpu_id,
                        "elapsed_s":  round(res["elapsed_s"], 1),
                        "gbest_so_far": round(gbest_val, 4),
                    })
            else:
                # ── Sequential evaluation (fallback) ───────────
                for p in range(PSO_PARTICLES):
                    params = snap(positions[p])
                    _pt0   = time.time()
                    val    = pso_objective_sequential(params)
                    _pt    = time.time() - _pt0
                    msg = (f"  Particle {p+1:2d}/{PSO_PARTICLES}: "
                           f"{dict(zip(PARAM_NAMES, params))} "
                           f"→ acc={val:.4f}  ({_pt:.0f}s)")
                    log(msg)
                    if val > pbest_val[p]:
                        pbest_val[p] = val
                        pbest_pos[p] = positions[p][:]
                    if val > gbest_val:
                        gbest_val = val
                        gbest_pos = positions[p][:]
                    pso_particle_log.append({
                        "iteration":  it + 1,
                        "particle":   p + 1,
                        "filters_1":  params[0],
                        "filters_2":  params[1],
                        "kernel_size":params[2],
                        "dropout":    params[3],
                        "dense_units":params[4],
                        "lr":         params[5],
                        "fold_accs":  "",
                        "mean_acc":   round(val, 4),
                        "gpu_id":     "parent",
                        "elapsed_s":  round(_pt, 1),
                        "gbest_so_far": round(gbest_val, 4),
                    })

            # ── Iteration summary ──────────────────────────────
            _iter_elapsed = time.time() - _iter_start
            best_params_now = dict(zip(PARAM_NAMES, snap(gbest_pos)))
            log(f"  >> Iter {it+1} done: gbest={gbest_val:.4f}  "
                f"iter_time={_iter_elapsed:.0f}s")
            log(f"  >> Best params: {best_params_now}")

            # ETA
            _pso_elapsed   = time.time() - _pso_start
            _done_iters    = it + 1 - start_iter
            _remain_iters  = PSO_ITERATIONS - (it + 1)
            if _done_iters > 0 and _remain_iters > 0:
                _spi = _pso_elapsed / _done_iters
                _eta = _spi * _remain_iters
                _eta_str = (f"{_eta/3600:.1f}h" if _eta > 3600
                            else f"{_eta/60:.0f}min")
                log(f"  ETA: ~{_eta_str} ({_remain_iters} iters "
                    f"@ {_spi:.0f}s/iter)")
            if _no_improve > 0:
                log(f"  Patience: {_no_improve}/{PSO_PATIENCE} — "
                    f"early stop in {PSO_PATIENCE - _no_improve} more iters "
                    f"if no improvement")

            # nvidia-smi snapshot every 10 iterations
            if (it + 1) % 10 == 0:
                log_nvidia_smi(f"PSO iter {it+1}")

            # Early stopping check
            if gbest_val > _prev_best + 0.001:
                _prev_best  = gbest_val
                _no_improve = 0
            else:
                _no_improve += 1

            # Iteration log entry
            pso_iter_log.append({
                "iteration":  it + 1,
                "gbest_val":  round(gbest_val, 4),
                "no_improve": _no_improve,
                "iter_time_s": round(_iter_elapsed, 1),
                "total_elapsed_s": round(time.time() - _pso_start, 1),
                **{f"best_{k}": v
                   for k, v in best_params_now.items()},
            })

            # Save checkpoint and partial CSVs
            save_pso_checkpoint({
                "next_iter":          it + 1,
                "positions":          positions,
                "velocities":         velocities,
                "pbest_pos":          pbest_pos,
                "pbest_val":          pbest_val,
                "gbest_pos":          gbest_pos,
                "gbest_val":          gbest_val,
                "pso_particle_log":   pso_particle_log,
                "pso_iter_log":       pso_iter_log,
                "no_improve":         _no_improve,
                "prev_best":          _prev_best,
                "elapsed_seconds":    time.time() - _pso_start,
                "random_state":       random.getstate(),
                "numpy_random_state": np.random.get_state(),
            })
            pd.DataFrame(pso_particle_log).to_csv(PSO_LOG_CSV, index=False)
            pd.DataFrame(pso_iter_log).to_csv(PSO_ITER_LOG_CSV, index=False)
            log(f"  Checkpoint + logs saved.")

            if _no_improve >= PSO_PATIENCE:
                log(f"\nPSO early stop at iter {it+1} — "
                    f"no improvement for {PSO_PATIENCE} iters.")
                break

            # Update velocities and positions
            for p in range(PSO_PARTICLES):
                for d in range(N_DIMS):
                    r1, r2 = random.random(), random.random()
                    velocities[p][d] = (
                        PSO_W_COEF * velocities[p][d]
                        + PSO_C1 * r1 * (pbest_pos[p][d] - positions[p][d])
                        + PSO_C2 * r2 * (gbest_pos[d]    - positions[p][d])
                    )
                    positions[p][d] = float(np.clip(
                        positions[p][d] + velocities[p][d],
                        0, len(PSO_SPACE[d]) - 1,
                    ))

    finally:
        if pso_pool is not None:
            pso_pool.close()
            pso_pool.join()
            log("Worker pool closed.")

    # ── PSO results ────────────────────────────────────────────
    PSO_BEST   = dict(zip(PARAM_NAMES, snap(gbest_pos)))
    _pso_total = time.time() - _pso_start
    TIMING["PSO_search"] = _pso_total

    log(f"\n=== PSO COMPLETE ===")
    log(f"Best 3-fold accuracy : {gbest_val:.4f}")
    log(f"Best hyperparameters : {PSO_BEST}")
    log(f"Total PSO time       : {_pso_total:.1f}s ({_pso_total/3600:.2f} hours)")
    log_nvidia_smi("after PSO")

    with open(f"{OUTPUT_DIR}/pso_best.json", "w") as f:
        json.dump({
            "best_accuracy":  float(gbest_val),
            "best_params":    PSO_BEST,
            "time_seconds":   float(_pso_total),
            "pso_particles":  PSO_PARTICLES,
            "pso_iterations": PSO_ITERATIONS,
            "pso_patience":   PSO_PATIENCE,
        }, f, indent=2)
    log(f"Saved: {OUTPUT_DIR}/pso_best.json")

    # PSO convergence plot
    if pso_iter_log:
        il_df  = pd.DataFrame(pso_iter_log)
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(il_df["iteration"], il_df["gbest_val"],
                color="#2ecc71", linewidth=2, label="gbest accuracy")
        ax.set_xlabel("PSO Iteration"); ax.set_ylabel("Best 3-fold Accuracy")
        ax.set_title(f"PSO Convergence  ({PSO_PARTICLES} particles, "
                     f"patience={PSO_PATIENCE})",
                     fontsize=12, fontweight="bold")
        ax.legend(); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/pso_convergence.png",
                    dpi=150, bbox_inches="tight")
        plt.close()
        log(f"Saved: {OUTPUT_DIR}/pso_convergence.png")

    # ══════════════════════════════════════════════════════════
    #  PSO-TUNED FINAL EVALUATION (10-fold)
    # ══════════════════════════════════════════════════════════
    log("\n=== PSO-TUNED FINAL EVALUATION (10-fold) ===")
    log(f"PSO best config: {PSO_BEST}")

    R_OPT = {}
    R_OPT["svm"]     = R.get("svm",     cv_svm(collect_preds=True))
    R_OPT["xgboost"] = R.get("xgboost", cv_xgboost(collect_preds=True))

    log("\n=== PSO-TUNED SHARED CNN EXTRACTOR (10-fold) ===")
    hybrid_opt = cv_shared_hybrid(
        cnn_act     = "relu",
        k_knn       = 5,
        n_rf        = 200,
        filters_1   = PSO_BEST["filters_1"],
        filters_2   = PSO_BEST["filters_2"],
        kernel_size = PSO_BEST["kernel_size"],
        dropout     = PSO_BEST["dropout"],
        dense_units = PSO_BEST["dense_units"],
        lr          = PSO_BEST["lr"],
    )
    for k in ["cnn_svm", "cnn_rf", "cnn_knn", "cnn_xgb"]:
        R_OPT[k] = (hybrid_opt[k]["accs"],
                    hybrid_opt[k]["true"],
                    hybrid_opt[k]["pred"])

    log("\n=== PSO-TUNED RESULTS ===")
    for k in ["svm","xgboost","cnn_svm","cnn_rf","cnn_knn","cnn_xgb"]:
        base = np.nanmean(_accs(R, k))
        opt  = np.nanmean(_accs(R_OPT, k))
        log(f"  {k:<14} baseline={base:.3f}  PSO-tuned={opt:.3f}  "
            f"delta={opt-base:+.3f}")

    opt_table = make_table(
        {"SVM"        : _accs(R_OPT, "svm"),
         "XGBoost"    : _accs(R_OPT, "xgboost"),
         "CNN-SVM"    : _accs(R_OPT, "cnn_svm"),
         "CNN-RF"     : _accs(R_OPT, "cnn_rf"),
         "CNN-kNN"    : _accs(R_OPT, "cnn_knn"),
         "CNN-XGBoost": _accs(R_OPT, "cnn_xgb")},
        title="Tab. X  PSO-tuned results (10-fold CV, 3-class)",
    )
    opt_table.to_csv(f"{OUTPUT_DIR}/table_pso_tuned.csv", index=False)
    log(f"Saved: {OUTPUT_DIR}/table_pso_tuned.csv")

    # ── Final timing summary ───────────────────────────────────
    log("\n====  TIMING SUMMARY  ====")
    timing_df = pd.DataFrame([
        {"Model": k, "Time (s)": round(v, 1), "Time (min)": round(v/60, 2)}
        for k, v in TIMING.items()
    ]).sort_values("Time (s)", ascending=False)
    log(timing_df.to_string(index=False))
    timing_df.to_csv(f"{OUTPUT_DIR}/timing_summary.csv", index=False)

    log("\n====  ALL DONE  ====")
    log(f"Outputs in: {OUTPUT_DIR}")


# ══════════════════════════════════════════════════════════════
#  ENTRY POINT
#  The `if __name__ == '__main__':` guard is required so that
#  spawned worker processes can import this module to load the
#  worker functions without re-executing the full pipeline.
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    main()
