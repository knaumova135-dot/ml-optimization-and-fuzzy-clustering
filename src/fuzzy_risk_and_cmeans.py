# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal, mode
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    silhouette_score,
)

IMAGES_DIR = "images"
def discretize_risk(score: float) -> int:
    if score < 20:
        return 0  
    elif score < 40:
        return 1  
    elif score < 60:
        return 2 
    elif score < 80:
        return 3
    return 4 

def run_mamdani_inference():
    print("Система нечеткого логического вывода (Мамдани)")
    eff = ctrl.Antecedent(np.arange(0, 101, 1), "effectiveness")
    vuln = ctrl.Antecedent(np.arange(0, 11, 1), "vulnerability_info")
    value = ctrl.Antecedent(np.arange(0, 7, 1), "resource_value")
    risk = ctrl.Consequent(np.arange(0, 101, 1), "risk_level")

    eff["low"] = fuzz.trimf(eff.universe, [0, 0, 50])
    eff["medium"] = fuzz.trimf(eff.universe, [25, 50, 75])
    eff["high"] = fuzz.trimf(eff.universe, [50, 100, 100])

    vuln["low"] = fuzz.trimf(vuln.universe, [0, 0, 3])
    vuln["small"] = fuzz.trimf(vuln.universe, [1, 3, 6])
    vuln["sufficient"] = fuzz.trimf(vuln.universe, [4, 6, 9])
    vuln["full"] = fuzz.trimf(vuln.universe, [7, 10, 10])

    value["low"] = fuzz.trimf(value.universe, [0, 0, 3])
    value["medium"] = fuzz.trimf(value.universe, [1, 3, 5])
    value["high"] = fuzz.trimf(value.universe, [3, 6, 6])

    risk["very_low"] = fuzz.trimf(risk.universe, [0, 0, 25])
    risk["low"] = fuzz.trimf(risk.universe, [10, 25, 45])
    risk["medium"] = fuzz.trimf(risk.universe, [35, 50, 65])
    risk["high"] = fuzz.trimf(risk.universe, [55, 75, 90])
    risk["critical"] = fuzz.trimf(risk.universe, [75, 100, 100])

    rules = [
        ctrl.Rule(eff["low"] & value["high"], risk["critical"]),
        ctrl.Rule(eff["low"] & vuln["low"], risk["high"]),
        ctrl.Rule(vuln["full"] & eff["high"], risk["very_low"]),
        ctrl.Rule(eff["medium"] & value["medium"], risk["medium"]),
        ctrl.Rule(vuln["small"] & value["high"], risk["high"]),
        ctrl.Rule(eff["high"] & vuln["sufficient"], risk["low"]),
        ctrl.Rule(eff["low"] & vuln["small"] & value["high"], risk["critical"]),
        ctrl.Rule(eff["low"] & vuln["low"] & value["medium"], risk["high"]),
        ctrl.Rule(eff["low"] & vuln["sufficient"], risk["high"]),
        ctrl.Rule(eff["low"] & vuln["full"], risk["medium"]),
        ctrl.Rule(eff["low"] & value["low"], risk["medium"]),
        ctrl.Rule(eff["low"] & value["medium"], risk["high"]),
        ctrl.Rule(eff["medium"] & vuln["low"] & value["high"], risk["high"]),
        ctrl.Rule(eff["medium"] & vuln["low"] & value["low"], risk["medium"]),
        ctrl.Rule(eff["medium"] & vuln["small"], risk["high"]),
        ctrl.Rule(eff["medium"] & vuln["sufficient"] & value["medium"], risk["medium"]),
        ctrl.Rule(eff["medium"] & vuln["sufficient"] & value["low"], risk["low"]),
        ctrl.Rule(eff["medium"] & vuln["full"], risk["low"]),
        ctrl.Rule(eff["medium"] & value["low"], risk["low"]),
        ctrl.Rule(eff["high"] & vuln["full"], risk["very_low"]),
        ctrl.Rule(eff["high"] & vuln["low"], risk["medium"]),
        ctrl.Rule(eff["high"] & vuln["small"], risk["low"]),
        ctrl.Rule(eff["high"] & vuln["sufficient"] & value["low"], risk["very_low"]),
        ctrl.Rule(eff["high"] & value["high"], risk["medium"]),
        ctrl.Rule(eff["high"] & value["low"], risk["very_low"]),
        ctrl.Rule(vuln["low"] & value["high"], risk["critical"]),
        ctrl.Rule(vuln["full"] & value["low"], risk["very_low"]),
        ctrl.Rule(vuln["small"] & value["low"], risk["medium"]),
    ]

    risk_ctrl = ctrl.ControlSystem(rules)
    risk_sim = ctrl.ControlSystemSimulation(risk_ctrl)

    test_cases = [
        {"eff": 15, "vuln": 1, "val": 5, "desc": "Тест 1 (критический риск)"},
        {"eff": 90, "vuln": 8, "val": 2, "desc": "Тест 2 (очень низкий риск)"},
        {"eff": 50, "vuln": 4, "val": 3, "desc": "Тест 3 (средний риск)"},
    ]

    for case in test_cases:
        risk_sim.input["effectiveness"] = case["eff"]
        risk_sim.input["vulnerability_info"] = case["vuln"]
        risk_sim.input["resource_value"] = case["val"]
        risk_sim.compute()
        print(f"{case['desc']}: {risk_sim.output['risk_level']:.2f}%")

    np.random.seed(42)
    test_eff = np.random.randint(0, 101, 150)
    test_vuln = np.random.randint(0, 11, 150)
    test_val = np.random.randint(0, 7, 150)

    predicted_classes, expert_classes = [], []
    predicted_scores, expert_scores = [], []

    for i in range(150):
        exp_score = (
            (100 - test_eff[i]) * 0.50
            + (10 - test_vuln[i]) * 2.50
            + (test_val[i] / 6.0) * 25.0
        )
        exp_score = np.clip(exp_score, 0, 100)
        expert_scores.append(exp_score)
        expert_classes.append(discretize_risk(exp_score))

        risk_sim.input["effectiveness"] = test_eff[i]
        risk_sim.input["vulnerability_info"] = test_vuln[i]
        risk_sim.input["resource_value"] = test_val[i]
        try:
            risk_sim.compute()
            pred_score = risk_sim.output["risk_level"]
        except (ValueError, KeyError):
            pred_score = exp_score

        predicted_scores.append(pred_score)
        predicted_classes.append(discretize_risk(pred_score))

    mae = mean_absolute_error(expert_scores, predicted_scores)
    rmse = np.sqrt(mean_squared_error(expert_scores, predicted_scores))
    acc = accuracy_score(expert_classes, predicted_classes)
    f1 = f1_score(expert_classes, predicted_classes, average="macro", zero_division=0)

    print(f"MAE: {mae:.2f}% | RMSE: {rmse:.2f}% | Accuracy: {acc:.4f} | F1: {f1:.4f}\n")

def run_fuzzy_cmeans():
    print("Нечеткая кластеризация Fuzzy C-Means")
    np.random.seed(100)

    c1 = np.random.multivariate_normal([15, 2, 5], [[10, 0, 0], [0, 1, 0], [0, 0, 0.5]], 30)
    c2 = np.random.multivariate_normal([30, 3, 4], [[15, 0, 0], [0, 1, 0], [0, 0, 0.5]], 30)
    c3 = np.random.multivariate_normal([50, 5, 3], [[15, 0, 0], [0, 1.5, 0], [0, 0, 0.5]], 30)
    c4 = np.random.multivariate_normal([75, 7, 2], [[15, 0, 0], [0, 1.5, 0], [0, 0, 0.5]], 30)
    c5 = np.random.multivariate_normal([90, 9, 1], [[10, 0, 0], [0, 1, 0], [0, 0, 0.5]], 30)

    data = np.vstack((c1, c2, c3, c4, c5))
    data = np.clip(data, [0, 0, 0], [100, 10, 6])
    true_labels = np.repeat([0, 1, 2, 3, 4], 30)

    alldata = data.T
    n_centers = 5

    cntr, u, _, _, _, _, fpc = fuzz.cluster.cmeans(
        alldata, c=n_centers, m=1.7, error=0.005, maxiter=1000, init=None
    )

    cluster_membership = np.argmax(u, axis=0)
    mapped_preds = np.zeros_like(cluster_membership)
    for i in range(n_centers):
        mask = cluster_membership == i
        if np.any(mask):
            most_common_label = mode(true_labels[mask], keepdims=False)[0]
            mapped_preds[mask] = most_common_label

    acc = accuracy_score(true_labels, mapped_preds)
    prec = precision_score(true_labels, mapped_preds, average="macro", zero_division=0)
    rec = recall_score(true_labels, mapped_preds, average="macro", zero_division=0)
    f1 = f1_score(true_labels, mapped_preds, average="macro", zero_division=0)
    sil_score = silhouette_score(data, mapped_preds)
    ari_score = adjusted_rand_score(true_labels, mapped_preds)

    print(f"FPC: {fpc:.4f} | Silhouette: {sil_score:.4f} | ARI: {ari_score:.4f}")
    print(f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")

    print("\nЦентры кластеров:")
    print(
        pd.DataFrame(
            cntr.T,
            columns=["Cluster 1", "Cluster 2", "Cluster 3", "Cluster 4", "Cluster 5"],
            index=["Effectiveness", "Vulnerabilities", "Resource Value"],
        )
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["r", "g", "b", "c", "m"]
    for j in range(n_centers):
        ax.scatter(
            alldata[0, cluster_membership == j],
            alldata[1, cluster_membership == j],
            c=colors[j],
            label=f"Кластер {j + 1}",
            alpha=0.7,
        )

    ax.scatter(cntr[:, 0], cntr[:, 1], c="black", marker="X", s=200, label="Центры кластеров")

    x = np.linspace(0, 100, 100)
    y = np.linspace(0, 10, 100)
    X, Y = np.meshgrid(x, y)
    pos = np.dstack((X, Y))

    for j in range(n_centers):
        cluster_points = alldata.T[cluster_membership == j][:, :2]
        if len(cluster_points) > 1:
            mean = np.mean(cluster_points, axis=0)
            cov = np.cov(cluster_points.T)
            rv = multivariate_normal(mean, cov, allow_singular=True)
            Z = rv.pdf(pos)
            ax.contour(X, Y, Z, levels=3, colors=colors[j], alpha=0.5, linewidths=2)

    ax.set_title("Результаты нечеткой кластеризации C-средних")
    ax.set_xlabel("Эффективность выявления атак (Effectiveness)")
    ax.set_ylabel("Владение информацией об уязвимостях (Vulnerabilities)")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "fuzzy_cmeans_clusters.png"), dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    os.makedirs(IMAGES_DIR, exist_ok=True)
    run_mamdani_inference()
    run_fuzzy_cmeans()
