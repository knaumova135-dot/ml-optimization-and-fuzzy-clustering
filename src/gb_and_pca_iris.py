# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets, metrics
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

IMAGES_DIR = "images"

def main():
    os.makedirs(IMAGES_DIR, exist_ok=True)
    iris = datasets.load_iris()
    X, y = iris.data, iris.target

    print("Iris plants")
    print("Признаки:", iris.feature_names)
    print("Классы:", iris.target_names)
    print("Размерность данных:", X.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    gb_clf_base = GradientBoostingClassifier(random_state=42)
    gb_clf_base.fit(X_train, y_train)
    acc_base = metrics.accuracy_score(y_test, gb_clf_base.predict(X_test))
    print(f"Accuracy базовой модели (GB default): {acc_base:.4f}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    gb_clf_opt = GradientBoostingClassifier(
        n_estimators=30,
        learning_rate=0.05,
        max_depth=2,
        subsample=0.8,
        max_features="sqrt",
        random_state=42,
    )
    gb_clf_opt.fit(X_train_scaled, y_train)
    acc_gb_opt = metrics.accuracy_score(y_test, gb_clf_opt.predict(X_test_scaled))

    rf_clf_opt = RandomForestClassifier(
        n_estimators=100,
        max_depth=2,
        criterion="entropy",
        max_features="sqrt",
        random_state=42,
    )
    rf_clf_opt.fit(X_train_scaled, y_train)
    acc_rf_opt = metrics.accuracy_score(y_test, rf_clf_opt.predict(X_test_scaled))

    print(f"Оптимизированный Gradient Boosting: {acc_gb_opt:.4f}")
    print(f"Random Forest (max_depth=2):        {acc_rf_opt:.4f}")

    print("\nPCA")
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    df_pca = pd.DataFrame(data=X_pca, columns=["Principal Component 1", "Principal Component 2"])
    df_pca["target"] = y
    df_pca["species"] = df_pca["target"].map(dict(enumerate(iris.target_names)))

    var_ratio = pca.explained_variance_ratio_
    print(f"Доля дисперсии PC1: {var_ratio[0]:.4f}, PC2: {var_ratio[1]:.4f}")
    print(f"Общая сохраненная информация: {np.sum(var_ratio) * 100:.2f}%")

    fig = plt.figure(figsize=(8, 6))
    colors = {"setosa": "red", "versicolor": "green", "virginica": "blue"}

    for species, group in df_pca.groupby("species"):
        plt.scatter(
            group["Principal Component 1"],
            group["Principal Component 2"],
            c=colors[species],
            s=50,
            label=species,
        )

    plt.xlabel("Главная компонента 1 (PC1)", fontsize=11)
    plt.ylabel("Главная компонента 2 (PC2)", fontsize=11)
    plt.title("PCA: Набор данных Iris", fontsize=13)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "pca_iris.png"), dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    main()
