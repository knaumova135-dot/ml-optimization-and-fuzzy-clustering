# -*- coding: utf-8 -*-
import os
import time
import numpy as np
import matplotlib.pyplot as plt

IMAGES_DIR = "images"

np.random.seed(42)
thresholds = np.linspace(100, 1000, 10)
window_sizes = np.linspace(1, 10, 10)

GRID_LOSS = np.zeros((10, 10))
for i in range(10):
    for j in range(10):
        dist_to_opt = (i - 7) ** 2 + (j - 4) ** 2
        dist_to_trap = (i - 2) ** 2 + (j - 2) ** 2
        base_err = 0.10 + 0.03 * dist_to_opt
        trap_err = 0.22 + 0.02 * dist_to_trap
        GRID_LOSS[i, j] = min(base_err, trap_err) + 0.05 * np.sin(i * 1.5) * np.cos(j * 1.5)

GRID_LOSS = np.clip(GRID_LOSS, 0.05, 0.95)

def objective_function(state):
    return GRID_LOSS[state[0], state[1]]

def get_neighbor(state):
    i, j = state
    di = np.random.choice([-1, 0, 1])
    dj = np.random.choice([-1, 0, 1])
    if di == 0 and dj == 0:
        di = 1
    return (int(np.clip(i + di, 0, 9)), int(np.clip(j + dj, 0, 9)))

def simulated_annealing(T0, alpha, L=2, T_min=1e-3):
    t_start = time.process_time()
    current_state = (np.random.randint(0, 10), np.random.randint(0, 10))
    current_energy = objective_function(current_state)
    best_state = current_state
    best_energy = current_energy

    T = T0
    while T > T_min:
        for _ in range(L):
            neighbor = get_neighbor(current_state)
            neighbor_energy = objective_function(neighbor)
            dE = neighbor_energy - current_energy

            if dE < 0 or np.random.rand() < np.exp(-dE / T):
                current_state = neighbor
                current_energy = neighbor_energy
                if current_energy < best_energy:
                    best_state = current_state
                    best_energy = current_energy
        T *= alpha

    runtime = time.process_time() - t_start
    return best_state, best_energy, runtime


def main():
    os.makedirs(IMAGES_DIR, exist_ok=True)
    best_st, best_e, elapsed = simulated_annealing(T0=5.0, alpha=0.90, L=2)
    print(f"Лучшая конфигурация: Порог={thresholds[best_st[0]]:.1f} п/с, Окно={window_sizes[best_st[1]]:.1f} с")
    print(f"Минимальная ошибка детектора: {best_e:.4f}")
    print(f"Время выполнения: {elapsed * 1000:.3f} мс\n")

    alphas = np.linspace(0.30, 0.98, 18)
    err_by_alpha = []
    time_by_alpha = []

    print("=" * 65)
    print(f"{'Значение alpha':^18} | {'Средняя ошибка (Loss)':^22} | {'Среднее время (мс)':^18}")
    print("-" * 65)

    for a in alphas:
        errs, times = [], []
        for _ in range(25):
            _, e, rt = simulated_annealing(T0=5.0, alpha=a, L=2)
            errs.append(e)
            times.append(rt)

        mean_err = np.mean(errs)
        mean_time_ms = np.mean(times) * 1000

        err_by_alpha.append(mean_err)
        time_by_alpha.append(mean_time_ms)

        print(f"{a:^18.2f} | {mean_err:^22.4f} | {mean_time_ms:^18.3f}")

    print("=" * 65)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(alphas, err_by_alpha, "o-", color="crimson", linewidth=2)
    ax1.set_title("Влияние скорости охлаждения на точность детектора", fontsize=12)
    ax1.set_xlabel("Коэффициент охлаждения alpha", fontsize=11)
    ax1.set_ylabel("Итоговая ошибка детектора (Loss)", fontsize=11)
    ax1.grid(True)

    ax2.plot(alphas, time_by_alpha, "s-", color="navy", linewidth=2)
    ax2.set_title("Влияние скорости охлаждения на время вычислений", fontsize=12)
    ax2.set_xlabel("Коэффициент охлаждения alpha", fontsize=11)
    ax2.set_ylabel("Длительность работы (мс)", fontsize=11)
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "sa_convergence.png"), dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    main()
