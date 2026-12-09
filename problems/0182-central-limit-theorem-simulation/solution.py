import numpy as np


def simulate_clt(
    distribution: str,
    n: int,
    runs: int = 10000,
    seed: int = 42
) -> dict: 

    # 1. Фиксируем генератор случайных чисел
    np.random.seed(seed)

    # 2. Генерируем выборки в зависимости
    # от выбранного распределения

    if distribution == 'uniform':

        samples = np.random.uniform(
            low=0,
            high=1,
            size=(runs, n)
        )

        mu = 0.5
        sigma = np.sqrt(1/ 12)

    elif distribution == 'exponential':

        samples = np.random.exponential(
            scale= 1,
            size=(runs, n)
        )

        mu = 1
        sigma = 1

    elif distribution == 'bernoulli':

        samples = (np.random.rand(runs, n) < 0.3).astype(float)

        mu = 0.3
        sigma = np.sqrt(mu * (1 - mu))

    else:
        raise ValueError("Unknown distribution")

    # 3. Вычисляем среднее каждой строки матрицы
    sample_means = np.mean(samples, axis=1)

    # 4. Вычисляем стандартную ошибку
    standard_error = sigma / np.sqrt(n)

    # 5. Стандартизируем выборочные средние
    z_scores = (sample_means - mu) / standard_error

    # 6. Вычисляем среднее Z-оценок
    mean = np.mean(z_scores)

    # 7. Вычисляем стандартное отклонение Z-оценок
    std = np.std(z_scores, ddof=0)

    # 8. Возвращаем словарь с результатами
    return {
        'mean': mean,
        'std': std
    }