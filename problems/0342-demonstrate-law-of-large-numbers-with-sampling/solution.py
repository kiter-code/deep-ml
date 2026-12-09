import numpy as np


def law_of_large_numbers(
    n_samples: int,
    population_mean: float,
    population_std: float
) -> float:

    # 1. Генерируем случайные наблюдения
    # из нормального распределения
    samples = np.random.normal(
        loc=population_mean,
        scale=population_std,
        size=n_samples
    )

    # 2. Вычисляем среднее значение выборки
    sample_mean = np.mean(samples)

    # 3. Возвращаем результат
    return sample_mean