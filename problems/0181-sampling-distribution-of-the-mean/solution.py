import numpy as np


def simulate_clt(
    num_samples: int,
    sample_size: int,
    distribution: str = 'uniform'
) -> float:

    # 1. Создаём список для хранения средних
    sample_means = []

    # 2. Генерируем необходимое количество выборок
    for i in range(num_samples):

        # 3. Проверяем тип распределения
        if distribution == 'uniform':
            samples = np.random.uniform(
                low=0,
                high=1,
                size=sample_size
            )

        elif distribution == 'exponential':
            samples = np.random.exponential(
                scale=1,
                size=sample_size
            )

        # 4. Вычисляем среднее текущей выборки
        sample_mean = np.mean(samples)

        # 5. Добавляем среднее в список
        sample_means.append(sample_mean)

    # 6. Вычисляем среднее всех средних
    result = np.mean(sample_means)

    # 7. Возвращаем результат
    return result