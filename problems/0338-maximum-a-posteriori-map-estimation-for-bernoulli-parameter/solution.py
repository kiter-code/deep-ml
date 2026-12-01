import numpy as np


def map_estimate_bernoulli(
    observations: list,
    alpha: float,
    beta: float
) -> float:

    # 1. Количество всех наблюдений
    n = len(observations)

    # 2. Количество успешных событий (единиц)
    k = sum(observations)

    # 3. Количество неудачных событий (нулей)
    failures = n - k

    # 4. Вычисляем параметры апостериорного распределения
    alpha_post = alpha + k
    beta_post = beta + failures

    # 5. Обрабатываем граничные случаи
    if alpha_post == 1 and beta_post == 1:
        theta = 0.5

    elif alpha_post == 1:
        theta = 0.0

    elif beta_post == 1:
        theta = 1.0

    else:
        # 6. Вычисляем MAP-оценку (моду Beta-распределения)
        theta = (alpha_post - 1) / (
            alpha_post + beta_post - 2
        )

    # 7. Округляем результат до 4 знаков
    return round(float(theta), 4)