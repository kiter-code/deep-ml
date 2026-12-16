import numpy as np


def stable_logit(p, eps: float = 1e-4):

    # 1. Преобразуем p в массив NumPy типа float64
    p = np.array(p, dtype=np.float64)

    # 2. Ограничиваем значения диапазоном [eps, 1 - eps]
    p_clipped = np.clip(p, eps, 1 - eps)

    # 3. Вычисляем отношение шансов (odds)
    odds = p_clipped / (1 - p_clipped)

    # 4. Вычисляем натуральный логарифм отношения шансов
    result = np.log(odds)

    # 5. Возвращаем результат
    return result