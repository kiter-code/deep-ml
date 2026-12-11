import numpy as np


def interval_halfwidths(
    X: np.ndarray,
    y: np.ndarray,
    x0: np.ndarray,
    z: float
) -> tuple:

    # Шаг 1. Определяем размеры матрицы
    n, p = X.shape

    # Шаг 2. Добавляем столбец единиц
    ones = np.ones(n)
    D = np.column_stack((ones, X))

    # Шаг 3. Находим коэффициенты регрессии
    beta = np.linalg.lstsq(D, y, rcond=None)[0]

    # Шаг 4. Получаем предсказания
    y_head = D @ beta

    # Шаг 5. Вычисляем RSS
    RSS = np.sum((y - y_head) ** 2)

    # Шаг 6. Вычисляем дисперсию ошибок
    sigma_squared = RSS / (n - p - 1)

    # Шаг 7. Добавляем единицу к новой точке
    d0 = np.concatenate(([1.0], x0))

    # Шаг 8. Находим обратную матрицу (D.T @ D)
    inverse = np.linalg.inv(D.T @ D)

    # Шаг 9. Вычисляем дисперсию оценки прогноза
    var_mean = sigma_squared * (d0.T @ inverse @ d0)

    # Шаг 10. Вычисляем половины ширины интервалов
    ci_half = z * np.sqrt(var_mean)
    pi_half = z * np.sqrt(sigma_squared + var_mean)

    # Шаг 11. Возвращаем результат
    return (float(ci_half), float(pi_half))