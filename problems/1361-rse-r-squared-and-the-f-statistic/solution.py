import numpy as np


def model_fit_stats(X: np.ndarray, y: np.ndarray) -> tuple:

    # Шаг 1. Определяем размеры матрицы
    n, p = X.shape

    # Шаг 2. Добавляем столбец единиц
    ones = np.ones(n)
    D = np.column_stack((ones, X))

    # Шаг 3. Находим коэффициенты модели
    beta = np.linalg.lstsq(D, y, rcond=None)[0]

    # Шаг 4. Получаем предсказания
    y_head = D @ beta

    # Шаг 5. Вычисляем RSS и TSS
    RSS = np.sum((y - y_head) ** 2)
    TSS = np.sum((y - np.mean(y)) ** 2)

    # Шаг 6. Обрабатываем идеальное предсказание
    if np.isclose(RSS, 0, atol=1e-12):
        return (0.0, 1.0, float('inf'))

    # Шаг 7. Вычисляем три метрики
    RSE = np.sqrt(RSS / (n - p - 1))
    R2 = 1 - RSS / TSS
    F_stat = ((TSS - RSS) / p) / (RSS / (n - p - 1))

    # Шаг 8. Возвращаем результат
    return (float(RSE), float(R2), float(F_stat))