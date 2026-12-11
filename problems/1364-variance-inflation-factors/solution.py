import numpy as np


def variance_inflation_factors(X: np.ndarray) -> np.ndarray:

    # Шаг 1. Определяем размеры матрицы
    n, p = X.shape

    # Шаг 2. Обрабатываем случай одного признака
    if p == 1:
        return np.array([1.0])

    # Шаг 3. Создаём массив для результатов
    vif = np.zeros(p)

    # Шаг 4. Перебираем каждый признак
    for j in range(p):

        # Шаг 5. Выбираем целевую переменную
        y = X[:, j]

        # Шаг 6. Получаем остальные столбцы
        X_other = np.delete(X, j, axis=1)

        # Шаг 7. Добавляем столбец единиц
        ones = np.ones(n)
        D = np.column_stack((ones, X_other))

        # Шаг 8. Находим коэффициенты регрессии
        beta = np.linalg.lstsq(D, y, rcond=None)[0]

        # Шаг 9. Получаем предсказания
        y_head = D @ beta

        # Шаг 10. Вычисляем RSS и TSS
        RSS = np.sum((y - y_head) ** 2)
        TSS = np.sum((y - np.mean(y)) ** 2)

        # Шаг 11. Обрабатываем постоянный признак
        if TSS == 0:
            vif[j] = float('inf')
            continue

        # Шаг 12. Вычисляем R²
        R2 = 1 - RSS / TSS

        # Шаг 13. Вычисляем VIF
        if abs(1 - R2) <= 1e-12:
            vif[j] = float('inf')
        else:
            vif[j] = 1 / (1 - R2)

    # Шаг 14. Возвращаем результат
    return vif