import numpy as np


def matrix_rank(A: np.ndarray, tol: float = 1e-10) -> int:

    # Шаг 1. Создаём копию матрицы
    A = A.astype(float).copy()

    # Шаг 2. Определяем размеры матрицы
    m, n = A.shape

    # Шаг 3. Инициализируем ранг
    rank = 0

    # Шаг 4. Перебираем столбцы
    for col in range(n):

        # Если все строки обработаны
        if rank == m:
            break

        # Шаг 5. Находим ведущий элемент
        pivot = rank + np.argmax(np.abs(A[rank:, col]))

        # Шаг 6. Проверяем, близок ли элемент к нулю
        if abs(A[pivot, col]) <= tol:
            continue

        # Шаг 7. Меняем строки местами
        A[[rank, pivot]] = A[[pivot, rank]]

        # Шаг 8. Обнуляем элементы ниже ведущего
        for row in range(rank + 1, m):

            # Вычисляем множитель
            factor = A[row, col] / A[rank, col]

            # Вычитаем ведущую строку
            A[row] = A[row] - factor * A[rank]

        # Шаг 9. Увеличиваем ранг
        rank += 1

    # Шаг 10. Возвращаем результат
    return rank