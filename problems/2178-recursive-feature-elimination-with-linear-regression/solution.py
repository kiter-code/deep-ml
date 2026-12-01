import numpy as np


def recursive_feature_elimination(
    X, y, n_features_to_select: int, step: int = 1
) -> tuple:

    # 1. Преобразуем данные в массивы NumPy
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    # Количество наблюдений и признаков
    n, p = X.shape
    k = n_features_to_select

    # 2. Проверяем корректность параметров
    if not 1 <= k <= p:
        raise ValueError("Invalid number of features")

    if step < 1:
        raise ValueError("Invalid step")

    # 3. Стандартизируем каждый столбец
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0)

    # Защита от деления на ноль
    safe_stds = np.where(stds == 0, 1, stds)

    X_scaled = (X - means) / safe_stds

    # Столбцы с нулевой дисперсией заполняем нулями
    X_scaled[:, stds == 0] = 0

    # 4. Создаем список исходных индексов признаков
    remaining = list(range(p))

    # Храним признаки, удаленные на каждой итерации
    removed_rounds = []

    # 5. Удаляем признаки, пока их количество больше k
    while len(remaining) > k:

        # Выбираем оставшиеся столбцы
        X_current = X_scaled[:, remaining]

        # Добавляем столбец единиц для intercept
        X_with_bias = np.column_stack(
            (np.ones(n), X_current)
        )

        # Обучаем линейную регрессию методом
        # наименьших квадратов (OLS)
        coefficients = np.linalg.lstsq(
            X_with_bias, y, rcond=None
        )[0]

        # Исключаем свободный коэффициент
        weights = coefficients[1:]

        # Важность признаков — модуль коэффициентов
        importances = np.abs(weights)

        # Определяем количество удаляемых признаков
        n_remove = min(step, len(remaining) - k)

        # Сортируем признаки по возрастанию важности
        # При равенстве первым идет меньший исходный индекс
        sorted_positions = sorted(
            range(len(remaining)),
            key=lambda i: (importances[i], remaining[i])
        )

        # Получаем исходные индексы удаляемых признаков
        to_remove = [
            remaining[i]
            for i in sorted_positions[:n_remove]
        ]

        # Запоминаем удаленные признаки
        removed_rounds.append(to_remove)

        # Удаляем наименее важные признаки
        remaining = [
            i for i in remaining
            if i not in to_remove
        ]

    # 6. Изначально присваиваем всем признакам ранг 1
    ranking = [1] * p

    # Перебираем итерации удаления в обратном порядке
    # Последние удаленные признаки получают ранг 2
    for rank, removed in enumerate(
        reversed(removed_rounds), start=2
    ):
        for feature in removed:
            ranking[feature] = rank

    # 7. Сортируем индексы оставшихся признаков
    selected = sorted(remaining)

    return selected, ranking