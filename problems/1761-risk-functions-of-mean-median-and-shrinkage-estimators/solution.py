import numpy as np
from math import pi


def risk_closed_form(est, theta_star, N, sigma=1.0):
    # Получаем название метода оценки
    name = est["name"]

    if name == "mean":
        # Риск выборочного среднего
        risk = sigma**2 / N

    elif name == "median":
        # Приближенный риск выборочной медианы
        risk = pi * sigma**2 / (2 * N)

    elif name == "const":
        # Риск постоянной оценки
        theta0 = est["theta0"]
        risk = (theta_star - theta0)**2

    elif name == "postmean":
        # Получаем параметры априорного распределения
        kappa = est["kappa"]
        theta0 = est["theta0"]

        # Вычисляем риск апостериорного среднего
        numerator = N * sigma**2 + kappa**2 * (theta0 - theta_star)**2
        denominator = (N + kappa)**2

        risk = numerator / denominator

    return float(risk)


def risk_mc(est, theta_star, N, n_rep, seed, sigma=1.0):
    name = est["name"]

    # Создаем генератор случайных чисел
    rng = np.random.default_rng(seed)

    # Генерируем n_rep выборок по N наблюдений
    # Размер матрицы: (n_rep, N)
    X = theta_star + sigma * rng.standard_normal((n_rep, N))

    if name == "mean":
        # Вычисляем среднее каждой строки
        estimates = np.mean(X, axis=1)

    elif name == "median":
        # Вычисляем медиану каждой строки
        estimates = np.median(X, axis=1)

    elif name == "const":
        # Все оценки равны константе theta0
        theta0 = est["theta0"]
        estimates = np.full(n_rep, theta0)

    elif name == "postmean":
        kappa = est["kappa"]
        theta0 = est["theta0"]

        # Вычисляем выборочные средние
        means = np.mean(X, axis=1)

        # Определяем вес наблюдаемых данных
        w = N / (N + kappa)

        # Объединяем данные и априорное предположение
        estimates = w * means + (1 - w) * theta0

    # Вычисляем квадрат ошибки каждой оценки
    errors = (estimates - theta_star)**2

    # Возвращаем среднеквадратичную ошибку
    return float(np.mean(errors))


def bayes_risk(est, N, tau, sigma=1.0, prior_mean=0.0):
    name = est["name"]

    if name == "mean":
        # Риск среднего не зависит от истинного параметра
        risk = sigma**2 / N

    elif name == "median":
        # Приближенный риск медианы также не зависит от параметра
        risk = pi * sigma**2 / (2 * N)

    elif name == "const":
        theta0 = est["theta0"]

        # Учитываем дисперсию априорного распределения
        # и квадрат разницы между средними
        risk = tau**2 + (theta0 - prior_mean)**2

    elif name == "postmean":
        kappa = est["kappa"]
        theta0 = est["theta0"]

        # Ожидаемый квадрат отклонения
        expected_squared_diff = tau**2 + (theta0 - prior_mean)**2

        # Вычисляем байесовский риск
        numerator = N * sigma**2 + kappa**2 * expected_squared_diff
        denominator = (N + kappa)**2

        risk = numerator / denominator

    return float(risk)


def minimax_index(ests, N, theta_grid, sigma=1.0):
    # Список максимальных рисков каждого метода
    max_risks = []

    # Перебираем методы оценки
    for est in ests:
        risks = []

        # Перебираем возможные истинные параметры
        for theta in theta_grid:

            # Вычисляем теоретический риск
            risk = risk_closed_form(est, theta, N, sigma)

            # Сохраняем результат
            risks.append(risk)

        # Находим риск в худшем случае
        max_risk = max(risks)

        # Сохраняем максимальный риск метода
        max_risks.append(max_risk)

    # Возвращаем индекс метода с минимальным
    # максимальным риском
    # При равенстве np.argmin возвращает первый индекс
    return int(np.argmin(max_risks))