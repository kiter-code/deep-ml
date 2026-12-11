import math


def first_derivative(f, x, dx, method="centered"):

    # Шаг 1. Проверяем входные параметры
    if dx <= 0:
        raise ValueError("dx must be positive")

    # Шаг 2. Вычисляем первую производную
    if method == "forward":

        result = (f(x + dx) - f(x)) / dx

    elif method == "centered":

        result = (f(x + dx) - f(x - dx)) / (2 * dx)

    else:
        raise ValueError("Invalid method")

    # Шаг 3. Возвращаем результат
    return float(result)


def second_derivative(f, x, dx, method="centered"):

    # Шаг 1. Проверяем входные параметры
    if dx <= 0:
        raise ValueError("dx must be positive")

    # Шаг 2. Вычисляем вторую производную
    if method == "forward":

        result = (
            f(x + 2 * dx)
            - 2 * f(x + dx)
            + f(x)
        ) / dx ** 2

    elif method == "centered":

        result = (
            f(x + dx)
            - 2 * f(x)
            + f(x - dx)
        ) / dx ** 2

    else:
        raise ValueError("Invalid method")

    # Шаг 3. Возвращаем результат
    return float(result)


def observed_order(
    f, x, exact, dx,
    method="centered",
    derivative=1
):

    # Шаг 1. Выбираем нужную производную
    if derivative == 1:
        func = first_derivative

    elif derivative == 2:
        func = second_derivative

    else:
        raise ValueError("Invalid derivative")

    # Шаг 2. Вычисляем производную с шагом dx
    estimate1 = func(f, x, dx, method)

    # Шаг 3. Вычисляем производную с шагом dx / 2
    estimate2 = func(f, x, dx / 2, method)

    # Шаг 4. Вычисляем абсолютные ошибки
    e1 = abs(estimate1 - exact)
    e2 = abs(estimate2 - exact)

    # Шаг 5. Проверяем практически точный результат
    if e1 < 1e-9 or e2 < 1e-9:
        return None

    # Шаг 6. Вычисляем порядок сходимости
    order = math.log2(e1 / e2)

    # Шаг 7. Округляем до двух знаков
    return round(order, 2)