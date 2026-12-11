import math


def path_derivative(grad_f, x, dx, y, dy, t):

    # Шаг 1. Вычисляем координаты точки
    x_value = x(t)
    y_value = y(t)

    # Шаг 2. Получаем частные производные
    fx, fy = grad_f(x_value, y_value)

    # Шаг 3. Вычисляем производные координат
    dx_value = dx(t)
    dy_value = dy(t)

    # Шаг 4. Применяем цепное правило
    term_x = fx * dx_value
    term_y = fy * dy_value

    # Шаг 5. Вычисляем общую производную
    total = term_x + term_y

    # Шаг 6. Возвращаем результат
    return [
        float(round(term_x, 4)),
        float(round(term_y, 4)),
        float(round(total, 4))
    ]


def numeric_path_derivative(f, x, y, t, h=1e-5):

    # Шаг 1. Проверяем размер шага
    if h <= 0:
        raise ValueError("h must be positive")

    # Шаг 2. Вычисляем функцию справа
    g_plus = f(x(t + h), y(t + h))

    # Шаг 3. Вычисляем функцию слева
    g_minus = f(x(t - h), y(t - h))

    # Шаг 4. Применяем центральную разность
    result = (g_plus - g_minus) / (2 * h)

    # Шаг 5. Возвращаем результат
    return float(round(result, 4))


def chain_rule_check(
    f, grad_f, x, dx, y, dy,
    ts, h=1e-5, tol=1e-3
):

    # Шаг 1. Проверяем список точек
    if len(ts) == 0:
        raise ValueError("ts must not be empty")

    # Шаг 2. Инициализируем максимальную ошибку
    max_gap = 0.0

    # Шаг 3. Перебираем все точки
    for t in ts:

        # Шаг 4. Аналитическая производная
        analytical = path_derivative(
            grad_f, x, dx, y, dy, t
        )[2]

        # Шаг 5. Численная производная
        numerical = numeric_path_derivative(
            f, x, y, t, h
        )

        # Шаг 6. Вычисляем разницу
        gap = abs(analytical - numerical)

        # Шаг 7. Обновляем максимальную ошибку
        max_gap = max(max_gap, gap)

    # Шаг 8. Округляем максимальную ошибку
    max_gap = round(max_gap, 4)

    # Шаг 9. Проверяем допустимую погрешность
    passed = max_gap <= tol

    # Шаг 10. Возвращаем результат
    return (float(max_gap), passed)