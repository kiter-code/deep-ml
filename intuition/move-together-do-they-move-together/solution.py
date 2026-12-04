def together(xs, ys):
    # 1. Вычисляем средние значения
    xs_mean = sum(xs) / len(xs)
    ys_mean = sum(ys) / len(ys)

    # 2. Инициализируем накопители
    total = 0
    sum_x = 0
    sum_y = 0

    # 3. Перебираем элементы списков
    for i in range(len(xs)):

        # Отклонения от средних значений
        dx = xs[i] - xs_mean
        dy = ys[i] - ys_mean

        # Вычисляем числитель
        total += dx * dy

        # Накапливаем квадраты отклонений
        sum_x += dx ** 2
        sum_y += dy ** 2

    # 4. Вычисляем знаменатель
    denominator = (sum_x * sum_y) ** 0.5

    # 5. Защита от деления на ноль
    if denominator == 0:
        return 0.0

    # 6. Возвращаем коэффициент корреляции
    return total / denominator