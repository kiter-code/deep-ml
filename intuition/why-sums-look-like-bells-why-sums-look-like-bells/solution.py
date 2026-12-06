def bell_for_sum(dice, sides):

    # 1. Математическое ожидание одного кубика
    expected_value = sum(x for x in range(1, sides + 1)) / sides

    # 2. Дисперсия одного кубика
    variance = sum((x - expected_value)**2 for x in range(1, sides + 1)) / sides

    # 3. Математическое ожидание суммы кубиков
    centre = dice * expected_value

    # 4. Дисперсия суммы кубиков
    total_variance = dice * variance

    # 5. Стандартное отклонение суммы
    width = (total_variance)**0.5

    # 6. Верни список из двух значений
    return [centre, width]