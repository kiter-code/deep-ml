def apply_weight_decay(parameters: list[list[float]],
                       gradients: list[list[float]],
                       lr: float,
                       weight_decay: float,
                       apply_to_all: list[bool]) -> list[list[float]]:

    result = []

    # 1. Перебираем группы параметров
    for i in range(len(parameters)):

        updated_group = []

        # 2. Перебираем параметры внутри группы
        for j in range(len(parameters[i])):

            w = parameters[i][j]
            g = gradients[i][j]

            # 3. Проверяем, нужна ли регуляризация
            if apply_to_all[i]:
                # Обновляем вес с L2-регуляризацией
                new_w = w - lr * g - lr * weight_decay * w

            else:
                # Обычный градиентный спуск
                new_w = w - lr * g

            # 4. Добавляем обновлённый параметр
            updated_group.append(new_w)

        # 5. Добавляем обновлённую группу
        result.append(updated_group)

    # 6. Возвращаем результат
    return result