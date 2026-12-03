def early_stopping(
    val_losses: list[float],
    patience: int = 5,
    min_delta: float = 0.0
) -> list[bool]:

    # 1. Проверяем, не пустой ли список
    if not val_losses:
        return []

    # 2. Инициализируем переменные
    best_loss = val_losses[0]
    counter = 0
    result = [False]

    # 3. Перебираем эпохи, начиная со второй
    for i in range(1, len(val_losses)):

        current_loss = val_losses[i]

        # 4. Проверяем значительное улучшение ошибки
        if current_loss < best_loss - min_delta:

            # Обновляем лучшую ошибку
            best_loss = current_loss

            # Обнуляем счётчик
            counter = 0

        else:

            # Увеличиваем счётчик эпох без улучшения
            counter += 1

        # 5. Проверяем условие остановки
        result.append(counter >= patience)

    # 6. Возвращаем список результатов
    return result