# Phoenix Field Annotator

Локальный Flutter-прототип диктофона и разметчика аудио для орнитологов.

## Что умеет

1. Записать аудио с микрофона в WAV (PCM16, mono, 44.1 кГц).
2. Показать волновую форму, построенную из реальных PCM-сэмплов.
3. Прослушать всю запись или выделенный фрагмент.
4. Выделить интервал `RangeSlider`, указать вид/«не знаю»/«другая птица»/«фон», уверенность и комментарий.
5. Сохранить запись и аннотации в локальную SQLite-базу; WAV-файл лежит в постоянном каталоге приложения.
6. Посмотреть очередь outbox и экспортировать всё в JSON.
7. **Распознавать с микрофона прямо на телефоне, офлайн**: записать 5 секунд → лог-мел-признаки → ONNX-модель `hf_run_v3/best.onnx` → проценты по всем 12 классам. Интернет и сервер не нужны.

Дизайн намеренно функциональный: никаких декоративных эффектов, только элементы, нужные для сбора данных.

## Почему данные не пропадают

- `sqflite` хранит базу в `getDatabasesPath()/phoenix_field.sqlite`.
- WAV-файлы хранятся в `getApplicationDocumentsDirectory()/recordings/<uuid>.wav`; в БД — относительный путь.
- Используется `PRAGMA journal_mode = WAL` и транзакции.
- Данные переживают перезапуск приложения и перезагрузку устройства, но **удалятся при удалении приложения**; для долговременного хранения нужна серверная синхронизация (следующий этап).
- Каждая аннотация и запись создаёт событие в `outbox` **в той же транзакции**.
- Идентификаторы — UUID, поэтому будущий сервер не будет изобретать ключи на устройстве.

Подробная схема и план синхронизации: [`../docs/FIELD_ANNOTATOR_DESIGN.md`](../docs/FIELD_ANNOTATOR_DESIGN.md).

## Запуск

Нужны Flutter SDK и Android SDK (или Xcode для iOS).

```bash
cd field_annotator
flutter pub get
flutter analyze
flutter test
flutter run
```

На Android при первом запуске разрешить доступ к микрофону.

Готовый debug-APK собран и скопирован в `../artifacts/phoenix-field-annotator-debug.apk` (157 МБ). Для установки: `adb install -r artifacts/phoenix-field-annotator-debug.apk`.

## Проверки

- `flutter analyze` — 0 замечаний (Flutter 3.50.1 stable; импорты `package:material_ui/material_ui.dart`, потому что в этой версии `package:flutter/material.dart` объявлен устаревшим).
- `flutter test` — 4 теста WAV-парсера и нарезки фрагмента, все пройдены.
- `flutter build apk --debug` — успешно, APK установлен в `artifacts/`.

## Структура

- `lib/audio/wav_io.dart` — чтение WAV, расчёт пиков, вырезание фрагмента.
- `lib/data/app_database.dart` — схема, DAO, outbox, экспорт JSON.
- `lib/data/models.dart` — модели строк БД.
- `lib/screens/record_screen.dart` — запись.
- `lib/screens/library_screen.dart` — список записей.
- `lib/screens/annotate_screen.dart` — волновая форма, прослушивание, разметка.
- `lib/screens/sync_screen.dart` — очередь и экспорт.
- `lib/screens/recognize_screen.dart` — запись с микрофона и вывод процентов.
- `lib/ml/audio_features.dart` — Dart-реализация лог-мел-признаков (совпадает с Python-конвейером).
- `lib/ml/onnx_recognizer.dart` — инференс ONNX на устройстве и те же пороги, что в `scripts/recognize.py`.
- `assets/models/bird.onnx`, `assets/*.json` — модель и калибровка из `hf_run_v3/`.
- `test/wav_io_test.dart` — тесты WAV-парсера и нарезки.

## Ограничения

- Сервер и авторизация не реализованы: сейчас только локальная база и экспорт.
- Геолокация и согласие наблюдателя не собираются — это отдельное решение.
- Приложение не проверяет правильность метки; оно сохраняет то, что указал наблюдатель.
- Прослушивание и проверка метки орнитологом остаётся внешним процессом.
