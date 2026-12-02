# Паспорта датасетов

«Опубликовано» указывает на сведения из первоисточника. «Проверено» указывает на измерения по локальным файлам. Размер исходного набора и охват выборочного EDA приводятся отдельно. Прогоны читают локальные файлы и сохраняют агрегаты в `results/eda/`.

## Yambda 50M

- **Источник** — [карточка Яндекс Музыки](https://huggingface.co/datasets/yandex/yambda), [статья и формула преобразования времени](https://arxiv.org/html/2505.22238). Релиз `flat/50m`, файл `multi_event.parquet` и справочник `artist_item_mapping.parquet`.
- **Условия** — в карточке указана Apache 2.0 и заявлено назначение для научных исследований. Учётная запись для получения файлов не требуется.
- **Опубликованный размер** — 10 000 пользователей, 934 057 треков, 46 467 212 прослушиваний, 881 456 лайков, 107 776 дизлайков. Объединённый файл также включает отмены лайков и дизлайков.
- **Опубликованная схема** — `uid`, `item_id`, `timestamp`, `is_organic`, `event_type`, `played_ratio_pct`, `track_length_seconds`; справочник `item_id`, `artist_id`. В статье время задано в секундах от начала сбора с шагом 5 секунд. Календарная привязка и жанры не проверены.
- **Локальная проверка** — `multi_event.parquet` (384 465 869 байт, SHA-256 `b92f6c97277a554c8a7d6cfea900eca51639fd53a3e6c4fa58b82e35fd35804d`) содержит 47 790 449 событий, 10 000 пользователей, 934 057 треков, 312 972 отмен лайка и 21 033 отмены дизлайка. DuckDB читает `uid`, `item_id`, `timestamp`, `track_length_seconds` как `UINTEGER`, `is_organic` как `UTINYINT`, `played_ratio_pct` как `USMALLINT`, `event_type` как `VARCHAR`. `timestamp` лежит в диапазоне 0–26 000 000, все значения кратны пяти. `is_organic` содержит только 0 и 1. В справочнике 9 271 906 строк, оба поля `UINTEGER` (38 274 621 байт, SHA-256 `cf1110aa2413ed70008ec9232d395660b2181ffda731002fb74da54e87b6f25d`).

```bash
mkdir -p data/raw/yambda
curl -fL 'https://huggingface.co/datasets/yandex/yambda/resolve/main/flat/50m/multi_event.parquet' -o data/raw/yambda/multi_event.parquet
curl -fL 'https://huggingface.co/datasets/yandex/yambda/resolve/c92027b/artist_item_mapping.parquet' -o data/raw/yambda/artist_item_mapping.parquet
```
