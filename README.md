# seqrec-latent-dynamics

Исследование методов моделирования скрытой динамики интересов пользователей
по последовательностям событий в рекомендательных системах.

Требования: `tz.docx`; план и границы этапов: `PLAN.md`. Текущее состояние —
**этап 1 (слой данных)**.

## Быстрый старт

```bash
make setup      # venv myvenv + editable install + каталоги артефактов
make test       # unit-тесты слоя данных и контракта результатов
make lint       # ruff + black --check
make smoke      # сквозной прогон слоя данных, пишет results/runs/
```

`make setup` использует `myvenv` (переопределяется `VENV=.venv`).
Python 3.10+.

## Соглашения

- Конфиг — единственный источник параметров: `configs/base.yaml`, поверх него
  эксперименты задают override через `extends` и/или `a.b=value`.
- Событие: `user_id`, `item_id`, `action_type`, `timestamp` (Unix UTC, сек);
  опционально `is_organic`, `session_id`, `split`.
- Порядок препроцессинга по ТЗ: дедупликация → фильтрация редких
  пользователей/элементов до устойчивого k-core → ограничение длины (последние
  `L` событий) → переиндексация.
- GTS: `train <= t_train_end`, затем зазор, затем `val <= t_val_end`, затем
  `test`. Проверяются инварианты `max(train)+gap < min(val)` и
  `max(val) < min(test)`.
- Словари и статистики строятся **только по train**; OOV в val/test
  отбрасывается с логированием доли. Пользователи без истории в train не
  оцениваются.
- Примеры «история → target» используют только события строго раньше target
  внутри пользователя; история обрезается до последних `L`.

## Результаты прогонов

Каждый прогон пишет:

- `results/runs/{dataset}__{model}__{preset}__s{seed}__{hash8}.json` — полный
  конфиг, `git_commit`, `config_hash`, метрики, окружение;
- строку на метрику в `results/runs/runs.csv` с полями `run_id`, `git_commit`,
  `config_hash`, `dataset`, `preset`, `model`, `seed`, `split`, `K`, `metric`,
  `value`, `runtime_sec`, `peak_mem_mb`, `n_params`.

`make smoke` проверяет этот контракт на игрушечных данных до появления моделей.

## Структура

```text
configs/       base.yaml + каталоги для synthetic/models/experiments/datasets
src/common/    конфиг, seed, логирование, run_id, запись результатов
src/data/      schema, preprocess, splits, dataset, sessionize, adapters/
experiments/   CLI-сценарии (e0_smoke уже доступен)
tests/         unit-тесты слоя данных
data/          raw/ processed/ synthetic/ (не коммитится)
results/       runs/ tables/ figures/ checkpoints/ (не коммитится)
```

## Ограничения этапа 1

Модели, метрики ранжирования и синтетический генератор появятся на этапах
2–5; цель `make synth` зарезервирована и заработает после этапа 2. Реальные
адаптеры пишутся на этапе 8; здесь определён только интерфейс
`src/data/adapters/base.py`.
