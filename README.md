# seqrec-latent-dynamics

Исследование методов моделирования скрытой динамики интересов пользователей
по последовательностям событий в рекомендательных системах.

Требования описаны в `tz.docx`, порядок экспериментов — в `PLAN.md`.

**[Итоговый отчёт E1–E6](docs/benchmarks/final/README.md)** — общая матрица качества, графики, выводы по выбору моделей и ограничения исследования.

[Результаты E1 с графиками и выводами](docs/benchmarks/e1/README.md) · [Протокол и воспроизведение](docs/e1.md).
[Результаты E2 по длине истории](docs/benchmarks/e2/README.md).
[Результаты E3 по признакам событий](docs/benchmarks/e3/README.md).
[Результаты E4 на реальных данных](docs/benchmarks/e4/README.md).
[Результаты E5 по латентным представлениям](docs/benchmarks/e5/README.md).
[Результаты E6 по переносимости](docs/benchmarks/e6/README.md).

## Быстрый старт

```bash
make setup      # venv myvenv + editable install + каталоги артефактов
make test       # unit-тесты данных, генератора, метрик, моделей и поиска
make lint       # ruff + black --check
make smoke      # сквозной прогон слоя данных, пишет results/runs/
make synth      # синтетика easy: data/synthetic/easy/easy__s42__*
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

## Синтетические данные

Генератор реализует формулы (4)–(5) ТЗ: скрытые состояния `Ks ∈ [3, 8]`,
матрица переходов `A` (вероятность сохранения состояния задаётся через
`p_stay`, длительности состояний геометрические), матрица `B` с управляемой
различимостью строк, степенная популярность каталога и доля шумовых событий
`ε`. Интервалы `Δτ` и `action_type` зависят от состояния, поэтому временной и
тип-действия каналы информативны.

Пресеты (`configs/synthetic/`):

| preset | Ks | каталог | p_stay | различимость | шум |
| ------ | -- | ------- | ------ | ------------ | --- |
| easy   | 4  | 1 000   | 0.97   | 0.90         | 0.02 |
| normal | 5  | 5 000   | 0.93   | 0.60         | 0.10 |
| hard   | 6  | 20 000  | 0.82   | 0.25         | 0.25 |

Все пресеты дают 10 000 последовательностей длиной 50–200 событий. Запуск:

```bash
python -m src.synthetic.generator --config configs/synthetic/easy.yaml --seed 42
# или: make synth SYNTH_CONFIG=configs/synthetic/hard.yaml
```

Артефакты (`data/synthetic/<preset>/<preset>__s<seed>__*`):

- `events.csv` — канонические события (`user_id`, `item_id`, `action_type`,
  `timestamp`), пригодные для этапа 1;
- `ground_truth.csv` — `seq_id`, `position`, `item_id`, `action_type`,
  `timestamp`, `state_id`, `is_change_point`, `is_noise` для 100% событий;
- `params.json` — истинные `A`, `B`, `α`, `ε`, `tau_means`, распределения
  действий и стартовых состояний, а также измеренное расстояние между
  строками `B`.

Одинаковые конфиг и seed дают побитово одинаковые файлы.

## Метрики и статистика

`src/evaluation/`:

- `ranking.py` — Recall@K (=HR@K), NDCG@K, MRR, Coverage@K по полному
  каталогу, per-user значения и явная политика повторов
  (`allow`/`exclude`);
- `diagnostics.py` — NLL и Top-1 accuracy;
- `states.py` — венгерское сопоставление состояний, Accuracy, Macro-F1, ARI,
  NMI, матрица ошибок, Viterbi, фильтрация, forward-backward и линейный зонд
  `h_t → s_t` (ridge, обучение на train, оценка на test);
- `changepoints.py` — P/R/F1 с окном `±3`, задержка и число ложных
  срабатываний на 100 событий;
- `stats.py` — bootstrap по пользователям, парный Wilcoxon, mean ± std и CI;
- `efficiency.py` — время, p50/p95 инференса, число параметров, пик памяти.

Сэмплированные негативы в `ranking.py` намеренно не поддерживаются: протокол
использует полное ранжирование каталога.

## Классические модели

`src/models/` содержит единый интерфейс `fit / predict_scores /
predict_state / get_params` и реализации `MostPop`, `DecayPop`, `ItemKNN`,
`SessionKNN`, `MarkovChain`, `DiscreteHMM` (Baum-Welch EM, Viterbi и
фильтрация, без зависимости от `hmmlearn`). `src/training/search.py`
реализует детерминированный поиск гиперпараметров с фиксированным бюджетом и
журналом испытаний. Бюджет и сетки зафиксированы в
`configs/models/classic.yaml`.

## Нейросетевые модели

`src/models/gru4rec.py` и `src/models/sasrec.py` реализуют GRU4Rec и SASRec с
единым API `fit / predict_scores / predict_scores_batch / encode /
get_params`. Общие компоненты вынесены в `src/models/nn_common.py`:
next-item датасет и collate, item/action/temporal эмбеддинги, каузальное
self-attention, позиционные эмбеддинги и потери CE/BPR/top-k. Негативы
сэмплируются только в обучающих потерях, инференс идёт по полному каталогу.

`src/training/loop.py` даёт детерминированный цикл с early stopping по val,
клиппингом градиентов, best/last чекпоинтами и CSV-логгером. Общий бюджет
эпох и поиска для обеих моделей зафиксирован в
`configs/models/neural.yaml`.

E1 сравнивает модели по NDCG@10 после выбора гиперпараметров на `val`.
Конфиги полного и компактного бенчмарков находятся в `configs/experiments/`.

## Результаты прогонов

Каждый прогон пишет:

- `results/runs/{dataset}__{model}__{preset}__s{seed}__{hash8}.json` — полный
  конфиг, `git_commit`, `config_hash`, метрики, окружение;
- строку на метрику в `results/runs/runs.csv` с полями `run_id`, `git_commit`,
  `config_hash`, `dataset`, `preset`, `model`, `seed`, `split`, `K`, `metric`,
  `value`, `runtime_sec`, `peak_mem_mb`, `n_params`.

`make smoke` проверяет этот контракт на игрушечных данных.
`make exp-main` запускает E1 на трёх полных пресетах, затем строит бенчмарк.
`make bench-e1-cpu` использует компактные данные и бюджет для сравнения на CPU.
Для построения графиков установите `pip install -e '.[benchmark]'`.

## Структура

```text
configs/       base.yaml + synthetic/ + models/{classic,neural}.yaml + каталоги
src/common/    конфиг, seed, логирование, run_id, запись результатов
src/data/      schema, preprocess, splits, dataset, sessionize, adapters/
src/synthetic/ generator.py (скрытые состояния, A/B, шум, ground truth)
src/evaluation/ ranking, diagnostics, states, changepoints, stats, efficiency
src/models/    base, popularity, knn, markov, hmm, nn_common, gru4rec, sasrec
src/training/  search.py + loop.py (бюджет, early stopping, чекпоинты)
experiments/   E0, запуск и отчёты E1, параллельный запуск E1 на Modal
tests/         unit-тесты данных, генератора, метрик, моделей и поиска
data/          raw/ processed/ synthetic/ (не коммитится)
results/       runs/ tables/ figures/ checkpoints/ (не коммитится)
```

## Реальные данные

[Паспорта датасетов](docs/datasets.md) и разведочный анализ в `notebooks/eda/`
подготовлены для E4. Адаптеры обучения и сравнение моделей на реальных данных
относятся к следующему этапу.
