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

## OTTO

- **Источник** — [официальный релиз и спецификация](https://github.com/otto-de/recsys-dataset), [архив Kaggle, DOI 10.34740/KAGGLE/DSV/4991874](https://www.kaggle.com/datasets/otto/recsys-dataset). CC BY 4.0 для данных.
- **Опубликованный размер** — train 12 899 779 сессий, 1 855 603 элемента, 216 716 096 событий. Test 1 671 803 сессии, 1 019 357 элементов, 13 851 293 события. Поставщик обрезал сессии, пересекавшие свою границу train/test.
- **Проверено по первым распакованным блокам обоих файлов** — JSONL, целочисленный `session`, список `events`, целочисленные `aid` и `ts`, строковый `type`. `ts` — Unix в миллисекундах. Идентификатора пользователя и товарных категорий в схеме нет. В архиве `otto-recsys-train.jsonl` (11 307 535 945 байт в распакованном виде) и `otto-recsys-test.jsonl` (750 426 722 байта). На объединении проверены 230 567 389 событий, 14 571 582 сессии и 1 855 603 элемента. Архив — 2 127 848 819 байт, SHA-256 `d2ff7ce4b709ab6bff96adda843e42c4d094ae17d510e84822e4a9d31bbca888`. Смену типа действия можно использовать как косвенный сигнал.
- **Анализ** — глобальная симуляция на объединении двух частей. Первоначальная часть сохраняется в `source_split`; срез и разбиение EDA имеют собственные границы.

```bash
mkdir -p data/raw/otto
curl -fL 'https://www.kaggle.com/api/v1/datasets/download/otto/recsys-dataset' -o data/raw/otto/recsys-dataset.zip
python -m src.data.loaders.otto
```

Если прямой запрос недоступен, войдите на страницу набора Kaggle, скачайте архив кнопкой Download и положите его по указанному пути.

## Amazon Reviews 2023

- **Источник** — McAuley Lab, [карточка](https://amazon-reviews-2023.github.io/), [Pure IDs 5-core](https://amazon-reviews-2023.github.io/data_processing/5core.html), [Pure IDs 0-core](https://amazon-reviews-2023.github.io/data_processing/0core.html). Используются файлы до разбиения. Для этого релиза явная лицензия в просмотренной документации не найдена. Условия дальнейшего использования и распространения не проверены.
- **Схема проверена** — в CSV 0-core и 5-core заголовок `user_id,parent_asin,rating,timestamp`. Для 5-core DuckDB подтвердил `VARCHAR,VARCHAR,DOUBLE,BIGINT` в указанном порядке. Время публикации отзыва в миллисекундах Unix. Время покупки или потребления недоступно. Название раздела каталога берётся из имени файла. Более узкие категории товара в этих файлах отсутствуют.
- **Размеры 5-core проверены** — All_Beauty 2 535 отзывов, 253 автора, 356 товаров. Arts_Crafts_and_Sewing 1 786 437, 197 286, 89 958. Beauty_and_Personal_Care 6 624 441, 729 576, 207 649.
- **Протокол** — на 0-core каждой категории вычисляются общие для двух вариантов глобальные границы. Когорта из опубликованного 5-core использует будущие строки при определении принадлежности. Сравнение с 5-core, построенным только на train, показывает размер этого эффекта. EDA сохраняет контрольные суммы всех входов.

```bash
for core in 5core 0core; do
  mkdir -p "data/raw/amazon2023/$core"
  for category in All_Beauty Arts_Crafts_and_Sewing Beauty_and_Personal_Care; do
    curl -fL "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/$core/rating_only/$category.csv.gz" \
      -o "data/raw/amazon2023/$core/$category.csv.gz"
  done
done
python -m src.data.loaders.amazon2023
```

## RetailRocket

- **Источник** — [публикация RetailRocket на Kaggle](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset), [метаданные Kaggle API](https://www.kaggle.com/api/v1/datasets/list?search=retailrocket%2Fecommerce-dataset). CC BY-NC-SA 4.0, с атрибуцией, некоммерческим использованием и сохранением лицензии при распространении производных материалов.
- **Схема проверена** — `events.csv`: `timestamp`, `visitorid`, `event`, `itemid`, `transactionid`. DuckDB читает идентификаторы и время как BIGINT, `event` как VARCHAR. Время Unix в миллисекундах, `transactionid` необязателен. Виды событий: `view`, `addtocart`, `transaction`. В двух файлах свойств: `timestamp,itemid,property,value`; в дереве: `categoryid,parentid`.
- **Размеры проверены** — 2 756 101 событие, 1 407 580 ID посетителей, 235 061 товар. В двух частях свойств 20 275 902 строки, из них 788 214 записей `categoryid` с целочисленным значением. Категория присоединяется по последней доступной метке времени. Устойчивость ID посетителя между браузерами и устройствами не проверена.

```bash
mkdir -p data/raw/retailrocket
curl -fL 'https://www.kaggle.com/api/v1/datasets/download/retailrocket/ecommerce-dataset' -o data/raw/retailrocket/ecommerce-dataset.zip
python -m src.data.loaders.retailrocket
```

Если прямой запрос недоступен, войдите на страницу набора Kaggle, скачайте архив кнопкой Download и положите его по указанному пути.

## MBD-mini

- **Источник** — [ai-lab/MBD-mini](https://huggingface.co/datasets/ai-lab/MBD-mini), уменьшенный выпуск [MBD](https://huggingface.co/datasets/ai-lab/MBD). CC BY 4.0, требуется атрибуция. Используются `detail.tar.gz` и `targets.tar.gz`.
- **Транзакции проверены** — Parquet в `detail/trx/fold=*/`. `client_id` VARCHAR, `event_time` TIMESTAMP с микросекундами, `amount` FLOAT, тип, подтип, валюта и коды сторон операции INTEGER. Время в файле без часового пояса, интерпретация часового пояса не проверена. Строк 38 764 930, клиентов 98 721, 55 типов, 60 подтипов и 685 пар тип–подтип. Нет отдельного идентификатора SKU или банковского продукта в транзакционной части. Составной ID используется как токен класса операции.
- **Месячные цели проверены** — Parquet в `targets/fold=*/` с `client_id`, `mon`, четырьмя `target_1`–`target_4`, `trans_count`, `diff_trans_date` и разделом `fold`. В таблице 1 202 688 уникальных пар клиент–месяц, 100 224 клиента и 12 отчётных месяцев с февраля 2022 по январь 2023. В 12 854 строках хотя бы одна цель положительна, в 647 положительны несколько. Названия продуктов и точный смысл каждого кода не проверены. Цели относятся к будущему месяцу по описанию задачи поставщика.
- **Другие модальности** — архив `detail` также содержит эмбеддинги диалогов и геоактивность по geohash. EDA использует транзакции и месячные цели.

```bash
mkdir -p data/raw/mbd
for file in detail.tar.gz targets.tar.gz; do
  curl -fL "https://huggingface.co/datasets/ai-lab/MBD-mini/resolve/main/$file" -o "data/raw/mbd/$file"
done
python -m src.data.loaders.mbd
```

## FAR-Trans

- **Источник** — [University of Glasgow, DOI 10.5525/gla.researchdata.1658](https://researchdata.gla.ac.uk/1658/), [схема поставщика](https://researchdata.gla.ac.uk/1658/2/README.txt). CC BY 4.0, требуется атрибуция.
- **Схема проверена** — в `transactions.csv` поля `customerID,ISIN,transactionID,transactionType,timestamp,totalValue,units,channel,marketID`. В `close_prices.csv` — `ISIN,timestamp,closePrice`. В `asset_information.csv` — `ISIN,assetName,assetShortName,assetCategory,assetSubCategory,marketID,sector,industry,timestamp`. Метки в формате даты, время внутри дня неизвестно. В стоимости сделки и цене закрытия единица — евро.
- **Размеры проверены** — 388 048 сделок, из них 228 913 покупок и 159 135 продаж, 29 090 клиентов и 320 торгуемых ISIN. Период с 2018-01-02 по 2022-11-30. В таблице закрытия 703 303 строки без дублей пары ISIN–день и без неположительных цен. В справочнике активов 836 строк. Последняя доступная цена и снимок категории берутся строго до дня сделки, а пропуски остаются пропусками.

```bash
mkdir -p data/raw/far_trans
curl -fL 'https://researchdata.gla.ac.uk/1658/1/FAR-Trans.zip' -o data/raw/far_trans/FAR-Trans.zip
python -m src.data.loaders.far_trans
```

## Coveo SIGIR eCom 2021

- **Источник и условия** — [официальный репозиторий](https://github.com/coveooss/SIGIR-ecom-data-challenge). Публичный релиз для исследовательских и образовательных задач доступен по условиям Coveo. Локальные файлы, размеры и схема не проверены.
- Откройте ссылку Download из официального README, заполните форму, прочитайте и примите условия, скачайте архив и поместите его в `data/raw/coveo/`. Заглушка `python -m src.data.loaders.coveo` указывает на этот паспорт.

## Santander Product Recommendation

- **Источник и условия** — [раздел Data конкурса Kaggle](https://www.kaggle.com/competitions/santander-product-recommendation/data), [правила конкурса](https://www.kaggle.com/competitions/santander-product-recommendation/rules). На данные распространяются условия конкурса. Локальные файлы, размеры и схема не проверены.
- Войдите в Kaggle, прочитайте и примите правила конкурса, скачайте файлы из раздела Data и поместите их в `data/raw/santander/`. Заглушка `python -m src.data.loaders.santander` указывает на этот паспорт.
