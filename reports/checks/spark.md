# Проверка данных, воспроизводимости ETL и Spark

Ветка: `codex/skrypin-spark` от базового коммита
`2035de4b57516f326a110f7524c11252e1d2334a` (`Yanshin_A`).
Рабочая копия: `Y6-spark` (отдельный клон, не общий каталог).
Дата проверки: 17.12.2026.

Обозначения:

- **[измерено сейчас]** — получено в этой копии на скачанном исходнике или тестами.
- **[сохранённый артефакт]** — взято из `artifacts/results.json` старого полного прогона.
- **[не проверено]** — для проверки нет исходного журнала/артефакта или полный запуск не выполнялся.

## 1. Источник, SHA-256 и выбор файла

**[измерено сейчас]** Скачан закреплённый файл:

- репозиторий: `yandex/yambda`;
- ревизия: `4dcfdd370180347ac75f6ece07d76cac196e3da4`;
- файл: `flat/50m/multi_event.parquet`;
- локальный путь: `work/raw/yambda.parquet` (игнорируется Git);
- размер: `384 465 869` байт;
- SHA-256: `b92f6c97277a554c8a7d6cfea900eca51639fd53a3e6c4fa58b82e35fd35804d` — совпадает с константой в `src/download.py`.

`src/download.py`:

- сохраняет интерфейс `download(s3, out)` и поля `source.json`
  (`repo`, `revision`, `file`, `size_bytes`);
- проверяет обе возможные копии: `work/raw/yambda.parquet` и вложенный путь
  Hugging Face `work/raw/flat/50m/multi_event.parquet`;
- проверяет SHA-256 каждой найденной копии; при повреждении выбрасывает
  `ValueError` с путём и не маскирует ошибку повторной загрузкой;
- при наличии валидной копии не вызывает `hf_hub_download`;
- при отсутствии обеих копий вызывает `hf_hub_download` с закреплённой
  ревизией и проверяет возвращённый путь.

**[измерено сейчас]** Загрузчик проверен без сети в `tmp_path` тестами
`tests/test_etl.py` (плоская копия, вложенная копия, повреждённая плоская
копия при валидной вложенной, имитация вложенного ответа
`hf_hub_download`). Дополнительно `download(None, ...)` вызван на реальном
`work/raw/yambda.parquet`: вернулся плоский путь, `source.json` содержит
поля выше, сеть не использовалась.

**[не проверено]** Реальный сетевой вызов `hf_hub_download` с вложенным
путём не запускался: исходник был скачан напрямую в
`work/raw/yambda.parquet` с той же закреплённой ревизии и проверен по
SHA-256. Ветка вложенного пути проверена офлайн-тестом с monkeypatch.

## 2. Независимая сверка исходника

**[измерено сейчас]** Скрипт на DuckDB 2.0.1 и PyArrow 19.0.1 читал
`work/raw/yambda.parquet` напрямую, без `artifacts/results.json` и без
Spark. Результаты:

| Показатель | Значение |
|---|---:|
| строк по метаданным Parquet | 47 790 449 |
| строк по `count(*)` DuckDB | 47 790 449 |
| групп строк в Parquet | 183 |
| `listen` | 46 467 212 |
| остальные типы событий | 1 323 237 |
| `played_ratio_pct > 100` | 218 145 |
| максимум `played_ratio_pct` | 159 |
| минимум `played_ratio_pct` | 0 |
| пустой `played_ratio_pct` у не-`listen` | 1 323 237 |
| пустой `played_ratio_pct` у `listen` | 0 |
| пустой `track_length_seconds` у не-`listen` | 1 323 237 |
| непустой `played_ratio_pct` у не-`listen` | 0 |
| различных `floor(timestamp / 120960)` | 215 |
| `min(timestamp)` / `max(timestamp)` | 0 / 26 000 000 |
| нарушения `uid`, `item_id`, `timestamp`, `is_organic`, `event_type` | 0 |

Распределение событий: `listen` — 46 467 212, `like` — 881 456,
`unlike` — 312 972, `dislike` — 107 776, `undislike` — 21 033.
Все 218 145 значений больше 100% относятся к `listen`, максимум 159%.
Значения не обрезаются: ETL не фильтрует и не ограничивает
`played_ratio_pct` сверху; `NULL` в процентe и длительности у реакций
сохраняются схемой как nullable-поля.

**[сохранённый артефакт]** `artifacts/results.json` старого полного
Spark-прогона содержит те же контрольные числа: `raw = clean = 47 790 449`,
распределение событий выше, `train_pairs = 7 495 635`,
`test_pairs = 1 336 690`, `catalog = 570 027`, `cutoff = 22 102 085`,
`etl_seconds = 45.13`, `fit_seconds = 30.41`,
`total_seconds = 271.68`. Это результат **старого полного запуска**, а не
измерение текущей копии.

## 3. Схема, фильтры и смысл ETL

**[измерено сейчас]** Схема исходного Parquet:

- `uid`: `uint32`; `timestamp`: `uint32`; `item_id`: `uint32`;
  `is_organic`: `uint8`; `played_ratio_pct`: `uint16`;
  `track_length_seconds`: `uint32`;
- `event_type`: `dictionary<values=string, indices=int32, ordered=0>`
  (в метаданных поля есть `_PL_ENUM_VALUES`);
- в Parquet используется LZ4 и словарное/RLE-кодирование.

`src/preprocessing.py` явно задаёт Arrow-схему и Spark-схему:
`uid`, `item_id`, `timestamp`, `track_length_seconds` — `int64`
(в Spark `uid`/`item_id` затем `int`), `is_organic`, `played_ratio_pct` —
`int32`, `event_type` — `string`. Это нужно, чтобы привести `uint*` и
dictionary-типы источника к типам, которые стабильно читает Spark 3.5,
и чтобы `NULL` оставались допустимыми.

Обработка в `etl()`:

1. PyArrow читает исходник батчами по 250 000 строк и пишет
   `normalized.parquet` (Snappy) с нормализованной схемой.
2. Spark читает нормализованный Parquet и применяет фильтры:
   `uid` в `[0, 2147483647]`, `item_id` в `[0, 2147483647]`,
   `timestamp >= 0`, `is_organic IN (0,1)`,
   `event_type IN ('listen','like','dislike','unlike','undislike')`.
   Затем `uid` и `item_id` приводятся к `int`, добавляется
   `time_bucket = floor(timestamp / 120960)`.
3. `clean.persist(MEMORY_AND_DISK)`; считаются `raw`/`clean`, сохраняется
   `etl_plan.txt`, затем пишется промежуточный `csv_stage` (CSV/Gzip).
4. В `finally` вызывается `clean.unpersist()`; после этого CSV читается
   обратно с той же схемой в `stage`.
5. `stage.repartition(96, "time_bucket")` и
   `write.partitionBy("time_bucket").parquet(..., compression="zstd")`
   формируют `processed`.

Смысл форматов: Snappy — быстрый временный нормализованный Parquet; CSV/Gzip —
явная демонстрация смены формата и промежуточная стадия, а не основной
источник моделей; итоговый Parquet/ZSTD — колоночное хранение с разбиением
по `time_bucket`. `time_bucket` — вычисляемый ключ раздела
`floor(timestamp / 120960)`, а не отдельный фильтр по `timestamp`.

**[изучено, без изменений]** `src/spark_session.py` создаёт SparkSession
`local[6]` с heap 12 ГБ, 96 shuffle-партициями, каталогами `work/scratch` и
`work/spark-events`, а на Windows подключает Java 17 через `jdk4py`, короткие
пути и Hadoop-адаптер `hadoop-bare-naked-local-fs` с проверкой SHA-256.
Изменений в этом файле не потребовалось.

**Важно про разбиение.** `96` — это число shuffle-разделов в
`repartition(96, "time_bucket")`. `partitionBy("time_bucket")` создаёт один
каталог на каждое различное значение `time_bucket`, а не 96 каталогов.
**[измерено сейчас]** В исходнике 215 различных значений `time_bucket`
(0…214); в smoke-прогоне на 100 000 строках тоже получилось 215 каталогов
`time_bucket=...`. Отсечение разделов возможно только при фильтре по
`time_bucket`; фильтр только по `timestamp` (как в `src/features.py`) не
даёт основания заявлять об ускорении за счёт partition pruning.

## 4. Размеры и условия замера

**[сохранённый артефакт]** Из `artifacts/results.json` старого полного
прогона (47 790 449 строк, `raw = clean`):

| Этап | Размер, байт | Формат |
|---|---:|---|
| `normalized.parquet` | 488 004 656 | Parquet / Snappy |
| `csv_stage` | 448 488 078 | CSV / Gzip |
| `processed` | 309 297 775 | Parquet / Zstd, `partitionBy(time_bucket)` |

Разница `488 004 656 - 309 297 775 = 178 706 881` байт; итоговый
`processed` меньше нормализованного примерно на 36,6%. Это не удаление строк
(в старом прогоне `raw = clean = 47 790 449`): различие дают сжатие ZSTD
против Snappy, partition-колонка в именах каталогов и колоночное кодирование.
Значения `bytes` в коде считаются рекурсивным суммированием всех файлов
в каталоге, поэтому включают служебные файлы каталога.

**[измерено сейчас]** Smoke-прогон на 100 000 строках дал другие размеры
(`normalized.parquet` — 1 101 587, `csv_stage` — 985 647, `processed` —
1 302 004 байта). На 215 маленьких разделах `processed` оказался больше
normalized из-за накладных расходов; эти числа **не сравнимы** с полным
прогоном и приведены только как факт пробного запуска.

**[не проверено]** Размеры полного `processed` сейчас не перемерялись:
полный `--base` закреплён за Александром и не запускался; каталог
`work/processed` полного прогона в копии отсутствует.

## 5. Кеш и unpersist

В `src/preprocessing.py` `clean.persist(MEMORY_AND_DISK)` используется для
нескольких действий над `clean` (подсчёты, план, запись CSV). Снятие кеша
перенесено в `finally` вокруг подсчётов, записи `etl_plan.txt` и записи CSV:

- при успешной записи `clean.unpersist()` выполняется сразу после
  `clean.write...csv(...)` и **до** чтения CSV обратно в `stage`;
- при ошибке записи кеш всё равно снимается, исключение пробрасывается.

**[измерено сейчас]** Тест `test_etl_unpersists_clean_when_csv_write_fails`
имитирует ошибку `DataFrameWriter.csv`, проверяет, что во время записи
`clean` был закеширован, а после исключения `is_cached == False`.

В `main.py` кеш также снимается у `pred` после каждого метода
(`pred.unpersist()`), и у `train`/`truth` после отрисовки дашборда; это
существующее поведение, не менявшееся в рамках правки.

## 6. Проверки, версии и команды

Окружение: Windows 11 Pro (10.0.26200), Python 3.11.9 (`.venv`),
PySpark 3.5.3, PyArrow 19.0.1, DuckDB 2.0.1, pytest 8.4.2,
huggingface_hub 1.33.0, jdk4py 17.0.9.2, NumPy 1.26.4, SciPy 1.15.3.
Окружение создано командами:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**[измерено сейчас]** Команды и результаты:

```text
.\.venv\Scripts\python.exe -m pytest -q tests/test_etl.py
8 passed in 12.06s

.\run.bat --test
23 passed in 18.37s
```

До правок было 15 проходящих тестов; добавлено 8 тестов в `tests/test_etl.py`
(всего 23). `tests/test_etl.py` проверяет:

- отсутствие обязательного столбца (`played_ratio_pct`) — `ValueError`;
- границы int32 для `uid`/`item_id` (`2 147 483 647` проходит,
  `2 147 483 648` и `-1` отфильтровываются), отрицательный `timestamp`;
- `is_organic IN (0,1)` (значение `2` отфильтровывается);
- допустимые и недопустимый тип события;
- `NULL` в `played_ratio_pct` и `track_length_seconds` у реакций;
- допустимое прослушивание `159%` без обрезки;
- `time_bucket` на `120959` (0) и `120960` (1);
- сравнение строк до/после CSV и Parquet через `Counter` без зависимости от
  порядка строк;
- ограничение числа строк `limit=3` и запись в `work/smoke`;
- снятие кеша при ошибке записи CSV;
- офлайн-выбор плоской/вложенной копии загрузчиком и ошибку checksum.

Первичный прогон новых тестов дал 2 падения в ожиданиях самих тестов:
Spark выводит тип partition-колонки `time_bucket` как `int` при чтении
Parquet-каталога, а кеш DataFrame не виден через `getPersistentRDDs`.
Ожидания исправлены на фактический тип и проверку `is_cached`; проверки не
отключались, код ETL не ослаблялся. После исправления — `8 passed`.

**[измерено сейчас]** Пробный запуск (не полный `--base`, 100 000 строк):

```text
.\run.bat --smoke-rows 100000
```

Завершился успешно, `total_seconds = 46.05`, `etl_seconds = 8.32`,
`fit_seconds = 7.27`, `raw = clean = 100 000`, `events`:
`listen 98 028`, `like 1 355`, `unlike 361`, `dislike 237`,
`undislike 19`. Пробный cutoff `22 828 415.0`, train 22 830 пар,
test 1 458 пар, 24 пользователя, каталог 17 482. Артефакты находятся в
`smoke-artifacts/` и `work/smoke/` (игнорируются Git). Предупреждения
Windows про `winutils.exe`/`HADOOP_HOME` и native-hadoop не помешали
завершению; ALS на пробной выборке получил нулевые метрики — это ожидаемое
следствие малого объёма и не относится к полному эксперименту.

## 7. Полный прогон, журнал Spark и ограничения

**[не проверено]** В копии и на доступных дисках не найдены:

- `artifacts/source.json`;
- `artifacts/etl_plan.txt`;
- журнал полного прогона `work/spark-events/local-*` (есть только журналы
  тестовых запусков и smoke в `work/spark-events/`).

Поэтому полный DAG, Job/Stage ID, родители и число задач старого полного
прогона по исходному журналу не проверялись. В сохранённом
`reports/Yambda_50M_Group6.pdf` есть рисунок с подписью про Job 23 и
стадии 39–43, но это вторичный материал без исходного журнала; для
рисунка полного DAG нужен журнал, который передаст Александр. Smoke-журнал
не подменяет исходный DAG.

Полный `--base` в этой копии не запускался: он закреплён за Александром.
`artifacts/results.json`, `artifacts/*.png`, `ranking/metrics.json`,
`hybrid/metrics.json` не изменялись.

## 8. Материалы для команды

### Андрею — сведения для рисунка

**[сохранённый артефакт + измерено сейчас]** Поток ETL:

```text
work/raw/yambda.parquet
  → PyArrow: batch 250 000, явная схема, normalized.parquet (Snappy)
  → Spark: raw → фильтры/приведение типов → time_bucket = floor(timestamp / 120960)
  → clean: persist(MEMORY_AND_DISK), подсчёты, etl_plan.txt
  → CSV/Gzip (этап смены формата)
  → clean.unpersist()
  → Spark: stage (чтение CSV с той же схемой)
  → repartition(96, "time_bucket")
  → Parquet/Zstd, partitionBy("time_bucket")
  → processed (215 каталогов time_bucket в исходнике/smoke)
  → split → Popularity/ALS
```

- 96 — shuffle-разделов, а не число каталогов; различных `time_bucket` —
  215 (измерено на исходнике и подтверждено на smoke).
- Отсечение по `time_bucket` возможно только при фильтре по этому столбцу;
  фильтр только по `timestamp` в `src/features.py` не даёт такого вывода.
- `clean.unpersist()` — сразу после записи CSV и до чтения CSV обратно, в
  `finally` (срабатывает и при ошибке записи).
- Полного журнала `work/spark-events/local-*` для исходного полного прогона
  нет; его должен передать Александр. Smoke-журнал создан, но это не
  исходный DAG.

### Александру и Ильдару — ревизия и граница

**[измерено сейчас + сохранённый артефакт]**

- датасет: `yandex/yambda`, ревизия
  `4dcfdd370180347ac75f6ece07d76cac196e3da4`, файл
  `flat/50m/multi_event.parquet`, SHA-256
  `b92f6c97277a554c8a7d6cfea900eca51639fd53a3e6c4fa58b82e35fd35804d`;
- граница теста `22 102 085`: история — `timestamp < 22 102 085`, тест —
  `timestamp >= 22 102 085` (граница включена в тест);
- позитив — `like` или `listen` с `played_ratio_pct > 50`; из теста
  исключены известные положительные пары и холодный старт; `K = 20`;
- контрольные численности из сохранённого полного прогона:
  1 336 690 тестовых пар у 8 998 слушателей, 7 495 635 обучающих пар,
  570 027 треков;
- правила split и оценки не менялись; `src/config.py`, `src/features.py`,
  `src/train.py`, `src/evaluate.py` не изменялись.

### Зачем Spark на одном узле

Spark нужен не столько ради объёма 384 МБ, сколько ради единого
параллельного DataFrame-пайплайна: `local[6]` выполняет фильтрацию,
проекции, join и агрегации по 47,8 млн событий распределённо по потокам
без сбора всех строк в Python; Catalyst строит ленивый план, Parquet
читается колоночно, `MEMORY_AND_DISK` кеширует очищенные данные и умеет
выгружать их на диск. Код в `local[*]` сохраняет API кластера и может быть
перенесён на несколько узлов без переписывания ETL/ALS. Для этого объёма
один узел полностью достаточен, а облако и Docker не требуются; при этом
не стоит обещать ускорение от partition pruning при фильтре только по
`timestamp`.

## 9. Git и передача

- Ветка: `codex/skrypin-spark`, база:
  `2035de4b57516f326a110f7524c11252e1d2334a`; изменения оформлены одним
  локальным коммитом поверх общей базы.
- Авторство настроено локально в `.git/config`:
  `svscrip <skripin.serzh@yandex.ru>`; глобальные настройки Git не менялись.
- Изменённые файлы: `src/download.py`, `src/preprocessing.py`,
  `tests/test_etl.py`, `reports/checks/spark.md` (последний — новый).
- В Git не добавлялись сырые данные, `.venv`, `work/`, `smoke-artifacts/`,
  журналы и чужие файлы.
- Подготовлен пакет `../spark.bundle` с единственным коммитом после общей
  базы; состав проверен `git log`, `git diff --name-only`,
  `git bundle verify` и `git bundle list-heads`.
- Изменённые файлы дополнительно сохранены с путями в
  `../skrypin_changes/` (копии `src/download.py`, `src/preprocessing.py`,
  `tests/test_etl.py`, `reports/checks/spark.md` и diff
  `../skrypin_changes/changes.patch`).
