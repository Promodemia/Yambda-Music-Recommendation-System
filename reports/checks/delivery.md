# Сверка результатов — роль Андрея Фера

Комплект предварительный: до сверки с протоколами трёх коллег.

## Источники чисел

Основной расчёт (8 998 слушателей, граница 22 102 085):

| Показатель | Значение | Источник (файл) |
|---|---:|---|
| Событий в наборе | 47 790 449 | `artifacts/results.json` → `stats.raw` |
| Граница история/тест | 22 102 085 | `artifacts/results.json` → `stats.cutoff`; `src/config.py` → `CUTOFF` |
| Обучающих пар (базовых) | 7 495 635 | `artifacts/results.json` → `stats.train_pairs` |
| Тестовых новых пар | 1 336 690 | `artifacts/results.json` → `stats.test_pairs`; дублируется assert в `hybrid.py` и `tune.py` |
| Треков в каталоге | 570 027 | `artifacts/results.json` → `stats.catalog` |
| Слушателей в тесте | 8 998 | `artifacts/results.json` → `metrics.*.users`; `ranking/metrics.json` → `test[0].users`; `hybrid/metrics.json` → `users` |
| Popularity Precision/NDCG | 4,93% / 0,0567 | `artifacts/results.json` → `metrics.Popularity` |
| Spark ALS Precision/NDCG | 8,19% / 0,0895 | `artifacts/results.json` → `metrics.ALS` |
| ALS покрытие | 3,14% | `artifacts/results.json` → `metrics.ALS.coverage` |
| User-KNN Precision/NDCG | 12,26% / 0,1416 | `ranking/metrics.json` → `test[0]` |
| Гибрид Precision/NDCG | 15,67% / 0,1776 | `hybrid/metrics.json` |
| Гибрид покрытие | 2,24% | `hybrid/metrics.json` → `coverage` |
| Гибрид попаданий | 28 196 | `hybrid/metrics.json` → `hits` |
| Гибрид oracle_precision | 0,5003 | `hybrid/metrics.json` (верхняя граница, не наблюдаемая точность) |

Дополнительный эксперимент ALS на 500 историях:

| Показатель | Значение | Источник (файл) |
|---|---:|---|
| Слушателей в тесте | 449 | `reports/als/metrics_500.json` → `stats.test_users` |
| Попаданий ALS-16 / ALS-32 (K=20) | 530 / 625 | `reports/als/metrics_500.json` → `models.ALS-16/32.at_k.20.total_hits` |

## Фактические проверки

Измерено сейчас:

- `summary.py` запущен на изолированных копиях входов с теми же относительными
  путями (`artifacts/results.json`, `ranking/metrics.json`, `hybrid/metrics.json`,
  пустой `work/spark-events`). Без ошибок созданы `comparison.png` и `dashboard.html`.
  В HTML сведены четыре модели (Popularity, ALS, User-KNN, Гибрид), все с
  `users = 8 998`, при `cutoff = 22 102 085` — проверка `summary.py` на несовпадение
  аудитории и границы пройдена. При пустом журнале Spark блок DAG честно отсутствует.
- Логика `summary.py` и `launch.py` проверена вручную (9/9 сценариев, так как pytest
  недоступен — см. ограничения): генерация без журнала, подпись при наличии журнала,
  существование `comparison.png`/`dag.png`, несовпадение числа пользователей и границы
  (обе вызывают `ValueError`), отсутствие подмены метрик, перезапись старых файлов,
  режимы `--test`/`--base` и остановка `launch.run` при первой ошибке.

Взято из сохранённых файлов (не пересчитывалось): все значения метрик из таблиц выше.

Не проверено (требует полного запуска с данными): повторное обучение моделей,
`run.bat --test` (нужны PySpark, DuckDB и pytest), журнал `work/spark-events`.

## Доступность артефактов

Зафиксировано в Git (открывается без обучения):

- `artifacts/results.json`, `artifacts/comparison.png`, `artifacts/events.png`
- `ranking/metrics.json`, `hybrid/metrics.json`, `reports/als/metrics_500.json`
- `reports/dashboard/index.html` + `comparison.png` + `events.png` (самодостаточный дашборд)
- `reports/Yambda_50M_Group6.docx`, `.pdf`, `.pptx`

Создаётся только после запуска, в Git не входит (см. `.gitignore`):

- `artifacts/dashboard.html`, `artifacts/dag.png`, `artifacts/metrics.png`
- `work/` (сырые данные, журналы Spark, промежуточные файлы)

## Оставшиеся расхождения и ограничения

1. **Python 3.11 недоступен** на этой машине (установлен только 3.12.10). Окружение
   `.venv` создано на 3.12; полный `pip install -r requirements.txt` не выполнен.
2. **PyPI недоступен** (timeout до `pypi.org` и `files.pythonhosted.org`), поэтому
   `pytest` установить не удалось. Логика тестов проверена вручную (9/9) скриптом
   на системном Python с matplotlib; `pytest`-прогон и `run.bat --test` не запускались.
3. **Точное число обучающих пар CatBoostRanker «1 423 594»** не подтверждено журналом
   (журнал `work/spark-events` в репозитории отсутствует, в сохранённых JSON этого
   числа нет). Из отчёта и презентации оно убрано и заменено качественным описанием
   («на сгенерированных парах «слушатель — кандидат» с 11 признаками»).
4. **Шрифт Courier** подставлен при пересборке PDF (в среде конвертации нет оригинального
   шрифта). Содержание PDF соответствует Word, 8 страниц, графики и таблицы сохранены.

## Версии ПО

- git 2.37.3.windows.1
- Python 3.12.10, matplotlib 3.10.9 (проверка `summary.py` и ручные тесты)
- python-docx 1.2.0, python-pptx 1.0.2 (правка Word, создание презентации)
