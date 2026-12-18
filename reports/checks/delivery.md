# Сверка результатов и локальная сборка — роль Андрея Фера

Комплект предварительный: до полного повторного прогона с данными.

## Сборка группы `group6-check`

SHA сборки: `2a0a6c24a2c3352fb82c51ccf02310a4f19d3d35`.
Ветка создана от `fer` (`c05d83b`); общая база `2035de4b57516f326a110f7524c11252e1d2334a`
является предком всех четырёх вершин. Слияния выполнены через `git merge --no-ff --no-edit`,
авторство коммитов участников сохранено.

| Участник | SHA | Ветка (фактически) |
|---|---|---|
| Андрей Фер | `c05d83b` | `fer` |
| Александр Яньшин | `6443c8d` | `Yanshin_A` |
| Ильдар Исангузин | `e7e0238` | `codex/isanguzin-ranking` |
| Сергей Скрипин | `51b51d7` | `skripin` |

Расхождения по именам: в протоколе Сергея указана ветка `codex/skrypin-spark`, на
`origin` фактически ветка `skripin` с тем же коммитом и автором `svscrip
<skripin.serzh@yandex.ru>`; содержимое совпадает с допустимыми путями таблицы.
У Ильдара в протоколе упомянут zip из-за не настроенного автора, но на `origin` есть
коммит с автором `Ильдар Исангузин <prmodemiagd@gmail.com>` — использован он.

## Источники чисел

Основной расчёт (8 998 слушателей, граница 22 102 085):

| Показатель | Значение | Источник (файл) |
|---|---:|---|
| Событий в наборе | 47 790 449 | `artifacts/results.json` → `stats.raw` |
| Граница история/тест | 22 102 085 | `artifacts/results.json` → `stats.cutoff`; `src/config.py` → `CUTOFF` |
| Обучающих пар (базовых) | 7 495 635 | `artifacts/results.json` → `stats.train_pairs` |
| Тестовых новых пар | 1 336 690 | `artifacts/results.json` → `stats.test_pairs` |
| Треков в каталоге | 570 027 | `artifacts/results.json` → `stats.catalog` |
| Слушателей в тесте | 8 998 | `results.json`, `ranking/metrics.json`, `hybrid/metrics.json` |
| Popularity Precision/NDCG | 4,93% / 0,0567 | `artifacts/results.json` → `metrics.Popularity` |
| Spark ALS Precision/NDCG | 8,19% / 0,0895 | `artifacts/results.json` → `metrics.ALS` |
| ALS покрытие | 3,14% | `artifacts/results.json` → `metrics.ALS.coverage` |
| User-KNN Precision/NDCG | 12,26% / 0,1416 | `ranking/metrics.json` → `test[0]` |
| Гибрид Precision/NDCG | 15,67% / 0,1776 | `hybrid/metrics.json` |
| Гибрид покрытие | 2,24% | `hybrid/metrics.json` → `coverage` |
| Гибрид попаданий | 28 196 (сумма) | `hybrid/metrics.json` → `hits` |
| User-KNN средних попаданий | 2,453 | `ranking/metrics.json` → `test[0].hits` |
| Время обучения ранжировщика | 6,72 с | `hybrid/metrics.json` → `ranker_fit_seconds` |

Дополнительный эксперимент ALS на 500 историях: 449 слушателей в тесте,
`reports/als/metrics_500.json` (`stats.test_users`).

## Фактические проверки

Измерено сейчас:

- Четыре протокола `reports/checks/{spark,als,hybrid,delivery}.md` прочитаны и
  сопоставлены: ревизия `4dcfdd370180347ac75f6ece07d76cac196e3da4`, граница
  `22 102 085`, `K = 20`, аудитория 8 998 (полный тест) и 449 (500 историй),
  периоды `[18 200 000, 22 102 085)` для обучения CatBoost и `[22 102 085, 26 000 001)`
  для теста — согласованы.
- `summary.py` запущен на копиях реальных входов: без ошибок собраны
  `comparison.png` и `dashboard.html`; четыре модели выведены с Precision@20
  4,93% / 8,19% / 12,26% / 15,67% и NDCG@20 0,0567 / 0,0895 / 0,1416 / 0,1776,
  все с `users = 8 998` при `cutoff = 22 102 085`. Офлайн-дашборд
  `reports/dashboard/index.html` содержит те же числа; изображения открываются
  локально без сети.
- Входные ветки проверены `git diff --check` (без ошибок), на отсутствие секретов,
  по допустимым путям и авторам. Файлы участников не пересекаются, слияние без конфликтов.

Взято из сохранённых файлов (не пересчитывалось): значения метрик из таблиц выше.

Не проверено (требует полного запуска с данными): `run.bat --test`, повторное
обучение моделей, журнал полного Spark-прогона.

## Доступность артефактов

Зафиксировано в Git (открывается без обучения):

- `artifacts/results.json`, `artifacts/comparison.png`, `artifacts/events.png`
- `ranking/metrics.json`, `hybrid/metrics.json`, `reports/als/metrics_500.json`
- `reports/dashboard/index.html` + `comparison.png` + `events.png` (самодостаточный дашборд)
- `reports/Yambda_50M_Group6.docx`, `.pdf`, `.pptx`
- `reports/checks/{spark,als,hybrid,delivery}.md`

Создаётся только после запуска, в Git не входит: `artifacts/dashboard.html`,
`artifacts/dag.png`, `artifacts/metrics.png`, `work/`, модели и выдачи в Parquet.

## Оставшиеся расхождения и ограничения

1. Пакеты `spark.bundle` и `hybrid.bundle` в `handoff/` отсутствовали; ветки
   участников получены из `origin` (fetch конкретных refs, без обновления
   именованных веток). Александр взят из локальной `Yanshin_A` = `origin/Yanshin_A`.
2. Ветка Сергея на `origin` называется `skripin`, а не `codex/skrypin-spark`
   (см. выше); содержимое и автор совпадают.
3. Python 3.11 недоступен (есть 3.12.10), PyPI недоступен — `pytest` не установлен.
   `run.bat --test` в этой копии не выполнялся; логика `summary.py`/`launch.py`
   проверена вручную (9/9). Числа тестов в протоколах коллег (23, 26, 22) получены
   в их окружениях.
4. Точное число обучающих пар CatBoostRanker «1 423 594» не подтверждено журналом —
   из отчёта и презентации убрано.
5. При пересборке PDF подставлен шрифт Courier (в среде конвертации нет оригинала);
   содержание соответствует Word.

## Версии ПО

- git 2.37.3.windows.1
- Python 3.12.10, matplotlib 3.10.9 (проверка `summary.py` и ручные тесты)
- python-docx 1.2.0, python-pptx 1.0.2 (правка Word, создание презентации)
