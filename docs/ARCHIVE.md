# Ранги по сохранённым матрицам

Чтобы сравнить модели на шагах 50 и 100, достаточно [таблиц из репозитория](../data/README.md). Сами матрицы хранятся в отдельном ZIP. Чтобы пересчитать спектры, нужен этот ZIP.

## Сравнение моделей

```sh
python -m lw_hesse.archive summary \
  --audit data/evidence/checkpoints-rank-audit.csv \
  --census data/evidence/checkpoints-rank-census.csv
```

В JSON указано, сколько моделей есть на каждом шаге и на скольких задачах сохранились все три сети. На таких задачах команда сравнивает малую сеть со средней, а среднюю - с широкой. Отношения `rank/p` и `rank/m` она сравнивает без округления. По умолчанию `rtol = 1e-6`. Таблицы проверки точности можно передать через `--precision`, по одному аргументу на файл.

| Выборка                                   | Шаг 50 | Шаг 100 |
| ----------------------------------------- | -----: | ------: |
| Все модели на каждом шаге                 |  72/76 |   71/73 |
| Полные тройки на каждом шаге              |  70/72 |   66/66 |
| Одни и те же модели на обоих шагах        |  70/73 |   71/73 |
| Одни и те же полные тройки на обоих шагах |  66/66 |   66/66 |

В каждой дроби первое число показывает, сколько моделей дали ранг `m x min(4, d+1)`, второе - сколько моделей сравнивали. Из 73 моделей, которые есть на обоих шагах, ранг изменился только у `Make Biclusters/no`: с 1 до 2. В 22 задачах, где на обоих шагах есть все три сети, ранг ни у одной сети не изменился.

## Получить таблицы из ZIP

Проверьте, что в ZIP есть записи `results/2025-05-20 21:34:23/<dataset>/<no|sure|huge>/<step>-data.pkl` и `common_results.txt` с именами и типами задач. [Код чтения архива](../src/lw_hesse/archive/reader.py) достаёт из записей Torch только численные данные, не вызывая `pickle.load` и `torch.load`. При неизвестном типе, выходе за границы записи или неверной размерности он остановится с ошибкой.

```sh
mkdir -p runs/archive
python -m lw_hesse.archive coverage --archive measurements.zip --output runs/archive/coverage.csv
python -m lw_hesse.archive export --archive measurements.zip --output runs/archive/step50.csv
python -m lw_hesse.archive inventory --input runs/archive/step50.csv --output runs/archive/models.csv
python -m lw_hesse.archive audit --archive measurements.zip --baseline runs/archive/step50.csv \
  --output runs/archive/ranks
python -m lw_hesse.archive summary --audit runs/archive/ranks/rank-audit.csv \
  --census runs/archive/ranks/census.csv
```

Записывайте результаты в новые файлы. `export` собирает таблицу шага 50, а `audit` сверяет её с архивом по размерам и контрольным суммам и считает ранги на обоих шагах. `audit` берёт настройки из пакета, если не передать другой файл через `--config`.

Чтобы проверить, все ли записи на нужных шагах на месте, передайте `--index index.csv`. Этот список нужно заранее получить из полного архива. В нём должны быть столбцы `time_folder,dataset,variant,step,member,bytes,crc32`.

Если нужно перенести расчёт на другую машину, можно взять только записи шагов 50 и 100:

```sh
python -m lw_hesse.archive pack --archive measurements.zip --steps 50 100 --output runs/archive/steps.zip
python -m lw_hesse.archive audit --bundle runs/archive/steps.zip --baseline runs/archive/step50.csv \
  --output runs/archive/ranks-from-bundle
```

В `audit` можно передать несколько файлов через `--bundle`, но записи в них не должны повторяться. Для `export --bundle` соберите отдельный ZIP, только с записями шага 50. `pack` копирует записи как есть. Они должны быть сжаты методом Deflate и не зашифрованы. При ошибке `pack` может оставить неполный ZIP.

## Проверка спектров по элементам матрицы

В каталоге, который вы передаёте в `--root`, должна лежать таблица `data/evidence/checkpoints-rank-audit.csv`. Для режима `small` нужна ещё одна: `results/neuron-block-audit.csv`. Её выдаёт `archive audit`. Таблицы и ZIP из `--bundle` должны относиться к одним и тем же записям.

После `audit` и `pack` из предыдущего раздела разложите таблицы в отдельном каталоге и запустите проверку:

```sh
mkdir -p runs/archive/precision-input/data/evidence runs/archive/precision-input/results
cp runs/archive/ranks/rank-audit.csv \
  runs/archive/precision-input/data/evidence/checkpoints-rank-audit.csv
cp runs/archive/ranks/neuron-block-audit.csv runs/archive/precision-input/results/
python -m lw_hesse.archive precision --kind small --root runs/archive/precision-input \
  --bundle runs/archive/steps.zip --output runs/archive/small.csv
python -m lw_hesse.archive precision --kind large --root runs/archive/precision-input \
  --bundle runs/archive/steps.zip --output runs/archive/large.csv
python -m lw_hesse.archive precision --kind symmetric --root runs/archive/precision-input \
  --bundle runs/archive/steps.zip --output runs/archive/symmetric.csv
```

Для малых матриц команда сравнивает сохранённый спектр с собственными значениями `(H+H^T)/2`. У крупных она проверяет, что между блоками нейронов стоят нули. Порядок параметров здесь такой: сначала строки весов, потом смещения. Режим `large` диагонализует блоки исходной матрицы, если она симметрична. Режим `symmetric` берёт её симметричную часть при допустимом отклонении от симметрии. Если проверка не проходит, результата пересчёта нет. Для каждого спектра свой порог. В ранг идут собственные значения, для которых `abs(lambda) > atol + rtol x max(abs(lambda))`.
