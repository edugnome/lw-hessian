# Воспроизведение расчётов

Чтобы проверить числа из статьи, установите пакет и запустите `make reproduce OUT=runs/replay` из корня репозитория. [Измерения](data/README.md) уже лежат в репозитории. Ниже есть и команды для нового обучения: отдельно для [Iris и Diabetes](#повторить-контрольную-серию-с-обучением) и [24 задач основной серии](#новое-обучение-на-тех-же-24-задачах).

## Установка и первая проверка

Расчёты проверены на Linux x86_64 с CPython 3.12, NumPy 2.4.4 и PyTorch 2.11.0 для CPU. Из корня репозитория:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu'
python -m pip install 'pytest==9.0.3' '.[study,test]'
python -m pytest -q
lw-hesse operator-checks --output checks.csv
```

После установки эти проверки работают без сети. В `checks.csv` будет 18 строк с эталонным и вычисленным значениями, ошибкой и допуском. Например, `tanh_autodiff` сравнит аналитическую матрицу с результатом автоматического дифференцирования, а `relu_zero` проверит, что вне излома вторые производные ReLU равны нулю. Если всё прошло, во всех строках будет `pass`. При повторном запуске дайте файлу другое имя, чтобы сохранить предыдущий отчёт.

Для проверки стиля и типов нужны дополнительные зависимости:

```sh
python -m pip install '.[study,test,lint]'
make lint
make typecheck
```

## Команды Make

Для этих команд нужен GNU Make. Можно активировать окружение или указать `PYTHON=/путь/к/python`. Просто `make` покажет список команд. Для `OUT` каждый раз выбирайте новый каталог.

| Команда                                               | Результат                                                                                                          |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `make test`                                           | Отчёт pytest. Чтобы проверить и сохранённые измерения, задайте `LW_HESSE_SAVED_ROOT=.`.                            |
| `make smoke OUT=runs/first-check`                     | `operator.csv`, по одному шагу обучения трёх сетей Iris и `iris-summary.json`.                                     |
| `make batch-plan`                                     | Списки 96 настроенных моделей, 76 моделей с измерениями и 72 моделей из полных троек. Только список, без обучения. |
| `make archive-summary OUT=runs/archive`               | `archive-summary.json` по двум таблицам рангов и состава выборки.                                                  |
| `make verify-saved`                                   | Сверка 144 контрольных измерений, отчёт в терминале.                                                               |
| `make reproduce OUT=runs/replay`                      | Оба расчёта выше, отчёты `archive-summary.json` и `controls.txt`.                                                  |
| `make batch-train DATA_DIR=inputs OUT=runs/new-batch` | Обучение 96 моделей на 32 задачах; для внешних наборов нужны [таблицы](docs/BATCH.md#данные-и-метки-классов).      |
| `make controls-fresh OUT=runs/new-controls`           | Новый отбор ширин и обучение на встроенных Iris и Diabetes.                                                        |

По умолчанию Make ищет измерения в текущем каталоге (`EVIDENCE_ROOT=.`). Если храните их отдельно, укажите путь в `EVIDENCE_ROOT`.

## Откуда взять измерения

[Комплект](data/README.md) уже есть в репозитории. Если хотите хранить измерения отдельно, скопируйте файлы вместе с папками `data/` и `results/`. Должно получиться так:

```text
<комплект>/
  data/evidence/
    checkpoints-rank-audit.csv
    checkpoints-rank-census.csv
    width-choice.json
    width-probes/manifest.csv и 36 файлов NPZ из манифеста
  results/
    width-selection.csv
    width-controls.csv
```

Если исходный ZIP уже есть, запустите [команды для архива](docs/ARCHIVE.md#получить-таблицы-из-zip). `archive audit` создаст `rank-audit.csv` и `census.csv`. Положите их в `data/evidence/` под именами `checkpoints-rank-audit.csv` и `checkpoints-rank-census.csv`. Теперь можно запустить `make archive-summary`.

## Повторить контрольную серию с обучением

Iris и Diabetes уже есть в scikit-learn. В [окружении из инструкции по установке](#установка-и-первая-проверка) запустите:

```sh
make controls-fresh PYTHON=python OUT=runs/new-controls
```

Сначала команда подберёт ширины по проверочной выборке, затем обучит 18 сетей с другими начальными весами. В [протоколе](docs/CONTROLS.md#условия-эксперимента) указано, как делятся данные и какие значения `seed` используются на каждом этапе. На шагах 50 и 1000 команда возьмёт из одной и той же восьмёрки первые 1, 2, 4 и 8 примеров и посчитает спектр на каждой такой выборке.

Чтобы сравнить новый `width-controls.csv` с [таблицей статьи](results/width-controls.csv), сопоставьте строки по столбцам `task`, `role`, `width`, `seed`, `step`, `B`. Начните с основного опыта, где `step=50` и `B=4`. Сравните ширину, спектр, ранг, ранг на нейрон и отношение ранга к числу параметров. У нового прогона будут другие идентификаторы. Чтобы проверить исходный комплект статьи, запустите `make verify-saved`.

## Новое обучение на тех же 24 задачах

Положите в `inputs/` семь таблиц из [списка данных](docs/BATCH.md#данные-и-метки-классов). `house_prices.csv` для этого прогона не нужен. Остальные наборы возьмёт или сгенерирует scikit-learn. Запустите из корня репозитория:

```sh
lw-hesse batch --dataset all --variant all --profile observed --cohort complete \
  --class-policy fit-labels --device cpu --data-dir inputs --output-dir runs/new-24
lw-hesse batch-summary --run runs/new-24 --step 50 --output runs/new-24-step50.json
lw-hesse batch-summary --run runs/new-24 --step 100 --output runs/new-24-step100.json
```

`observed` берёт размеры слоёв из сохранённых измерений. `--cohort complete` оставляет 24 задачи, для которых сохранились все три варианта, всего 72 модели. `fit-labels` переводит метки Make Checkerboard из `0, 2` в `0, 1`, не меняя размер выхода. В `*-data.json` записываются параметры, градиенты и спектры. Сводка использует второй скрытый слой. Если сеть остановилась раньше нужного шага, в сводке будет `no_checkpoint`.

После нового обучения команда считает гессианы отклика на тех весах и входах, которые получились в этом прогоне. Какой именно гессиан и на каких примерах считали в основной серии, неизвестно. Для проверки чисел статьи используйте сохранённые измерения.

## Запуски основной серии

`make batch-plan` покажет, какие модели можно запустить. Для проверки таблиц и меток всех 32 задач есть отдельная команда:

```sh
lw-hesse check-inputs --data-dir inputs --output runs/input-check.json
```

Если не хватает файла или метки несовместимы с размерами слоя, команда завершится с ненулевым кодом и укажет причину в JSON. Например, у Make Biclusters четыре класса при двух выходах. При новом обучении `fit-labels` сохраняет все классы, а `--adapt-output` разрешает увеличить число выходов до четырёх. Для проверки всех задач нужны внешние таблицы, в том числе `inputs/titanic.csv`.

```sh
lw-hesse batch --dataset all --variant all --profile configured \
  --class-policy fit-labels --adapt-output --data-dir inputs --output-dir runs/all-configured
lw-hesse batch-summary --run runs/all-configured --step 50 --output runs/all-configured-step50.json
```

Для быстрой проверки возьмите Iris. С `--smoke` команда сделает один шаг обучения и запишет снимок для каждой сети:

```sh
mkdir -p inputs
lw-hesse batch --dataset Iris --variant all --profile observed --smoke \
  --data-dir inputs --output-dir runs/iris-check
lw-hesse batch-summary --run runs/iris-check --step 1 --output runs/iris-summary.json
```

Без `--smoke` число обновлений зависит от задачи, а снимки пишутся каждые 50 шагов, пока обучение не остановится. [Параметры обучения и формат снимков](docs/BATCH.md).

## Пересчитать результаты из статьи

Те же команды, которые вызывает `make reproduce`, можно запустить по отдельности:

```sh
lw-hesse archive summary --audit data/evidence/checkpoints-rank-audit.csv \
  --census data/evidence/checkpoints-rank-census.csv
lw-hesse controls verify-saved --root .
```

В первой сводке должно быть 76 состояний на шаге 50, из них 72 в полных тройках, и 73 состояния на шаге 100. Среди 73 моделей со снимками на обоих шагах ранг изменился только у `Make Biclusters/no`: вырос с 1 до 2. Вторая команда повторит выбор ширин по 60 оценкам и сверит 144 спектра по сохранённым входам и весам.

## Получить ранг по готовому спектру

В поле `eigenvalues` запишите весь спектр, а в `width` - число нейронов. Нужны все собственные значения, потому что ранг показывает, сколько из них прошло порог.

```sh
printf '%s\n' '{"eigenvalues":[-2,0,1e-7,1],"width":2}' > spectrum.json
lw-hesse spectrum-rank --input spectrum.json --output rank.json
```

Получится `rank = 2`, `rank_over_p = 0.5` и `rank_over_m = 1.0`. Значение −2 учитывается по модулю, а `1e-7` остаётся ниже порога. Допуски по умолчанию: `--atol 1e-10 --rtol 1e-6`.

## Получить спектр по входам и параметрам

```sh
printf '%s\n' '{"z":[[1,0],[0,1]],"weight":[[0.3,0.7]],"bias":[0.2]}' > block.json
lw-hesse measure-block --input block.json --output measurement.json
```

Здесь `z` содержит два входных примера, `weight` - строку весов одного нейрона, `bias` - его смещение. Блочный расчёт находит спектр без построения матрицы всего слоя. В `measurement.json` ожидаются три собственных значения гессиана отклика `tanh`, ранг 2, доля ранга 2/3 и ранг на нейрон 2. На тех же входах и параметрах контроль ReLU даёт `relu_rank = 0`.

## Подставить параметры своего слоя

Всю матрицу гессиана можно получить через `measure_block` из `lw_hesse.hessian.operator`:

```python
import torch
from lw_hesse.hessian.operator import measure_block

x = torch.tensor([[1., 0.], [0., 1.]], dtype=torch.float64)
w = torch.tensor([[0.3, 0.7]], dtype=torch.float64)
b = torch.tensor([0.2], dtype=torch.float64)
result = measure_block(x, w, b, "tanh", atol=1e-10, rtol=1e-6)
assert result.hessian is not None and result.hessian.shape == (3, 3)
assert result.spectral.rank == 2
```

Передайте в `x` матрицу входов размера `B x d`, в `w` матрицу весов `m x d`, в `b` вектор из `m` смещений. Для второго скрытого слоя `x` - выходы первого слоя. Используйте один и тот же числовой тип для `x`, `w` и `b`. В гессиане параметры идут по строкам матрицы весов, затем идут смещения. Если число параметров превышает лимит (по умолчанию 256), матрица и ранг будут `None`.

Ранг `r` равен числу собственных значений, для которых `abs(lambda) > atol + rtol x max(abs(lambda))`. В статье ранг делится на число параметров `m(d+1)` или на число нейронов `m`. Для сравнения с основной серией явно передайте `atol=1e-10` и `rtol=1e-6`.
