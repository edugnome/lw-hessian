# Обучение сетей на нескольких наборах данных

В [реестре](../src/lw_hesse/batch/registry.py) 17 задач классификации и 15 задач регрессии. Для каждой задачи там указаны функция потерь, оптимизатор, число шагов и три варианта сети. В коде они называются `no`, `sure`, `huge`, в статье - `small`, `optimal`, `huge`. Здесь `optimal` обозначает среднюю по ширине сеть.

## Выбор моделей и запуск

```sh
lw-hesse batch --list
lw-hesse batch --dataset all --variant all --profile observed --cohort complete --dry-run
lw-hesse batch --dataset Iris --dataset Diabetes --variant no --profile observed \
  --device cpu --data-dir inputs --output-dir runs/two-models --smoke
```

`--dataset` и `--variant` можно указать несколько раз. `--dry-run` перечисляет задания, не загружая данные. Профиль `configured` берёт размеры из [конфигурации](../src/lw_hesse/batch/architectures.py), всего 96 моделей. `observed` берёт размеры из [сохранённых весов](../src/lw_hesse/batch/observed_profiles.json): 76 моделей на 26 задачах. На 24 задачах сохранились измерения для всех трёх вариантов. `--cohort complete` оставляет только эти задачи. Функция активации в обоих профилях берётся из конфигурации.

С `--smoke` сеть сделает один шаг и запишет снимок. При полном обучении она берёт по четыре примера на шаг и записывает снимки каждые 50 шагов. Если потери опускаются ниже 0,01, обучение заканчивается. Для `no` и `huge` есть ещё предел в 900 шагов. Начальные веса и порядок мини-выборок случайны. Признаки стандартизуются до разбиения на обучение и тест, поэтому тестовые примеры тоже влияют на средние и масштабы.

## Данные и метки классов

Встроенные и синтетические наборы уже есть в scikit-learn. Остальные таблицы скачайте с сайтов из списка ниже. Подготовьте файлы в указанном формате и положите их в каталог, который передадите через `--data-dir`.

| Набор                                                                                                  | Как подготовить файл                                                                                                                                                                                                |
| ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Adult Income](https://archive.ics.uci.edu/dataset/2/adult)                                            | `adult.csv` с заголовком. Нужны `age`, `educational-num`, `gender`, `hours-per-week`, `income`. Уберите пробелы вокруг `Male` и `Female` в столбце `gender`. В `income` загрузчик сам убирает пробелы и выделяет класс `>50K`. |
| [Airfoil Self-Noise](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise)                       | `airfoil_self_noise.csv`, разделитель - табуляция, заголовка нет. Пять признаков, цель в последнем столбце.                                                                                                         |
| [Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) | `concrete_data.csv` с заголовком, восемь признаков и прочность в последнем столбце.                                                                                                                                 |
| [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)                 | `creditcard.csv` с заголовком и столбцами `Time`, `V1`–`V28`, `Amount`, `Class`. Метка `Class` идёт последней.                                                                                                      |
| [Energy Efficiency](https://archive.ics.uci.edu/dataset/242/energy+efficiency)                         | `energy_efficiency.csv` с заголовком `X1`–`X8`, `Y1`, `Y2`. Цель - `Y1`. Остальные девять столбцов, включая `Y2`, идут на вход.                                                                                     |
| [SpamBase](https://archive.ics.uci.edu/dataset/94/spambase)                                            | `spambase.csv`, 57 числовых признаков и метка в последнем столбце. Добавьте в файл UCI строку с названиями столбцов. Иначе загрузчик прочитает первый пример как заголовок.                          |
| [Titanic](https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv)                             | `titanic.csv` из seaborn со столбцами `sex`, `age`, `fare`, `class`, `survived`.                                                                                                                                    |
| [House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)   | Обучающий `train.csv` под именем `house_prices.csv`. Нужны `OverallQual`, `GrLivArea`, `GarageCars`, `TotalBsmtSF` и `SalePrice`. Для 24 задач статьи этот файл не нужен.                                           |

`lw-hesse check-inputs --data-dir inputs --output runs/input-check.json` проверяет входы всех 32 задач.

По умолчанию (`--class-policy strict`) метки классов должны быть целыми числами от нуля до `m − 1`, где `m` - число выходов. У Make Checkerboard два выхода и метки `0` и `2`. Достаточно перенумеровать метки с нуля. У Make Biclusters четыре класса, поэтому нужно ещё увеличить число выходов. Для запуска всех задач подойдут оба параметра вместе:

```sh
lw-hesse batch --dataset all --variant all --class-policy fit-labels --adapt-output \
  --data-dir inputs --output-dir runs/all-models
```

`fit-labels` сортирует метки обучающей выборки и нумерует их с нуля. Команда остановится с ошибкой, если в тестовой выборке встретится класс, которого не было в обучающей. `--adapt-output` разрешает добавить выходы. В `methodology.classification` можно посмотреть обе нумерации, размер выхода из конфигурации (`configured_output_dim`) и размер, с которым сеть обучалась (`runtime_output_dim`).

Для регрессии по умолчанию используется поэлементная MSE. С `--regression-loss all-pairs` каждый прогноз сравнивается со всеми целями той же мини-выборки. Режим указан в `methodology.regression_loss`.

## Что записывается

Один снимок - это файл `<output>/<dataset>/<variant>/<step>-data.json`. В нём есть номер шага, метрики, настройки и данные по слоям (`layer.0`, `layer.1`, …). Градиенты берём до шага оптимизатора, веса и гессиан - после. При ранней остановке запись на нужном шаге может не появиться: остановку проверяем до записи. Для трёх и более классов AUC не считаем, а в поле записываем `0`.

По умолчанию [блочный расчёт](../src/lw_hesse/batch/compact.py) пишет в `hessian_compact` размерность, статус, ранг и спектр:

- `computed`: гессиан гладкой активации рассчитан.
- `structural_zero`: гессиан аффинного слоя или ReLU вне излома точно нулевой. Вектор нулей не записывается.
- `undefined_at_kink`: в точке излома классический гессиан не определён, `rank: null`.

`--hessian dense` добавляет [плотную матрицу](../src/lw_hesse/batch/dense.py). По умолчанию можно посчитать слой с числом параметров до 1024. Другой предел задаёт `--dense-max-parameters`. Поля `hessian` и `hessian_eigenvalues` содержат матрицу и её собственные значения. Поля `weights_statistics`, `bias_statistics`, `gradient_statistics`, `bias_gradient_statistics` и `hessian_statistics` описывают элементы массивов; `hessian_eigenvalue_statistics` - собственные значения. Для первого слоя спектр, ранг и сводные показатели в отдельных полях не заполняются. Результат блочного расчёта остаётся в `hessian_compact`. В точке излома плотный расчёт использует производные, которые возвращает PyTorch. Такой случай отмечен в `hessian_compact.status`.

`signed_extreme_ratio` в компактной записи и `hessian_signed_extreme_ratio` в плотной - отношение наибольшего собственного значения к наименьшему с учётом знака. Неопределённые и бесконечные значения записываются как `null`.

Сравнение сетей на шаге 50:

```sh
lw-hesse batch-summary --run runs/all-models --step 50 --output runs/step50.json
```

Сводка берёт весь спектр второго скрытого слоя и заново считает ранг со своим порогом. Порог сводки может отличаться от допуска, по которому считали `hessian_compact.rank` в снимке. Работа с сохранёнными матрицами описана [отдельно](ARCHIVE.md).
