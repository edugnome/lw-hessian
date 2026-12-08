# Работает с пакетом, установленным для выбранного Python. Сеть не требуется.
.DEFAULT_GOAL := help
PYTHON ?= python3
DATA_DIR ?= inputs
EVIDENCE_ROOT ?= .
OUT ?=
export PYTHON DATA_DIR EVIDENCE_ROOT OUT
CLI = "$$PYTHON" -m lw_hesse

.PHONY: help test lint typecheck smoke batch-plan batch-train controls-fresh archive-summary verify-saved reproduce
help:
	@printf '%s\n' \
	  'make test                                  - тесты пакета' \
	  'make lint / make typecheck                 - Ruff / mypy для src и tests' \
	  'make smoke OUT=runs/smoke                  - проверки оператора и по одному шагу трёх сетей Iris' \
	  'make batch-plan                            - состав серий без обучения' \
	  'make reproduce OUT=runs/replay             - сводка и проверка измерений из комплекта статьи' \
	  'make archive-summary OUT=runs/archive      - только архивная сводка' \
	  'make verify-saved                           - только проверка контрольных измерений' \
	  'make batch-train DATA_DIR=inputs OUT=…     - новое длительное обучение массовой серии' \
	  'make controls-fresh OUT=…                  - новое обучение контрольной серии' \
	  'PYTHON - интерпретатор с установленным lw-hesse; OUT - новый каталог.'

test:
	"$$PYTHON" -m pytest -q tests

lint:
	"$$PYTHON" -m ruff check src tests
	"$$PYTHON" -m ruff format --check src tests

typecheck:
	"$$PYTHON" -m mypy src tests

# mkdir без -p на самом OUT резервирует новый каталог; существующий остаётся нетронутым.
require_out = test -n "$$OUT" || { echo 'Укажите OUT - новый каталог результатов' >&2; exit 2; }
new_out = $(require_out); mkdir -p -- "$$(dirname -- "$$OUT")" && mkdir -- "$$OUT"
require_evidence = test -n "$$EVIDENCE_ROOT" && test -d "$$EVIDENCE_ROOT" || { echo 'Укажите EVIDENCE_ROOT с исходными измерениями' >&2; exit 2; }
archive_files = data/evidence/checkpoints-rank-audit.csv data/evidence/checkpoints-rank-census.csv
batch_csv = spambase.csv adult.csv creditcard.csv energy_efficiency.csv airfoil_self_noise.csv concrete_data.csv house_prices.csv titanic.csv
control_files = data/evidence/width-choice.json results/width-selection.csv data/evidence/width-probes/manifest.csv results/width-controls.csv
require_files = for f in $(1); do test -r "$$EVIDENCE_ROOT/$$f" || { echo "Нет входного файла $$f" >&2; exit 2; }; done

archive_report = $(CLI) archive summary --audit "$$EVIDENCE_ROOT/data/evidence/checkpoints-rank-audit.csv" --census "$$EVIDENCE_ROOT/data/evidence/checkpoints-rank-census.csv"
control_replay = $(CLI) controls verify-saved --root "$$EVIDENCE_ROOT"
# Итоговое имя появляется только после успешного завершения команды.
write_report = $(1) > "$$OUT/$(2).tmp" && mv -- "$$OUT/$(2).tmp" "$$OUT/$(2)"

smoke:
	@$(new_out)
	$(CLI) operator-checks --output "$$OUT/operator.csv"
	$(CLI) batch --dataset Iris --variant all --profile observed --smoke --data-dir "$$OUT" --output-dir "$$OUT/iris"
	$(CLI) batch-summary --run "$$OUT/iris" --step 1 --output "$$OUT/iris-summary.json"

batch-plan:
	$(CLI) batch --dataset all --variant all --profile configured --dry-run
	$(CLI) batch --dataset all --variant all --profile observed --dry-run
	$(CLI) batch --dataset all --variant all --profile observed --cohort complete --dry-run

archive-summary:
	@$(require_evidence)
	@$(call require_files,$(archive_files))
	@$(new_out)
	$(call write_report,$(archive_report),archive-summary.json)

verify-saved:
	@$(require_evidence)
	@$(call require_files,$(control_files))
	$(control_replay)

reproduce:
	@$(require_evidence)
	@$(call require_files,$(archive_files) $(control_files))
	@$(new_out)
	$(call write_report,$(control_replay),controls.txt)
	$(call write_report,$(archive_report),archive-summary.json)

batch-train:
	@test -d "$$DATA_DIR" || { echo 'Укажите DATA_DIR с внешними таблицами' >&2; exit 2; }
	@for f in $(batch_csv); do test -r "$$DATA_DIR/$$f" || { echo "Нет входной таблицы $$f в DATA_DIR" >&2; exit 2; }; done
	@$(new_out)
	$(CLI) batch --dataset all --variant all --profile configured --class-policy fit-labels --adapt-output --data-dir "$$DATA_DIR" --output-dir "$$OUT"

controls-fresh:
	@$(require_out)
	$(CLI) controls fresh --output "$$OUT"
