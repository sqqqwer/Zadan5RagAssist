.PHONY: help install docker-up test format lint ruff check clean prepare

help:				## Все команды
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

install:			## Установить зависимости
	poetry install

docker-up-cpu:			## Поднять docker-compose
	docker compose --profile cpu up -d

docker-up-cuda:			## Поднять docker-compose
	docker compose -f compose.yaml -f compose.cuda.yaml --profile cuda up -d

test:				## Тесты docker compose -f docker-compose.test.yml run --rm --build tests
	poetry run pytest -v tests

format:				## Только форматирование
	poetry run ruff format app tests

lint:				## Только проверка линтером с автофиксом
	poetry run ruff check app tests --fix

ruff:				## Ruff на всё сразу: форматирование + линт с автофиксом
	poetry run ruff format app tests
	poetry run ruff check app tests --fix

check:				## Проверка без изменений (для CI): формат + линт в режиме "только проверить"
	poetry run ruff format app tests --check
	poetry run ruff check app tests

clean:				## Удалить кэши
	find . -type d \( -name '__pycache__' -o -name '.ruff_cache' -o -name '.pytest_cache' -o -name '.mypy_cache' \) -prune -exec rm -rf {} +

prepare:	## Проверка линтером с автофиксом + форматирование + тесты + очистка кэша
	make ruff
	make test
	make clean
