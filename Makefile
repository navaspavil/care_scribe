.PHONY: install build up down logs migrate checkmigration test test-coverage lint format smoke

install:
	pipenv sync --dev

build:
	docker compose build

up:
	docker compose up -d --build --wait

down:
	docker compose down

logs:
	docker compose logs --tail=100 backend worker

migrate:
	docker compose exec backend python manage.py migrate

checkmigration:
	docker compose exec backend python manage.py makemigrations --check --dry-run

test:
	docker compose exec backend python manage.py test $(path) --settings=config.settings.test --shuffle

test-coverage:
	docker compose exec backend coverage run manage.py test --settings=config.settings.test
	docker compose exec backend coverage xml

lint:
	docker compose exec backend ruff check .
	docker compose exec backend ruff format --check .

format:
	docker compose exec backend ruff check --fix .
	docker compose exec backend ruff format .

smoke:
	docker compose exec backend python manage.py check_infrastructure