.PHONY: install frontend-install lint test check frontend-build run-agent run-frontend synth deploy destroy

install:
	uv sync --extra infra --extra dev

frontend-install:
	cd frontend && npm install

lint:
	uv run ruff check backend infra

test:
	uv run pytest -v

check: lint test

frontend-build:
	cd frontend && npm run build

run-agent:
	PYTHONPATH=backend/shared:backend/agent uv run uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8080 --reload

run-frontend:
	cd frontend && npm run dev

synth:
	cd infra && npx aws-cdk synth

deploy:
	cd infra && npx aws-cdk deploy --all

destroy:
	cd infra && npx aws-cdk destroy --all
