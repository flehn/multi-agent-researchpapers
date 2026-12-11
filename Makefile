.PHONY: install frontend-install lint test eval-retrieval bench-latency eval-decisions eval-agent eval check frontend-build run-agent run-frontend synth deploy destroy

install:
	uv sync --extra infra --extra dev

frontend-install:
	cd frontend && npm install

lint:
	uv run ruff check backend infra evals

test:
	uv run pytest -v

eval-retrieval:
	uv run python evals/harnesses/eval_retrieval.py --gate

bench-latency:
	uv run python evals/harnesses/bench_latency_scale.py --chunks 10000 --queries 50 --max-p95-ms 100

eval-decisions:
	uv run python evals/harnesses/eval_decisions.py --gate

eval-agent:
	uv run python evals/harnesses/eval_agent_strands.py --gate

eval: eval-retrieval bench-latency eval-decisions eval-agent

check: lint test eval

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
