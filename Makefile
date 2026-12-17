.PHONY: data train api ui test up down
data:
	python scripts/generate_sample_data.py
train:
	python scripts/train.py
api:
	uvicorn app.api.main:app --reload --port 8000
ui:
	streamlit run frontend/streamlit_app.py
test:
	pytest -q
up:
	docker compose up --build -d
down:
	docker compose down
