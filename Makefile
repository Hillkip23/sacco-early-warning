PY ?= python
export PYTHONPATH := src

.PHONY: demo real app test clean

demo:            ## run everything on synthetic data
	$(PY) -m sacco_ews.demo_data
	$(PY) -m sacco_ews.model --demo
	$(PY) -m sacco_ews.eda --demo

real:            ## run everything on the real panel (after config/tables.yaml is filled)
	$(PY) -m sacco_ews.run

app:
	streamlit run app/app.py

test:
	$(PY) -m pytest -q

clean:
	rm -rf outputs/*.csv outputs/*.json outputs/figures/*.png data/interim/*/
