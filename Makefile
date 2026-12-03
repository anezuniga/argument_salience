VENV ?= .venv
BIN   = $(VENV)/bin

.PHONY: lab clean

# Open the notebooks in Jupyter Lab (the main way to use this repository).
lab:
	$(BIN)/jupyter lab notebooks/

clean:
	rm -rf outputs
