.PHONY: install test lint report data

install:
	pip install -e ".[dev,download]"

test:
	pytest

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts
	mypy src

# Reproduce every number and figure in the README (about 15 minutes on 4 cores)
report:
	statefusion report --runs 50 --out docs

# Re-download the raw OXTS logs from the KITTI servers (only ~2 MB per drive is fetched)
data:
	statefusion download 2011_09_30_drive_0033 --dest raw
	statefusion download 2011_09_30_drive_0027 --dest raw
	statefusion prepare raw/2011_09_30/2011_09_30_drive_0033_extract/oxts data/2011_09_30_drive_0033_oxts.csv.gz
	statefusion prepare raw/2011_09_30/2011_09_30_drive_0027_extract/oxts data/2011_09_30_drive_0027_oxts.csv.gz
