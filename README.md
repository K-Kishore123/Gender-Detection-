# Name-Based Gender Association Classification

This educational NLP project classifies a first name into a dataset-defined, name-associated label. It does **not** determine a person's gender or identity. Names are not reliable evidence of an individual's gender; labels vary across cultures, languages, regions and time. Do not use this model for hiring, identity verification, access decisions, or other consequential decisions.

## Data
Provide a CSV at `data/names.csv` with columns `name,label`. Labels should come from a properly licensed, documented source. Keep personal data out of the repository.

## Run
```bash
pip install -r requirements.txt
python -m src.train --csv data/names.csv
python -m src.predict --name Alex
```
The training script reports a held-out test score for the supplied dataset; no score is claimed in advance.
