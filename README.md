# FIFA World Cup Model

A statistical model for predicting FIFA World Cup match outcomes, built on
historical international football results.

## What it does

- Loads and cleans historical match data (Kaggle's international results
  dataset, 1872-present).
- Pulls current World Cup fixtures and results from the football-data.org API.
- Unifies both sources into a single consistent dataset, reconciling team
  name differences across sources and eras.
- Fits a Poisson-based attack/defense rating model per national team, used to
  estimate the probability of each match outcome (win / draw / loss).

## Project structure

- `src/data/` - data loading, cleaning, and unification.
- `src/models/` - the prediction model.
- `data/` - raw and processed datasets (gitignored; fetched/generated locally).

## Setup

```
python -m venv .venv
source .venv/bin/activate.fish   # or .venv/bin/activate for bash/zsh
pip install -r requirements.txt
```

Set `FOOTBALL_DATA_API_KEY` in a `.env` file to use the API fetch script.

## Usage

Run the data pipeline in order, then fit the model:

```
python -m src.data.load_results
python -m src.data.fetch_football_data
python -m src.data.unify
python -m src.models.poisson
```
