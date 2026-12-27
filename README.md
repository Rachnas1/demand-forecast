# Electricity Demand Forecast

Predicts hourly electricity demand in Victoria, Australia, 24 hours ahead. The project covers the full process: data checks, analysis, model comparison and an interactive dashboard.

![Dashboard with actual and forecast demand for one week](docs/forecast.png)

## Results

Every method predicts all 8,760 hours of 2014. The models are trained only on earlier data.

| Method | MAE (MW) | RMSE (MW) | MAPE |
|---|---|---|---|
| **Random forest** | **220.7** | **391.2** | **4.5%** |
| Gradient boosting | 235.5 | 417.6 | 4.8% |
| Ridge regression | 266.4 | 404.3 | 5.7% |
| Baseline: same hour last week | 342.8 | 612.8 | 7.0% |
| Baseline: same hour yesterday | 366.5 | 569.6 | 7.8% |

The random forest's average error is 36% lower than the better baseline. It was chosen by cross-validation on 2012 and 2013, before looking at 2014.

**Where it struggles:** the hardest days were in mid-January 2014, during a heatwave. The model only knows the temperature from 24 hours before, so it reacts late to sudden heat.

## How it works

1. **Get the data.** The download is pinned to one version and checked with a checksum.
2. **Build features.** Hour, weekday, season, holidays, earlier demand, and the temperature a day before.
3. **Choose a model.** Four time-ordered folds, always training on the past.
4. **Test once.** Train again on 2012 and 2013, then predict 2014.

A test confirms that no value from the last 24 hours reaches the model, since that would not be known when making a real forecast.

The analysis is in [notebooks/explore.ipynb](notebooks/explore.ipynb).

![Comparison of the five methods](docs/comparison.png)

## Run it

You need Python 3.11 or newer. The data is about 3 MB and downloads by itself.

```sh
git clone https://github.com/Rachnas1/demand-forecast.git
cd demand-forecast
pip install -r requirements.txt
python -m demand.train
streamlit run app.py
```

To run the tests:

```sh
pip install -r requirements-dev.txt
python -m pytest
```

## Folders

| Path | Contents |
|---|---|
| `demand/` | Data, features, models and training |
| `app.py` | Streamlit dashboard |
| `notebooks/` | Exploratory analysis |
| `results/metrics.json` | Scores from the last training run |
| `tests/` | Automated tests |

## Next steps

- Use a weather forecast for the target hour
- Test on more recent years
- Predict a likely range, not only one number

## Credits

Data: `vic_elec` from [tsibbledata](https://tsibbledata.tidyverts.org/reference/vic_elec.html) by O'Hara-Wild, Hyndman, Wang and Godahewa, downloaded from [skforecast-datasets](https://github.com/skforecast/skforecast-datasets). The dataset is not copied into this repository.

Built with AI assistance from Claude.
