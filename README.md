# HD-TILAG

**Fusing Temporal, Sentiment and Structural Financial Features: A Heterogeneous Data-Fused Temporal Inter-Layer Attention-Gated Model for Stock Prediction**

Xiaohan Yu, Zhichao Lv, Chen Shen, and Chao Chen

HD-TILAG predicts whether a stock price will rise or fall on the next trading day. It combines historical market data, financial sentiment, and relationships between stocks that share an industry or investment style.

This repository provides a reference implementation for preprocessing, training, and evaluation. Start with the synthetic example to check your installation. For comparisons with the manuscript, review the differences between the paper and the public implementation first.

## Model

1. **Heterogeneous Data Type-Specific Processing (HDTSP)** selects time-series features, aggregates financial text into daily sentiment proportions, and uses separate graph convolutional branches for industry and style relationships.
2. **Multi-Stock Temporal Feature Aggregation (MS-TFAM)** uses TILAGNet to separate two decisions in a stacked recurrent network. The inter-layer gating unit (IGU) uses the receiving layer’s previous state to regulate the current signal from the layer below. The attention-gated unit (AGU) then compares the resulting input with the previous state to determine how much of each state coordinate to retain.
3. **Output mapping** converts the temporal representation into a probability of an upward movement for each stock.

## Quick start

Use Python 3.9 or later. Run the commands from the repository root after cloning or downloading the project.

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1` instead of the last command.

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m hd_tilag.cli.make_demo_data --output-dir data/raw/DEMO
python -m hd_tilag.cli.run_experiments --configs configs/demo.yaml
```

The demo configuration uses eight synthetic stocks and trains for up to three epochs. The runner prints evaluation metrics as JSON. Demo scores are useful for checking the pipeline and have no empirical interpretation.

## Data

This repository provides only part of the data used in the study. The included files illustrate the input formats and support example runs. Reproducing the manuscript results requires the original stock lists, the corresponding price and text histories, and the licensed inputs described below.

The sample sizes and observation windows below come from Table 4 of the manuscript. Each configuration sets `model.num_stocks` to the Table 4 target. The last column counts distinct stocks with price histories in the supplied files during the configured period.

| Dataset | Market | Observation window | Trading days | Table 4 target | Available stocks |
| --- | --- | --- | ---: | ---: | ---: |
| ACL18 | US, S&P 500 | 2014-01-02 to 2015-12-30 | 482 | 87 | 81 |
| BIGDATA22 | US, NASDAQ-100 | 2019-07-05 to 2020-06-30 | 251 | 50 | 48 |
| CMIN | China, CSI 300 | 2020-01-01 to 2021-12-31 | 504 | 111 | 113 |

Obtain the benchmark datasets from the sources cited in Section 4.1 of the manuscript. The study also uses macroeconomic variables, industry classifications, and firm-level financial attributes from TongHuaShun iFinD. These inputs are subject to third-party licensing restrictions. Obtain them through authorized access.

Place the input files under `data/raw/<DATASET>/`, using `ACL18`, `BIGDATA22`, or `CMIN` as the directory name.

```text
price/<ticker>.csv
tweet/<ticker>/<date>                # ACL18 and BIGDATA22
tweet/<ticker>.csv                   # CMIN
macro_eco/filled_macro_economy.csv
style_industry/sector_style.csv
```

The preprocessor also accepts the flat CSV layout illustrated by the demo generator, with `prices.csv`, `news.csv`, `metadata.csv`, and `macro.csv`.

## Run experiments

To inspect the data before training, run the following command for ACL18.

```bash
python -m hd_tilag.cli.run_experiments --configs configs/acl18.yaml --preprocess-only
```

Preprocessing warns when the available count differs from the configured target. For a strict count check, set `data.strict_universe: true` in the dataset configuration. To select a verified sample, supply `data.tickers` as a YAML list of quoted ticker symbols, including any leading zeros. Preprocessing rejects missing histories and mismatched list sizes. The BIGDATA22 file for HON contains only a header.

Regenerate processed files and retrain before evaluation. Earlier archives lack opening prices and earlier checkpoints use a different target alignment. Check the dates, stock count, ticker list, and split boundaries in `data/processed/acl18_metadata.json`. The trainer derives the stock count from the processed data. Verify the actual ticker universe against the manuscript before comparing results. Changing the YAML count alone does not select the sample.

Train on the processed data and evaluate the best checkpoint on the test split.

```bash
python -m hd_tilag.cli.train --config configs/acl18.yaml
python -m hd_tilag.cli.evaluate --config configs/acl18.yaml --checkpoint runs/acl18/best_model.pt --split test
```

To preprocess, train, and evaluate all three datasets in one run, prepare all three input directories and run the following command.

```bash
python -m hd_tilag.cli.run_experiments
```

## Results reported in the manuscript

The study uses a chronological 80% training, 10% validation, and 10% test split. Trading days with intermediate returns remain in the input history but are excluded as classification targets. Table 6 reports classification results over ten random seeds. Table 7 reports portfolio performance.

| Dataset | F1 (mean ± SD) | Cumulative return | Annualized return | Sharpe ratio | Maximum drawdown |
| --- | ---: | ---: | ---: | ---: | ---: |
| ACL18 | 0.670 ± 0.012 | 15.55% | 51.99% | 4.2202 | 2.89% |
| BIGDATA22 | 0.632 ± 0.011 | 5.60% | 29.59% | 1.2257 | 6.46% |
| CMIN | 0.622 ± 0.011 | 39.43% | 286.14% | 3.5927 | 10.02% |

## Reproduction notes

The results above are from the manuscript experiments. Running the default configuration once will produce a separate set of metrics.

- **Sentiment.** The paper uses a fine-tuned DeepSeek-V4 model. Its final sentiment weights are not included in this release. The sentiment module aggregates supplied `sentiment` labels. When only text is available, it uses an English word list. For Chinese text in CMIN, supply sentiment labels appropriate to the language.
- **Evaluation.** The default configuration specifies one seed. To compare classification results across runs, record the seed, input dates, ticker list, and sentiment source for each run.
## Portfolio evaluation

The input window ends on the trading session before the prediction date. Classification excludes intermediate returns from the loss and classification metrics. Portfolio selection uses the full tradable universe independently of the realized return.

1. At the open, sell executable positions whose predicted probability of an increase is below 0.5.
2. Rank all eligible stocks by that probability. Divide available cash, including sale proceeds, equally among up to ten stocks. Existing positions can receive additional shares. A change in rank alone never triggers a sale.
3. Charge 0.03% on each executed purchase and sale. The simulation permits fractional shares, uses no leverage or short positions, and pays no interest on cash.
4. Mark holdings at the close, carrying forward the last available close during suspensions. Liquidate remaining holdings at their final available closing prices and deduct the selling fee.

The simulator uses observed session dates and unfilled opening prices. Missing or nonpositive opening prices prevent execution. Optional numeric price columns `suspended`, `buy_blocked`, and `sell_blocked` use 1 to indicate a restriction and 0 otherwise. Supply exchange-specific restrictions when available. OHLCV files alone do not identify every price-limit restriction.

For the Sharpe ratio, set `backtest.dtb3_csv` to a FRED CSV with dates in the first column and annual percentage yields in `DTB3`. Include an observation before the first evaluation date. The code uses the latest preceding yield divided by 100 and 252. Alternatively, set `backtest.risk_free_daily` to a daily decimal rate. Without a rate, the Sharpe ratio is reported as `null`. Annualized return uses 252 sessions and maximum drawdown includes initial capital.

## Code availability

Due to the needs of subsequent work, we are currently providing a simplified version of the model and example implementations. The full project code will be gradually released in future updates.

We appreciate your understanding. If you have any specific questions or requests regarding the code, please feel free to contact us.
