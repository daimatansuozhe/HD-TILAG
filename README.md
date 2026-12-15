# HD-TILAG

**Fusing Temporal, Sentiment and Structural Financial Features: A Heterogeneous Data-Fused Temporal Inter-Layer Attention-Gated Model for Stock Prediction**

Xiaohan Yu, Zhichao Lv, Chen Shen, and Chao Chen

HD-TILAG predicts whether a stock price will rise or fall on the next trading day. It combines historical market data, financial sentiment, and relationships between stocks that share an industry or investment style.

This repository provides a reference implementation for preprocessing, training, and evaluation. Start with the [synthetic example](#quick-start) to check your installation. For comparisons with the manuscript, review the [differences between the paper and the public implementation](#reproduction-notes) first.

## Model

1. **Heterogeneous Data Type-Specific Processing (HDTSP)** selects time-series features, aggregates financial text into daily sentiment proportions, and uses separate graph convolutional branches for industry and style relationships.
2. **Multi-Stock Temporal Feature Aggregation (MS-TFAM)** uses TILAGNet to separate two decisions in a stacked recurrent network. The inter-layer gating unit (IGU) uses the receiving layer’s previous state to regulate the current signal from the layer below. The attention-gated unit (AGU) then compares the resulting input with the previous state to determine how much of each state coordinate to retain.
3. **Output mapping** converts the temporal representation into a probability of an upward movement for each stock.

## Quick start

Use Python 3.9 or later. Run the commands from the repository root after cloning.

```bash
git clone https://github.com/daimatansuozhe/HD-TILAG.git
cd HD-TILAG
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

The [demo configuration](configs/demo.yaml) uses eight synthetic stocks and trains for up to three epochs. The runner prints evaluation metrics as JSON. Demo scores are useful for checking the pipeline and have no empirical interpretation.

## Data

The sample sizes and observation windows below come from Table 4 of the manuscript. The last column shows the separate `model.num_stocks` setting in each example configuration.

| Dataset | Market | Observation window | Trading days | Stocks in Table 4 | Configured stocks |
| --- | --- | --- | ---: | ---: | ---: |
| [ACL18](configs/acl18.yaml) | US, S&P 500 | 2014-01-02 to 2015-12-30 | 482 | 87 | 81 |
| [BIGDATA22](configs/bigdata22.yaml) | US, NASDAQ-100 | 2019-07-05 to 2020-06-30 | 251 | 50 | 48 |
| [CMIN](configs/cmin.yaml) | China, CSI 300 | 2020-01-01 to 2021-12-31 | 504 | 111 | 113 |

Obtain the benchmark datasets from the sources cited in Section 4.1 of the manuscript. The study also uses macroeconomic variables, industry classifications, and firm-level financial attributes from TongHuaShun iFinD. These inputs are subject to third-party licensing restrictions. Obtain them through authorized access. Questions about the study data can be directed to the corresponding author, Xiaohan Yu, at [yuxiaohan188@zjgsu.edu.cn](mailto:yuxiaohan188@zjgsu.edu.cn).

Place the input files under `data/raw/<DATASET>/`, using `ACL18`, `BIGDATA22`, or `CMIN` as the directory name.

```text
price/<ticker>.csv
tweet/<ticker>/<date>                # ACL18 and BIGDATA22
tweet/<ticker>.csv                   # CMIN
macro_eco/filled_macro_economy.csv
style_industry/sector_style.csv
```

The [preprocessor](src/hd_tilag/data/preprocess.py) also accepts the flat CSV layout illustrated by the [demo generator](src/hd_tilag/cli/make_demo_data.py), with `prices.csv`, `news.csv`, `metadata.csv`, and `macro.csv`.

## Run experiments

To inspect the data before training, run the following command for ACL18.

```bash
python -m hd_tilag.cli.run_experiments --configs configs/acl18.yaml --preprocess-only
```

Check the dates, stock count, and split boundaries in `data/processed/acl18_metadata.json`. The trainer derives the stock count from the processed data. Verify the actual ticker universe against the manuscript before comparing results. Changing the YAML count alone does not select the sample.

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

The table summarizes the manuscript experiments. Running the default configuration once will produce a separate set of metrics.

- **Sentiment.** The paper uses a fine-tuned DeepSeek-V4 model. Its final sentiment weights are not included in this release. The [sentiment module](src/hd_tilag/features/sentiment.py) aggregates supplied `sentiment` labels. When only text is available, it uses an English word list. For Chinese text in CMIN, supply sentiment labels appropriate to the language.
- **Evaluation.** The [default configuration](configs/default.yaml) specifies one seed. To compare classification results across runs, record the seed, input dates, ticker list, and sentiment source for each run.
- **Backtesting.** The [evaluation helper](src/hd_tilag/training/metrics.py) averages returns for the top 20% of eligible stocks ranked by predicted probability. Eligibility uses the evaluation mask, which depends on realized labels. This diagnostic cannot be used as a tradable strategy. The manuscript’s portfolio analysis uses a separate execution procedure with transaction costs of 0.03% per executed buy or sell order. The helper does not reproduce the portfolio results in Tables 7 and 9.
