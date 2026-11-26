# OFI-Enhanced Deep Reinforcement Learning for Cryptocurrency Market Making

Research implementation accompanying **ICCIDE 2026, Paper ID 550**.

This project studies continuous two-sided quote placement with Soft Actor-Critic (SAC), a normalized order-flow imbalance (OFI) feature, Proximal Policy Optimization (PPO), and an Avellaneda–Stoikov (AS) baseline. The evaluation distinguishes recorded market-data correlations, simulated policy results, and short Binance testnet observations.

## Paper results

The following values are reported in the current camera-ready manuscript. They are not a claim that every historical checkpoint or report in this repository produces the same evaluation.

### Simulated evaluation

100 episodes of 1,000 steps; PnL is denominated in USDT.

| Policy | Mean episode PnL (USDT) | PnL/SD | Positive episodes | Mean signed inventory (BTC) |
|---|---:|---:|---:|---:|
| SAC with OFI | +43.01 | +0.338 | 65% | 0.123 |
| AS baseline | -43.75 | -2.458 | 2% | 0.016 |
| PPO with OFI | -86.71 | -3.680 | 0% | 0.024 |
| SAC without OFI | -39.58 | -0.330 | — | — |

SAC with OFI exceeds AS by **86.76 USDT** in mean episode PnL. The SAC OFI ablation difference is **82.59 USDT**. Percentage improvements from negative baselines are not reported.

PnL/SD is an episode-level mean-to-standard-deviation ratio, **not an annualized Sharpe ratio**. Mean signed inventory can conceal offsetting long/short excursions; it is not mean absolute or maximum inventory. The SAC-with-OFI PnL standard deviation is 127.36 USDT. These aggregate results do not establish statistical significance or profitability on a new market day.

### Market-data correlation analysis

The study uses a 270-MB Binance BTC/USDT Level-2 collection covering 24 hours in January 2026 at a nominal 10 snapshots/s.

| Forward horizon (s) | Pearson correlation |
|---:|---:|
| 1 | 0.1725 |
| 2 | 0.1593 |
| 3 | 0.1495 |
| 5 | 0.1373 |
| 10 | 0.1070 |
| 20 | 0.0740 |

Overlapping forward-return windows are autocorrelated. These values describe association, not causation or independent-sample significance.

### Supplementary Binance testnet observations

| Duration | Fills | Net PnL reported in paper (USDT) | Fills/min |
|---|---:|---:|---:|
| 5 minutes | 34 | +549.88 | 6.8 |
| 2 minutes | 18 | +274.59 | 9.0 |
| 1 minute | 10 | +480.24 | 10.0 |
| 30 minutes | — | +3,027.93 | — |

No fill count is inferred for the 30-minute session. These separate sandbox sessions are not a continuous 24-hour deployment, evidence of mainnet profitability, or a basis for projecting multi-day returns.

## Methodology and configuration

The recorded Level-2 correlation analysis and simulated policy evaluation are distinct: the simulator evolves a geometric random walk with a jump/regime component rather than replaying the recorded book.

| Setting | Paper configuration |
|---|---|
| Instrument | BTC/USDT |
| State | Nine continuous features |
| OFI proxy | (bid volume − ask volume) / (bid volume + ask volume), rolling mean over 50 simulated steps |
| Action | Two signed fractional bid/ask offsets, each in [-0.005, 0.005] |
| Quotes | bid = mid × (1 + bid offset); ask = mid × (1 + ask offset) |
| Order size | 0.001 BTC per simulated fill |
| Initial state | Zero BTC inventory, zero USDT cash; mid-price 50,000 USDT |
| Maximum inventory | 10 BTC |
| Maker fee | 1 bp, charged on both simulated fill directions |
| Taker fee | Configured as 4 bp; not used by the simulator |
| Training budget | 500,000 steps for SAC/PPO |
| Seed | 42 |
| SAC architecture | [256, 256] ReLU policy and Q-networks |
| SAC optimizer settings | Learning rate 3e-4; replay buffer 100,000; batch size 256 |
| SAC discount / target update | 0.99 / 0.005; automatic entropy tuning |
| PPO architecture | [256, 256, 128] |
| AS risk aversion | 0.1 |
| Evaluation | 100 episodes of 1,000 steps; no separate simulator validation split reported |
| Terminal inventory | Marked to mid-price, not forcibly liquidated |

The state contains normalized inventory, normalized price, normalized quote spread, recent-return volatility, normalized episode time, normalized step PnL, simulated order imbalance, a second normalized-price proxy, and rolling OFI. The eighth feature is not a separately computed microprice. The OFI proxy is not a complete event-level reconstruction of submissions, trades, and cancellations.

The simulator reward is:

```text
reward = pnl_step - 0.01 × inventory² - 0.001 × normalized_spread²
         + signed_adverse_selection_term
```

Here pnl_step is the fill cash-flow component including maker fees; reward is distinct from net portfolio PnL.

For fractional quote distances d_bid and d_ask and simulated imbalance I, fill probabilities are:

```text
P_buy  = clip(0.5 × exp(-200 × |d_bid|) × (1 + I), 0, 1)
P_sell = clip(0.5 × exp(-200 × |d_ask|) × (1 - I), 0, 1)
```

Each event is a full fill. Queue position, partial fills, latency, cancellations, and hidden liquidity are not modeled.

### Portfolio accounting and implementation scope

Net portfolio PnL is cash change plus the change in marked inventory value:

```text
PnL(0:T) = (cash_T - cash_0) + (inventory_T × mid_T - inventory_0 × mid_0)
```

Commissions must already be charged to cash. Inventory value alone, gross proceeds, and training reward must not be labelled net profit.

The current testnet script contains an OFI placeholder and an inventory-value-only PnL calculation. Its console output is therefore **not by itself a reproduction of the manuscript's net-PnL accounting or live OFI-aware execution**. Use the retained session-accounting records for the paper's testnet results.

## Getting started

Use Python 3.11+ and an isolated environment.

```bash
git clone https://github.com/Ranjan-V/RL-Market-Maker.git
cd RL-Market-Maker
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux/macOS
source .venv/bin/activate
pip install -r requirements.txt
```

After activation, install dependencies on either platform:

```bash
python -m pip install -r requirements.txt
```

### Training and evaluation

```bash
python python/env/market_env.py
python python/baselines/avellaneda_stoikov.py
python python/training/train_sac.py
python python/training/train_ppo.py
tensorboard --logdir logs/tensorboard
```

Evaluate a specific compatible checkpoint (replace the example path):

```bash
python python/backtesting/backtest.py --model path/to/model.zip --type SAC --episodes 100
```

Check the checkpoint's state dimension, OFI setting, configuration, and evaluation provenance before comparing it with the paper. Historical reports may describe different runs.

### Testnet execution

Use testnet credentials only; never commit API secrets. The following command places sandbox orders and must not be pointed at mainnet:

```bash
python python/live_trading/paper_trader.py --model path/to/model.zip --type SAC --duration 30 --interval 10
```

Review the accounting and OFI limitations above before interpreting its output.

## Repository layout

```text
python/
  env/           Simulated market-making environment
  baselines/     Analytical AS baseline
  training/      SAC/PPO training
  backtesting/   Policy evaluation
  live_trading/  Testnet execution
  utils/         Reporting and analysis
configs/         Experiment configuration
notebooks/       Analysis notebooks
data/            Market data and execution logs
logs/            Training artifacts
reports/         Historical evaluation reports
```

## Reproducibility and limitations

The datasets, experimental configurations, implementation files, and supporting records used in the study are retained by the authors and are available for verification and reproducibility upon reasonable request. Availability by request does not imply that every record is publicly distributed in this repository.

The study covers one asset and one 24-hour market-data collection. Maximum absolute inventory, drawdown, confidence intervals, and multi-seed dispersion are not reported in the paper's result summary. Cross-regime and cross-asset validation, walk-forward evaluation, realistic queue/latency models, and longer paper-trading campaigns remain future work.

## Authors

1. **Ranjan Veerabhadraswamy** — [email](mailto:ranjanvswamyjnv2005@gmail.com), [ORCID](https://orcid.org/0009-0007-5974-6877)
2. **Ajith Jubilson Emerson** — sole corresponding author; [email](mailto:ajith.jubilson@vitap.ac.in), [ORCID](https://orcid.org/0000-0001-6677-2917)
3. **P. Dhanavanthini** — [email](mailto:dhanavanthini@vrsiddhartha.ac.in), [ORCID](https://orcid.org/0000-0003-2245-6626)
4. **G.S.K. Raghav Anand** — [email](mailto:kaustub.raghav@gmail.com), [ORCID](https://orcid.org/0009-0008-0723-6194)

Ranjan, Ajith, and Raghav: School of Computer Science and Engineering, Vellore Institute of Technology, Amaravati, Andhra Pradesh, India.

P. Dhanavanthini: Department of Computer Science and Engineering, V. R. Siddhartha School of Engineering, Siddhartha Academy of Higher Education (Deemed to be University), Vijayawada, Andhra Pradesh 520007, India.

## Selected references

- Avellaneda and Stoikov (2008), *High-frequency trading in a limit order book*.
- Cont, Kukanov, and Stoikov (2014), *The price impact of order book events*.
- Haarnoja et al. (2018), *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*.
- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*.

## License and disclaimer

See [LICENSE](LICENSE). This repository is for research and education, not investment advice or a production-ready trading recommendation. Testnet uses simulated funds; real trading carries substantial risk. Reported performance does not guarantee future returns.
