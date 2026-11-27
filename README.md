# Daily Temperature Forecasting with RNN and LSTM

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kelly-0518/temperature-forecasting-rnn-lstm/blob/main/LSTM_Temperature_Forecasting.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![Task](https://img.shields.io/badge/Task-Time%20Series%20Forecasting-green)

This deep learning project forecasts **tomorrow's minimum temperature** from the previous 30 days. It compares a **Simple Recurrent Neural Network (SimpleRNN)** with a **Long Short-Term Memory (LSTM)** network that is trained under identical settings, and it checks both against simple baseline forecasts.

**Result:** on the unseen test year (1990), both networks reach a mean absolute error of about **1.8 °C**. That is roughly **12% better than the naive "tomorrow = today" forecast** (2.03 °C). Averaged over 4 random seeds, SimpleRNN scores an MAE of 1.77 °C and LSTM 1.79 °C, so the two are practically tied on this task.

**Author:** Kelly Roseline
**Topic:** Deep Learning, Fundamental Aspects of RNN and LSTM

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)
6. [References](#references)

---

## 1. Introduction

Weather measurements are **sequential data**: today's temperature depends strongly on the temperatures of the days before it. Temperature also follows a yearly cycle. A model that looks at a single day in isolation cannot use either pattern.

**Recurrent Neural Networks (RNNs)** handle sequences by reading one time step at a time and carrying a memory, the hidden state $h_t$, from one step to the next:

$$h_t = \tanh\left(W_{xh}\,x_t + W_{hh}\,h_{t-1} + b_h\right)$$

The same weights $W_{xh}$, $W_{hh}$ and $b_h$ are shared across all time steps. Training uses **Backpropagation Through Time (BPTT)**. The gradient is multiplied by $W_{hh}$ and by the derivative of $\tanh$ at every step back in time, so over long sequences it can **vanish** (or explode). A plain RNN therefore struggles to learn long-range dependencies.

The **LSTM** (Hochreiter & Schmidhuber, 1997) adds a **cell state** $c_t$ and three gates:

| Gate | Formula | Role |
|---|---|---|
| Forget gate | $f_t = \sigma(W_f [h_{t-1}, x_t] + b_f)$ | What to erase from memory |
| Input gate | $i_t = \sigma(W_i [h_{t-1}, x_t] + b_i)$ | What new information to store |
| Candidate | $\tilde{c}_t = \tanh(W_c [h_{t-1}, x_t] + b_c)$ | The new information itself |
| Cell update | $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$ | Additive update, so the gradient flows more easily |
| Output gate | $o_t = \sigma(W_o [h_{t-1}, x_t] + b_o)$, $h_t = o_t \odot \tanh(c_t)$ | What to expose as the hidden state |

### Objectives

1. Apply RNN and LSTM to a real forecasting problem: daily minimum temperature.
2. Use a public, real-world dataset of measured temperatures.
3. Train both models with **identical settings** and compare them with each other and with simple baselines. The comparison covers one-day-ahead error, error per season, multi-step (1 to 7 days) forecasting and stability across random seeds.
4. Connect the implementation to the theory: hidden-state update, gates, shared weights, cost function and BPTT.

---

## 2. Case Description

### The problem

Short-term temperature forecasts support many daily decisions:

- **Agriculture:** warning farmers of cold nights and frost risk, and planning planting and irrigation.
- **Energy:** estimating next-day heating and cooling demand so power companies can plan supply.
- **Health and public services:** preparing for cold or heat stress, especially for vulnerable people.
- **Logistics and events:** planning outdoor work and transport of temperature-sensitive goods.

Full numerical weather models are expensive. A lightweight model that learns from a station's own history is a useful first estimate and a good benchmark.

### Task formulation

| Item | Description |
|---|---|
| Input | Minimum temperature of the last 30 days, a sequence $x_{t-29}, \dots, x_t$ |
| Output | Minimum temperature of the next day, $\hat{x}_{t+1}$ (°C) |
| Task type | Univariate time-series forecasting (regression) |
| Sequence type | **Many-to-one**: 30 time steps in, one value out |
| Extension | **Multi-step** forecasting up to 7 days by feeding predictions back as input (recursive forecasting) |

### Why a recurrent model fits this case

| Pattern in the data | What the model must learn |
|---|---|
| Strong day-to-day persistence (correlation 0.78 between consecutive days) | Recent days matter most |
| Warm and cold spells lasting several days | Short-term trends within the window |
| Yearly seasonal cycle (warm Jan–Feb, cold Jun–Aug) | The direction of the season from the level and slope of the last 30 days |
| Random weather shocks (sudden cold fronts) | To stay robust and not overreact to single extreme days |

### Challenges

- **High day-to-day noise:** the weather can change by 5–7 °C overnight, and past temperature alone cannot explain that.
- **No future leakage:** the data must be split by time, not shuffled, so the model never sees the future during training.
- **Error accumulation:** in multi-step forecasting, each prediction becomes the next input, so errors build up.

---

## 3. Data Description

### Source

The project uses the **Daily Minimum Temperatures in Melbourne** dataset. It contains real measurements from the **Australian Bureau of Meteorology** and is widely used as a time-series benchmark. The notebook downloads it directly from [jbrownlee/Datasets on GitHub](https://github.com/jbrownlee/Datasets/blob/master/daily-min-temperatures.csv), so no manual download is needed.

### Columns

| Column | Type | Description |
|---|---|---|
| `Date` | date | Calendar day, 1981-01-01 to 1990-12-31 |
| `Temp` | float | Daily minimum temperature in °C |

### Sample rows

| Date | Temp (°C) |
|---|---|
| 1981-01-01 | 20.7 |
| 1981-01-02 | 17.9 |
| 1981-01-03 | 18.8 |
| 1981-01-04 | 14.6 |
| 1981-01-05 | 15.8 |

### Summary statistics

| Statistic | Value |
|---|---|
| Number of days | 3,650 (10 years) |
| Missing values | 0 |
| Mean / standard deviation | 11.18 °C / 4.07 °C |
| Minimum / median / maximum | 0.0 °C / 11.0 °C / 26.3 °C |
| Absent calendar days | 1984-12-31 and 1988-12-31 (leap-year 31 Dec is missing from the source, which has no effect at this scale) |

### Trend, seasonality and distribution

![Data overview](images/data_overview.png)

- **Seasonality:** January and February are the warmest months (median about 15 °C) and July is the coldest (about 7 °C), because Melbourne is in the southern hemisphere.
- **No long-term trend:** the yearly mean stays between 10.6 °C and 12.0 °C.
- **Distribution:** roughly bell-shaped around 11 °C with a slightly longer warm tail.

### Autocorrelation

![Autocorrelation](images/autocorrelation.png)

| Lag | 1 day | 2 days | 7 days | 30 days | 182 days | 365 days |
|---|---|---|---|---|---|---|
| Correlation | 0.78 | 0.63 | 0.58 | 0.48 | −0.51 | 0.53 |

The strong short-lag correlation shows that recent history carries real information, which is the basis for a sequence model. The negative value at half a year and the positive value at one year confirm the seasonal cycle.

### Preprocessing

1. **Time-based split** (no shuffling):

   | Split | Years | Samples (windows) |
   |---|---|---|
   | Training | 1981–1988 | 2,890 |
   | Validation | 1989 | 365 |
   | Test | 1990 | 365 |

2. **Min–max scaling** to the range [0, 1]. The scaler is fitted on the **training years only** to avoid data leakage.
3. **Sliding windows:** each sample is 30 consecutive days (input, shape `(30, 1)`) followed by the next day (target). Validation and test windows may use the last 30 days of the previous period as history, as would happen in real use.

---

## 4. Performance Analysis

### Experimental setup

Both models use exactly the same pipeline and settings. Only the recurrent layer differs.

| Setting | Value |
|---|---|
| Architecture | Input(30, 1) → **SimpleRNN or LSTM**(64, return sequences) → Dropout(0.2) → **SimpleRNN or LSTM**(32) → Dropout(0.2) → Dense(1) |
| Loss (cost function) | Mean squared error, $L = \frac{1}{N}\sum (y - \hat{y})^2$ |
| Optimiser | Adam, learning rate 0.001, gradient clipping (`clipnorm = 1.0`) |
| Batch size / max epochs | 32 / 60 |
| Early stopping | Stops when validation loss has not improved for 8 epochs, then restores the best weights |
| Random seed | 42 for the main run, plus seeds 1, 7 and 123 for the robustness check |
| Parameters | SimpleRNN **7,361** · LSTM **29,345** (about 4×: one weight set per gate plus the candidate) |

| Training summary (seed 42, CPU) | SimpleRNN | LSTM |
|---|---|---|
| Epochs run / best epoch | 22 / 14 | 31 / 23 |
| Best validation MSE (scaled) | 0.00682 | 0.00723 |
| Training time | 22 s | 49 s |

### Baselines

A forecasting model is only useful if it beats simple rules:

- **Naive (persistence):** tomorrow = today.
- **30-day mean:** tomorrow = average of the last 30 days.

### Overall results on the test year 1990 (365 days, one day ahead)

| Model | MAE (°C) | RMSE (°C) | R² | Predictions within ±2 °C |
|---|---|---|---|---|
| SimpleRNN | **1.772** | **2.277** | **0.651** | **62.7%** |
| LSTM | 1.832 | 2.358 | 0.626 | 61.1% |
| Naive (tomorrow = today) | 2.025 | 2.582 | 0.552 | 58.9% |
| 30-day mean | 2.041 | 2.684 | 0.515 | 59.7% |

Both networks clearly beat the baselines. Compared with the naive forecast, they cut MAE by about 10–12% and raise R² from 0.55 to above 0.62.

### Robustness across random seeds

A single run can favour one model by chance, so both models were retrained with 3 more seeds.

| Seed | SimpleRNN MAE (°C) | LSTM MAE (°C) |
|---|---|---|
| 1 | 1.752 | 1.760 |
| 7 | 1.753 | 1.764 |
| 42 | 1.772 | 1.832 |
| 123 | 1.786 | 1.807 |
| **Mean ± std** | **1.766 ± 0.016** | **1.791 ± 0.035** |

The gap between the two models (≈0.03 °C) is small, about the same size as the variation between runs. **On this task, SimpleRNN and LSTM perform practically the same.** The LSTM's results vary a little more from run to run.

### Learning curves

![Learning curves](images/learning_curves.png)

- Both models converge smoothly. Gradient clipping and the short 30-step window keep training stable.
- Validation loss is lower than training loss. Dropout is active only during training, and the validation year 1989 appears to have been slightly easier to predict.
- The LSTM starts from a lower loss but improves more slowly and needs more epochs (best epoch 23 vs 14).

### Predictions on the test year

![Predictions on the test year](images/predictions_test.png)

Both models follow the seasonal curve and most of the week-to-week movement. In the June–July zoom, the network forecasts are smoother than the actual series: they react to a cold or warm day but do not fully reproduce sudden one-day spikes. The naive forecast copies each spike one day late.

### Error analysis

![Error analysis](images/error_analysis.png)

- Points lie around the diagonal, with more spread at the extremes. The models **under-predict very warm nights and over-predict very cold nights**, which is typical for models trained with MSE.
- Errors are centred close to zero (mean bias +0.30 °C for SimpleRNN and +0.51 °C for LSTM). The largest single errors are about 6–7 °C, on days with sudden weather changes.

### Error by month

![MAE by month](images/mae_by_month.png)

| | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SimpleRNN | 1.80 | 1.57 | 1.83 | 1.56 | 2.00 | 1.45 | 1.46 | 1.34 | 2.63 | 2.05 | 1.90 | 1.68 |
| LSTM | 1.95 | 1.77 | 1.97 | 1.63 | 2.04 | 1.45 | 1.51 | **1.23** | 2.72 | 2.05 | 1.89 | 1.78 |
| Naive | 1.86 | 1.76 | 1.99 | 1.79 | 2.22 | 1.77 | 1.59 | 1.76 | 3.44 | 2.26 | 2.26 | 1.60 |

**Winter (Jun–Aug)** is the easiest season, with stable weather and errors around 1.2–1.5 °C. **September (early spring)** is the hardest, because weather is most changeable during the season transition. The networks gain the most over the naive forecast in that month (2.6–2.7 °C vs 3.4 °C).

### Multi-step forecasting (1 to 7 days ahead)

![MAE by forecast horizon](images/horizon_mae.png)

| Horizon | t+1 | t+2 | t+3 | t+4 | t+5 | t+6 | t+7 |
|---|---|---|---|---|---|---|---|
| SimpleRNN | 1.78 | 2.12 | 2.17 | 2.15 | 2.16 | 2.18 | 2.20 |
| LSTM | 1.84 | 2.21 | 2.26 | 2.26 | 2.28 | 2.31 | 2.32 |
| Naive | 2.04 | 2.66 | 2.86 | 2.79 | 2.78 | 2.86 | 2.78 |
| 30-day mean | 2.06 | 2.10 | 2.13 | 2.14 | 2.16 | 2.17 | 2.19 |

- The networks are much better than the naive forecast at every horizon.
- From two days ahead, their error is close to that of the **30-day average**. Past temperatures alone cannot predict the weather more than a day ahead, so the best the models can do is fall back on the recent average level. This is an honest limit of univariate forecasting.

### Forecast beyond the dataset

![Seven-day forecast](images/future_forecast.png)

For 1–7 January 1991, both models forecast nights of about 12–13 °C, in line with the late-December level.

### Why does the LSTM not win here?

The LSTM was designed to solve the vanishing-gradient problem over **long** sequences. In this project:

1. The input window is only **30 steps**, which is short enough for a SimpleRNN to train well, especially with gradient clipping.
2. Most of the useful signal is in the **last few days** (lag-1 correlation 0.78). The model does not need to remember a value from 30 days ago precisely.
3. The LSTM has **4× more parameters** with only about 2,900 training windows, so it has more capacity than the task needs. That explains its slightly larger run-to-run variation.

The LSTM's advantage would be expected to appear with **much longer windows** (for example a full year of history), with **multiple input features**, or on tasks where an early event decides a later output.

### Conclusion

1. Both recurrent models solve the task. They forecast tomorrow's minimum temperature with an MAE of about 1.8 °C, roughly 12% better than the naive forecast.
2. **SimpleRNN and LSTM are practically tied** (mean MAE 1.77 vs 1.79 °C over 4 seeds). The SimpleRNN is simpler, 4× smaller and 2× faster to train, so it is the more efficient choice for this short-window task.
3. Forecast quality depends on the season: winter is the easiest and early spring the hardest.
4. Beyond one day ahead, the error of both models approaches that of the 30-day average, which shows the limit of using past temperature alone.

### Limitations and future work

- Only one variable (temperature) is used. Adding **humidity, rainfall, wind, pressure and cloud cover**, plus calendar features such as day of year, should reduce error, especially for sudden changes.
- Try **longer input windows** (90–365 days), where the LSTM's long-term memory should matter more.
- Train a **direct multi-output model** (one network predicting all 7 days at once) instead of recursive forecasting, to limit error accumulation.
- Compare with **GRU**, **Bidirectional** and **1D-CNN + LSTM** models, and with classical models such as SARIMA.
- Results come from a single station. Results can change slightly between CPU and GPU, even with a fixed seed.

---

## 5. Coding

### Repository structure

```
temperature-forecasting-rnn-lstm/
├── README.md                            # this documentation
├── LSTM_Temperature_Forecasting.ipynb   # full notebook, with outputs
├── requirements.txt                     # Python packages for running locally
├── results.json                         # all metrics produced by the notebook
└── images/                              # charts used in this README
    ├── data_overview.png
    ├── autocorrelation.png
    ├── learning_curves.png
    ├── predictions_test.png
    ├── error_analysis.png
    ├── mae_by_month.png
    ├── horizon_mae.png
    └── future_forecast.png
```

### How to run

**Option A: Google Colab (recommended)**

1. Click the **Open in Colab** badge at the top of this page.
2. Choose *Runtime → Run all*. A GPU is not needed. On CPU, the whole notebook (including the 4-seed robustness check) takes about 5–6 minutes.

**Option B: locally**

```bash
git clone https://github.com/Kelly-0518/temperature-forecasting-rnn-lstm.git
cd temperature-forecasting-rnn-lstm
pip install -r requirements.txt
jupyter notebook LSTM_Temperature_Forecasting.ipynb
```

### Pipeline

```mermaid
flowchart LR
    A[Melbourne daily<br/>min. temperature<br/>GitHub CSV] --> B[Time-based split<br/>1981–88 / 1989 / 1990]
    B --> C[Min–max scaling<br/>fit on train only]
    C --> D[Sliding windows<br/>30 days → next day]
    D --> E1[SimpleRNN 64 → 32]
    D --> E2[LSTM 64 → 32]
    E1 --> F[Dropout → Dense 1]
    E2 --> F
    F --> G[Evaluation<br/>MAE, RMSE, R², baselines,<br/>per month, 1–7 day horizon,<br/>4 seeds]
```

### Key code

**1. Load the data directly from GitHub**

```python
URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv"
df = pd.read_csv(URL, parse_dates=["Date"], index_col="Date")
```

**2. Split by time, scale and build sliding windows**

```python
WINDOW = 30
values = df["Temp"].values.reshape(-1, 1).astype("float32")
train_end = int((df.index < "1989-01-01").sum())
val_end   = int((df.index < "1990-01-01").sum())

scaler = MinMaxScaler().fit(values[:train_end])        # fitted on training years only
scaled = scaler.transform(values)

def make_windows(series, start, end, window=WINDOW):
    X, y = [], []
    for i in range(max(start, window), end):
        X.append(series[i - window:i])                  # 30 past days  -> input  (30, 1)
        y.append(series[i])                             # the next day  -> target (1,)
    return np.array(X), np.array(y)

X_train, y_train = make_windows(scaled, 0, train_end)
X_val,   y_val   = make_windows(scaled, train_end, val_end)
X_test,  y_test  = make_windows(scaled, val_end, len(scaled))
```

**3. Build the SimpleRNN and LSTM models with the same structure**

```python
def build_model(cell="lstm"):
    Cell = layers.LSTM if cell == "lstm" else layers.SimpleRNN
    model = keras.Sequential([
        layers.Input(shape=(WINDOW, 1)),
        Cell(64, return_sequences=True),   # passes h_1 ... h_30 to the next layer
        layers.Dropout(0.2),
        Cell(32),                          # returns only the last hidden state h_30
        layers.Dropout(0.2),
        layers.Dense(1),                   # next-day temperature (scaled)
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3, clipnorm=1.0),
                  loss="mse", metrics=["mae"])
    return model
```

**4. Train with early stopping (BPTT happens inside `fit`)**

```python
keras.utils.set_random_seed(42)
model = build_model("lstm")
early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                           restore_best_weights=True)
history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                    epochs=60, batch_size=32, callbacks=[early_stop])
```

**5. Evaluate in °C and compare with the naive baseline**

```python
inv = lambda a: scaler.inverse_transform(np.asarray(a).reshape(-1, 1)).ravel()
actual = inv(y_test)
pred   = inv(model.predict(X_test))
naive  = inv(X_test[:, -1, 0])                          # tomorrow = today

print("LSTM  MAE:", mean_absolute_error(actual, pred))
print("Naive MAE:", mean_absolute_error(actual, naive))
```

**6. Recursive multi-step forecasting**

```python
def recursive_forecast(model, X, horizon=7):
    window, outputs = X.copy(), []
    for _ in range(horizon):
        step = model.predict(window, verbose=0)                      # predict next day
        outputs.append(step[:, 0])
        window = np.concatenate([window[:, 1:, :], step[:, None, :]], axis=1)  # slide window
    return np.stack(outputs, axis=1)
```

### From theory to code

| Concept | Where it appears in the code |
|---|---|
| Sequential input $x_1, \dots, x_T$ | `make_windows` turns the series into windows of shape `(30, 1)`: 30 time steps, 1 feature |
| Hidden state $h_t = \tanh(W_{xh} x_t + W_{hh} h_{t-1} + b_h)$ | `layers.SimpleRNN(...)` |
| Gates and cell state $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$ | `layers.LSTM(...)` |
| Stacked recurrent layers | `return_sequences=True` passes every $h_t$ of layer 1 into layer 2 |
| Shared weights across time steps | Parameter count does not depend on window length. SimpleRNN layer 1: 64 × (1 + 64 + 1) = 4,224. LSTM layer 1: 4 × 4,224 = 16,896 |
| Many-to-one output | Only the last hidden state $h_T$ of layer 2 goes to `Dense(1)` |
| Cost function $L = \frac{1}{N}\sum (y - \hat{y})^2$ | `loss="mse"` |
| Backpropagation Through Time | Done automatically by `model.fit()` on the unrolled network |
| Exploding-gradient protection | `clipnorm=1.0` in the Adam optimiser |
| Overfitting control | `Dropout(0.2)` and `EarlyStopping(patience=8, restore_best_weights=True)` |

### Requirements

Google Colab already has everything installed. For local runs, see [`requirements.txt`](requirements.txt): TensorFlow ≥ 2.15, pandas, NumPy, scikit-learn and Matplotlib. The results above were produced with TensorFlow 2.21, pandas 3.0, NumPy 2.5, scikit-learn 1.9 and Matplotlib 3.11 on CPU.

---

## References

1. Australian Bureau of Meteorology. *Daily minimum temperatures, Melbourne, 1981–1990.* Distributed via https://github.com/jbrownlee/Datasets
2. Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation, 9(8), 1735–1780.
3. Bengio, Y., Simard, P., & Frasconi, P. (1994). *Learning long-term dependencies with gradient descent is difficult.* IEEE Transactions on Neural Networks, 5(2), 157–166.
4. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts. https://otexts.com/fpp3/
5. Chollet, F., et al. *Keras documentation: SimpleRNN and LSTM layers.* https://keras.io/api/layers/recurrent_layers/

The dataset belongs to the Australian Bureau of Meteorology and is used here for educational purposes.
