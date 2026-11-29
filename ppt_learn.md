# Presentation Revision Notes & Slide-by-Slide Script
**Project:** Probabilistic Trading Dynamics: Understanding Stock Market Behavior through Probability and Statistical Models  
**Team 1:** Krishna Karthik Pathri, Jayaveer Venkata Sai Maddali, A Pranav  

---

## How to Use These Notes Tonight
* **The Golden Rule:** Don't read every bullet on the slide. Point to the main idea, explain it in plain English using the **"What to Say"** script, and drop 1–2 key numbers from the slide so Sir knows you built it and understand the math.
* **Suggested 3-Person Split (Optional):**
  * **Speaker 1 (Slides 1–6):** Intro, Problem Statement, Architecture, Data, Target & Features.
  * **Speaker 2 (Slides 7–15):** The 4 Models, Stacked Ensemble, Ranking, Monte Carlo, Leakage Prevention & Database.
  * **Speaker 3 (Slides 16–25):** Groq AI, Live Dashboard, Back-Test Setup, **Results, Diagnostics, Conclusions & Roadmap**.

---

## Slide 1: Title Slide
* **On the slide:** Project title, 15-session Indian equity scanner, 4 base models + stacked ensemble, walk-forward validation, Groq explanations, Team 1 names.
* **What to say:**
  > "Good morning, Sir. We are Team 1. Today we are presenting our project: **Probabilistic Trading Dynamics**. Instead of trying to predict an exact stock price—which is almost impossible due to market noise—we built an end-to-end probabilistic system that forecasts the **15-trading-session direction probabilities** (Up, Stable, or Down) for Indian NSE stocks using four distinct statistical and ML models, strict zero-leakage validation, and a grounded AI dashboard."

---

## Slide 2: Problem Statement
* **On the slide:** 3-class probability formula $P(Y_{t+15} \in \{\text{Down}, \text{Stable}, \text{Up}\} \mid \mathcal{F}_t)$ with $\sum P_c = 1$; No-Look-Ahead; Immutable SQLite Audit Trail; Grounded Groq AI.
* **What to say:**
  > "Why predict probabilities instead of exact prices? Because point-price predictions pretend to be certain in a very noisy market. A probability distribution—like 36% Up, 40% Stable, 24% Down—honestly expresses uncertainty.
  > We built the entire system around **three strict engineering rules**:
  > 1. **Zero Look-Ahead:** Every feature and model only sees data available at market close on day $t$.
  > 2. **Immutable Audit Trail:** Once a prediction is saved in SQLite, it cannot be edited or deleted—it gets scored honestly 15 sessions later.
  > 3. **Grounded AI:** Our Groq LLM only explains the numbers computed by our models; it can never change probabilities or hallucinate stock picks."

---

## Slide 3: System Architecture
* **On the slide:** 5-step pipeline: Data & Validation $\to$ FeatureStore $\to$ 4 Base Models $\to$ Ensemble & Ranking $\to$ Ledger & UI.
* **What to say:**
  > "Here is the bird's-eye view of our 5-stage pipeline.
  > First, we pull NSE market data and validate every row. Second, our `FeatureStore` computes 22 causal features. Third, we feed those into **four independent base models**—a Markov Chain, a Gaussian HMM, Bayesian HMC, and Gradient Boosting. Fourth, a **Stacked Ensemble** combines their votes and ranks stocks with a disagreement penalty and sector cap. Finally, everything is locked into an immutable SQLite ledger and displayed on our 10-page Streamlit app."

---

## Slide 4: Data Ingestion & Quality
* **On the slide:** YahooProvider, corporate actions formula $\text{OHLC}_{\text{adj}} = \text{OHLC}_{\text{raw}} \times (\text{adj\_close} / \text{close})$, row-level isolation, 232 audit flags on 495 symbols, eligibility gate ($\ge 300$ sessions, $\ge 5\text{ Cr}$ traded value), NSE holiday calendar + 45-min buffer.
* **What to say:**
  > "Real financial data is messy, so we didn't just blindly load CSVs.
  > First, we adjust all OHLC prices using the `adj_close / close` ratio so stock splits or dividends don't look like fake crashes.
  > Second, we use **row-level isolation**—if one stock has a bad row like a negative price or `high < low`, we drop only that stock-date and log it in our `data_quality` table (we caught 232 anomalies across 495 NIFTY symbols).
  > Third, to avoid illiquid penny stocks, a stock must have at least **300 trading days** of history and **5 Crore** in 20-day average traded value. We also wait 45 minutes after the 3:30 PM IST NSE close so we never scan partial-day candles."

---

## Slide 5: Target Definition
* **On the slide:** Frozen volatility band $\text{band}_t = 0.5 \cdot \sigma_{\text{daily}, t} \times \sqrt{15}$; 15-session return $R_{t \to t+15}$; Class shares (Down 24.7%, Stable 39.0%, Up 36.3% across 6,930 OOS rows).
* **What to say:**
  > "How do we define Up, Stable, and Down? A 2% move is huge for a calm stock like HDFC Bank, but normal noise for a volatile mid-cap. So we scale the threshold by each stock's own 60-day volatility using the square-root-of-time rule: $\text{band}_t = 0.5 \cdot \sigma_{\text{daily}, t} \cdot \sqrt{15}$.
  > If the 15-session return is above $+\text{band}_t$, it's **Up**; below $-\text{band}_t$, it's **Down**; inside the band, it's **Stable**.
  > **Crucial detail:** We **freeze** $\text{band}_t$ at the exact moment we make the forecast and store it in the database. That way, 15 days later, we grade the forecast against the exact same threshold with zero leakage."

---

## Slide 6: Feature Engineering
* **On the slide:** 14 Stock-Level Features (returns, 50-DMA distance, intraday/gap, vol20, ATR14, RSI, MACD, volume ratio, relative strength), 8 Market Features (market returns, vol, breadth 20/50/200, cross-sectional momentum), 3 HMM inputs, $(T \times N \times 22)$ panel, rolling-window standardization.
* **What to say:**
  > "Our `FeatureStore` computes **22 strictly causal features** stored as a wide $(T \times N \times 22)$ panel:
  > * **14 stock-specific features** covering momentum (returns, RSI, MACD), volatility (20-day vol, ATR), volume ratios, and relative strength against the stock's sector.
  > * **8 market-wide features** capturing overall market returns, volatility, and **market breadth** (what percentage of stocks are trading above their 20, 50, and 200-day moving averages).
  > * And we standardize all 22 features **strictly inside each rolling training window**, never using future mean or standard deviation."

---

## Slide 7: Model 1 — Hierarchical Markov Chain *(Extra Detail)*
* **On the slide:** Formula $P_{\text{stock}}(s' \mid s) = \frac{C_{\text{stock}}(s, s') + \alpha \cdot P_{\text{sector}}(s' \mid s)}{N_{\text{stock}}(s) + \alpha}$, 3-level empirical Bayes shrinkage: Market $\to$ Sector $\to$ Stock.
* **What to say:**
  > "Now let's walk through our **four diverse base models**, starting with Model 1: the **Hierarchical Markov Chain**.
  > A Markov Chain predicts the next state using *only* the stock's current visible state (`Up`, `Stable`, or `Down`). We chop history into non-overlapping 15-day blocks and count how often a stock moves from state $s$ to state $s'$.
  > **The problem:** A single stock might only have a few examples of rare transitions, which makes raw counts super noisy.
  > **Our solution (3-Level Dirichlet Shrinkage):** We blend three levels—Market $\to$ Sector $\to$ Stock.
  > * First, at the **Market** level, we add Laplace smoothing ($+1$ per class, $+3$ total) so no probability is ever zero.
  > * Then, we shrink each **Sector** toward the Market, and each **Stock** toward its Sector using a pseudo-count $\alpha \in \{10, 50, 250\}$ tuned on validation data.
  > * Think of $\alpha$ as adding $\alpha$ 'fake' transitions from the sector: if a stock has lots of data, it trusts itself; if it has little data, it safely falls back to its sector average."

---

## Slide 8: Model 2 — Causal Gaussian Market Regime HMM *(Extra Detail)*
* **On the slide:** 3-State Gaussian HMM on `[mkt_ret, mkt_vol10, breadth50]`; auto-labeled as Bullish, Bearish/Sideways, Volatile; Forward Algorithm $\boldsymbol{\alpha}_t \propto (\boldsymbol{\alpha}_{t-1} \mathbf{A}) \odot \mathbf{b}_t$; regime-conditional probabilities shrunk with $k_0$; **55.71% directional accuracy (when not Stable)**—highest among single models.
* **What to say:**
  > "Model 2 is our **Causal Gaussian Hidden Markov Model (HMM)**.
  > How is this different from Model 1? In a Markov Chain, the states are **visible** (we can literally see if Infosys went Up). In an HMM, the states are **hidden**—the market doesn't wear a badge saying 'I am in a Bearish regime today.'
  > So our HMM looks at 3 daily market clues—market return, 10-day volatility, and breadth—and infers 3 hidden market moods: **Bullish**, **Bearish/Sideways**, and **Volatile**.
  > **Very important for zero leakage:** We strictly use the **Forward Algorithm**, NOT Viterbi or backward smoothing, because smoothing peeks at future days to label today. Once we have today's causal regime probabilities, we multiply them by how each stock historically behaves in each regime (smoothed with $k_0$).
  > This model actually achieved the **highest directional accuracy (55.71%)** among all single models when the outcome wasn't Stable."

---

## Slide 9: Model 3 — Bayesian Multinomial Regression via HMC *(Extra Detail)*
* **On the slide:** Softmax regression with Gaussian priors $w_{\text{slope}} \sim \mathcal{N}(0, \tau^2)$; Damped Newton MAP $\to$ Laplace Whitening $\to$ Leapfrog HMC (400 iters, 20% burn-in, 150 samples); diagnostics (acceptance rate, Geyer ESS); `up_sd` uncertainty; **best single-model 3-class accuracy (36.13%)**.
* **What to say:**
  > "Model 3 is our **Bayesian Multinomial (Softmax) Regression** solved with **Hamiltonian Monte Carlo (HMC)**.
  > Unlike the first two time-series state models, this looks at all **22 technical features** linearly—and crucially, it measures **uncertainty**.
  > Instead of finding just *one* best set of weights, HMC samples **150 plausible sets of weights** from the posterior distribution. We average their predictions and save the standard deviation (`up_sd`) so we know when the model is unsure.
  > **Why Laplace Whitening?** Because stock features are correlated, standard MCMC gets stuck in narrow probability valleys. So we first find the peak (MAP) using Damped Newton, **whiten the space** using the inverse Hessian's Cholesky factor to turn the curved valley into a smooth round bowl, and then run 400 HMC leapfrog steps. We also log acceptance rate and Effective Sample Size (ESS) for MCMC health.
  > The prior scale $\tau$ acts like a leash to prevent overfitting—and this gave us the **best single-model 3-class accuracy at 36.13%**."

---

## Slide 10: Model 4 — Regularized Gradient Boosting *(Extra Detail)*
* **On the slide:** `HistGradientBoostingClassifier`, pooled cross-sectional fit (stride = 3), conservative constraints (`max_depth=3`, `min_samples_leaf=40`, `l2=5.0`, $\eta=0.05$), staged validation early stopping, **zero-round fallback** to base rates (fixed v1 overfitting of 0.727 MC-Brier).
* **What to say:**
  > "Model 4 is **Regularized Gradient Boosting (GBM)**—our only **non-linear** model.
  > While Bayesian HMC assumes straight-line effects, decision trees can capture combinations like *'high RSI AND low volatility.'*
  > However, trees love to overfit noisy stock data—in fact, in our first version (v1), ML overfit badly and got a terrible 0.727 Brier score.
  > So we locked it down hard: shallow trees (`max_depth=3`), strong L2 regularization, **stride = 3** (taking every 3rd row so overlapping 15-day labels don't fool it), and a **Zero-Round Fallback**. At every tree from 1 to 120, we check the purged validation log-loss. If even 1 tree performs worse than simply guessing historical base rates, it stops at $k^* = 0$ and safely outputs the base rates."

---

## Slide 11: Stacked Ensemble
* **On the slide:** Convex opinion pool $P_{\text{ens}} = \sum_{m=1}^4 w_m P_m + w_5 P_{\text{base}}$; weights learned via L-BFGS-B on resolved OOS forecasts; Learned Live Weights table (Base Rates 22.5%, Bayes 19.9%, Markov 19.6%, GBM 19.1%, HMM 18.9%).
* **What to say:**
  > "Now we combine all four experts using a **Stacked Ensemble**—a convex weighted average where all weights are positive and sum to 1.
  > Notice the 5th component: we deliberately include **Historical Base Rates (Climatology)** inside the stacker. Why? It acts as a built-in safety anchor. If the models get noisy out-of-sample, the L-BFGS-B optimizer automatically shifts weight toward the base rates.
  > Looking at the learned live weights on the right (trained on 8,430 resolved out-of-sample rows), it's very balanced: **22.5% Base Rates**, and roughly **19–20% each** for Bayes, Markov, GBM, and HMM. That tells us no single model dominates, and combining them reduces variance."

---

## Slide 12: Ranking & Buy List
* **On the slide:** $\text{edge} = P(\text{Up}) - P(\text{Down})$; $\text{score} = \text{edge} \cdot (1 - \text{clip}(\sigma_{\text{models}}/0.25, 0, 0.5))$; Conviction Tiers (High/Moderate/Low); Top 10 picks with `max_per_sector = 2`; Avoid List.
* **What to say:**
  > "Once we have ensemble probabilities for every stock, how do we rank them into an actionable Buy List?
  > First, we compute the **edge**: $P(\text{Up}) - P(\text{Down})$.
  > Second, we apply a **disagreement penalty**: if our 4 base models strongly disagree on a stock (high $\sigma_{\text{models}}$), we slash its score by up to 50%.
  > Third, we group stocks into **High, Moderate, and Low** conviction tiers (High requires $P(\text{Up}) \ge 42\%$, edge $\ge 8\%$, and low disagreement $\le 0.12$).
  > Finally, our Top-10 Buy List enforces a **sector cap of max 2 stocks per sector** so the user doesn't end up with 10 IT stocks, plus an Avoid List for the highest $P(\text{Down})$ risk."

---

## Slide 13: Monte Carlo Cross-Check
* **On the slide:** Regime-Switching Student-$t$ ($\nu=5$) Path Simulator (5,000 paths); $S_t \sim \text{Markov}(A, \pi_0)$, $r_t = \mu_{S_t} + \sigma_{S_t} z_t$; independent parametric sanity check (not part of the ensemble).
* **What to say:**
  > "On the individual Stock Analysis page, we also run a **5,000-path Monte Carlo Simulator** as an independent sanity check—it is *not* part of the ensemble vote.
  > Starting from today's causal HMM regime, each of the 5,000 paths steps forward 15 days: it randomly transitions between market regimes using matrix $\mathbf{A}$, and draws daily return shocks from a **Student-$t$ distribution with 5 degrees of freedom**.
  > Why Student-$t$ instead of a Normal bell curve? Because stock markets have **fat tails**—sudden crashes and spikes happen way more often than a Gaussian distribution predicts. Counting how many of the 5,000 paths end Up, Stable, or Down gives the user a quick visual cross-check against our ensemble."

---

## Slide 14: Leakage Prevention
* **On the slide:** Walk-Forward timeline with 15-session purge gap; 5 Leakage Guards; Automated Look-Ahead Audit (Delete Future & Perturb Future tests passed on 3 real dates).
* **What to say:**
  > "Sir, in financial ML, **data leakage is the #1 way projects fake high accuracy**. We treated leakage prevention as a first-class priority.
  > Because our target looks 15 sessions ahead, we enforce a strict **15-session purge gap** between the training window and the validation block—no training label is allowed to touch or overlap the validation period.
  > Even better, we didn't just trust our code—we wrote an **Automated Look-Ahead Audit**. On three real historical dates, we literally **deleted all future prices** after forecast day $b$, and in a second test **replaced all future prices with random noise**. In both tests, our forecasts stayed **100% bit-for-bit identical**. That mathematically proves zero look-ahead leakage."

---

## Slide 15: Data Persistence (SQLite Ledger)
* **On the slide:** 11-Table Relational Schema (Market Data, Forecast Ledger, Resolution & Eval, Ops & AI Cache); Immutability triggers (`BEFORE UPDATE` / `BEFORE DELETE` raise `ABORT`); Thread-Local WAL mode.
* **What to say:**
  > "To back this up like a real production system, we designed an **11-table SQLite database** running in concurrent WAL mode.
  > The coolest engineering feature here is our **Immutability Triggers**: SQLite physically blocks any `UPDATE` or `DELETE` on live predictions by raising an `ABORT` error. Once a scan runs, it is locked in history until 15 sessions pass and the resolver joins it with `actual_outcomes`."

---

## Slide 16: AI Insights (Groq)
* **On the slide:** Anti-Hallucination Guardrails (strict evidence binding, temperature = 0.2, no probability overrides); Model fallback chain + zero-key deterministic fallback; 6 cached narrative capabilities (Buy Report, Market Briefing, Stock Explanation, Report Card, Post-Mortem, Ask the Analyst Chat).
* **What to say:**
  > "Raw probability tables can be hard for a regular user to read, so we integrated **Groq LLMs** to generate plain-English briefings—like Buy Reports, Market Briefings, and Post-Mortems on past misses.
  > To stop LLM hallucinations, we set `temperature = 0.2` and bind the prompt strictly to engine-computed JSON numbers—the LLM can never invent price targets or alter probabilities. We also built a **model fallback chain** and a **deterministic rule-based fallback**, so even if the internet or API key is off, the dashboard never breaks. Everything is hash-cached in SQLite to avoid duplicate API calls."

---

## Slide 17 & Slide 18: Streamlit Application (1/2 & 2/2)
* **On Slide 17:** 10-page navigation list + Screenshot of the live 15-Day Buy Scanner (336 eligible stocks, TCS Rank 1 at 36.3% P(Up), RELIANCE, ICICIBANK, etc.).
* **On Slide 18:** Screenshot of BSE Stock Analysis page (candlestick chart shaded by HMM regimes + probability metrics) + v5 Production Hardening (`safe()` wrapper, unified filters, instant tier recalc, graceful fallbacks).
* **What to say (combine smoothly across both slides):**
  > "These two slides show our **10-page interactive Streamlit dashboard**.
  > On Slide 17, you can see the **Live Buy Scanner** running across 336 eligible NSE stocks. Users can filter by sector, conviction tier, or minimum $P(\text{Up})$, and instantly inspect the Buy Picks, All Stocks, Avoid List, or side-by-side comparisons.
  > On Slide 18, you can see our **Stock Analysis page** for BSE—notice how the background of the price chart is shaded by the HMM's most likely market regime, right above the probability breakdown. Under the hood, we hardened the app with page-level `safe()` exception isolation and instant sidebar tier recalculation so one bad stock never crashes the UI."

---

## Slide 19: Experimental Setup *(Results Section — Speak Confidently!)*
* **On the slide:** 5 NSE Large-Caps (RELIANCE, TCS, HDFCBANK, INFY, ICICIBANK), 10 years (2016–2026, 2,472 sessions); 756-day train window, refit every 21 sessions; 6,930 OOS stock-forecasts; v1 $\to$ v5 methodological disclosure; Benchmark: Expanding Climatology; Proper scoring rules (MC-Brier, RPS, Log-Loss).
* **What to say:**
  > "Now let's get to the most important part: **our 10-year walk-forward back-test**.
  > We tested 5 major NSE large-caps—Reliance, TCS, HDFC Bank, Infosys, and ICICI Bank—over 10 years (2016 to 2026), generating **6,930 strictly out-of-sample forecasts**.
  > We also want to be completely transparent about our iteration from **v1 to v5**: our first version had fixed regularization and overfit the 5-stock sample (ML scored a poor 0.727 Brier). Adding inside-window purged validation fixed that overfitting.
  > We evaluate using **proper scoring rules**—Multiclass Brier Score, RPS, and Log-Loss (where lower is better)—against a tough benchmark: **Expanding Climatology**, which simply predicts the historical Up/Stable/Down frequencies seen up to day $t$. And because 15-day windows overlap, we use **block-bootstrap confidence intervals** to account for serial correlation."

---

## Slide 20: Model Evaluation Results *(CRITICAL — How to Convince Sir!)*
* **On the slide:** Full metrics table + 3 bar charts (MC-Brier, Log-Loss, 3-Class Acc).
  * **Stacked Ensemble:** Best among all our models on every probability metric (**MC-Brier 0.6676**, **RPS 0.2152**, **Log-Loss 1.1009**).
  * **Climatology Baseline:** MC-Brier **0.6626**, Log-Loss **1.0926**, Acc **37.03%**.
  * **Key Statistical Finding:** Ensemble Brier skill vs. Climatology = $-0.0075$, 95% Block-Bootstrap CI `[-0.01095, +0.00249]` (includes 0).
* **What to say (Frame this as Scientific Rigor, NOT Failure!):**
  > "Here are our exact out-of-sample results across all 6,930 forecasts, and there are **two very important takeaways**:
  >
  > **Takeaway 1 — Ensembling Works:** Look at the green bar (**Stacked Ensemble**). It beats *every single individual base model*—Bayes, HMM, Markov, and GBM—on **all three proper scoring rules**: lowest Brier score (0.6676), lowest RPS (0.2152), and lowest Log-Loss (1.1009). Combining diverse models genuinely reduces forecast error and variance.
  >
  > **Takeaway 2 — Honest Comparison vs. Climatology:** Notice the grey bar (**Climatology Baseline**, Brier 0.6626). Our ensemble's 95% block-bootstrap confidence interval against climatology is `[-0.011, +0.0025]`, which **includes zero**. Statistically, on 5 mega-cap stocks, our ensemble **matches** climatology without beating it.
  >
  > **Why is this actually a strong scientific result, Sir?** Because RELIANCE, TCS, HDFC, INFY, and ICICI are the 5 most liquid, heavily analyzed stocks in India—they are very close to **weak-form market efficiency** at a 15-day horizon. Many student projects claim 80% stock accuracy only because of hidden look-ahead leakage. By eliminating leakage and tuning regularization properly, our system honestly converged close to calibrated base rates instead of hallucinating false alpha."

---

## Slide 21: Back-Test Diagnostics *(Explain the 0% Down Recall!)*
* **On the slide:** Calibration plot of $P(\text{Up})$, Rolling 60-date MC-Brier, Rolling share ending Up, Confusion Matrix (Down recall 0.0%, Stable 59.9%, Up 36.7%), Learned Weights, Yearly Stability (2021–2026).
* **What to say:**
  > "Slide 21 digs deeper into the diagnostics—and let me address the **Confusion Matrix** right away because it's a great question: **Why is Down recall 0.0%?**
  > It does *not* mean our model predicts 0% probability of going Down! Remember, our models output *calibrated probabilities*. Across this 2021–2026 bull-leaning market, the base rate for Down was only ~25%, while Stable was ~39% and Up was ~36%. Because the model is well-calibrated, $P(\text{Down})$ rises during risky periods (say from 20% to 33%), which triggers our **Avoid List**, even though `Stable` or `Up` still slightly wins the hard `argmax`. That's exactly why we evaluate with **Brier/Log-Loss** and rank by continuous probabilities rather than hard argmax labels!
  > Looking at the top plots: our **calibration curve** sits tightly around the 45-degree diagonal, and the **rolling Brier score** stays stable across 2021–2026 without blowing up during market shifts."

---

## Slide 22: Buy-List Evaluation *(Honest Statistical Testing)*
* **On the slide:** Table + grouped bar chart comparing Buy-List Picks Up % vs Random Picks Up % (same dates) vs All Stocks Up %.
  * All Picks (Signal Close, $n=2,772$): 34.7% Up vs 34.2% Random ($p = 0.221$).
  * High Tier (+1 Session, $n=103$): **41.7% Up** vs 40.1% Random, **Down drops to 10.7%** (vs 27.3% overall), Avg Return **+1.538%** (vs +0.562%), but wide CI (33%–51%) due to small $n=103$.
* **What to say:**
  > "Next, we tested whether our **Buy-List ranking** actually beats picking stocks at random on the exact same dates, both at signal close and with realistic **+1 session execution**.
  > * Across **All Picks**, our top-2 picks went Up 34.7% of the time vs. 34.2% for random picks ($p = 0.221 > 0.05$). So on a tiny 5-stock universe, there is **no statistically significant ranking edge**.
  > * However, look at the **High Conviction Tier** ($n=103$): when all 4 models agree with high edge, **Down outcomes drop dramatically from 27.3% down to 10.7%–12.6%**, and average 15-session returns jump from **+0.56% to +1.54%**. We honestly note that $n=103$ is too small for statistical significance yet—and the big lesson here is the **Universe Effect**: cross-sectional ranking needs 500 stocks to separate winners from losers, not just 5 mega-caps that move together."

---

## Slide 23: Live Status & Verification
* **On the slide:** Pre-built SQLite ledger (72,750 base rows + 43,650 ensemble rows); Latest live scan (2026-11-27) expanded to **171 NIFTY equities** (855 live rows); 5-stock live probabilities (TCS Rank 1 at 36.3%); Automated pytest suite: **12/12 passed in 14.04s**.
* **What to say:**
  > "To show this isn't just a notebook experiment, here is our live production status:
  > * Our pre-built SQLite ledger already holds over **116,000 walk-forward rows** plus our latest live scan expanded to **171 NIFTY equities**—all locked as immutable forward tests awaiting 15-session resolution.
  > * And our automated `pytest` suite passes **12 out of 12 tests in 14 seconds**, verifying our zero-look-ahead audit, SQLite immutability triggers, edge-case resilience, and Groq fallbacks."

---

## Slide 24: Limitations & Roadmap *(Strong Closing Impression)*
* **On the slide:**
  * **Limitations:** Short-horizon low SNR, Survivorship bias (using today's mega-caps / current NIFTY 500), Serial correlation from overlapping windows, Yahoo Finance / NSE holiday CSV caveats.
  * **Future Enhancements:** Full NIFTY 500 walk-forward (helps pooled Bayes & GBM), Point-in-time historical constituents (`universe_history`), Automated 16:30 IST live forward tracking, Educational research disclaimer.
* **What to say:**
  > "To wrap up, we want to highlight our **limitations and clear roadmap**:
  > 1. **Low Signal-to-Noise:** 15-day direction in efficient large-caps is inherently hard, so probabilities staying near base rates is expected.
  > 2. **Survivorship Bias & Overlap:** Our 5-stock back-test uses today's surviving mega-caps, and overlapping 15-day horizons reduce effective sample size (which we mitigated with block-bootstrap CIs).
  > 3. **Where we go next:** Scaling the walk-forward back-test to the **full NIFTY 500** gives our pooled Bayesian HMC and GBM models 100x more cross-sectional breadth to learn real signals, while populating `universe_history` with point-in-time index constituents eliminates survivorship bias.
  > Finally, we emphasize that this is strictly a **probabilistic reasoning research system**, not financial advice."

---

## Slide 25: Thank You
* **What to say:**
  > "Thank you, Sir! We are happy to answer any questions—and if you'd like, we can also show a quick live demo of the Streamlit dashboard."

---

## Tough Questions Sir Might Ask (And How to Nail Them!)

### Q1: "Wait—your models didn't beat the Climatology baseline. Does that mean your project failed?"
> **Answer:** "Not at all, Sir—in quantitative finance, **matching climatology with zero leakage on the 5 most efficient Indian mega-caps is actually the textbook honest result** (consistent with the Efficient Market Hypothesis). What we proved is:
> 1. **Our engineering & statistical pipeline works:** Ensembling beat all 4 individual models on Brier, RPS, and Log-Loss, and purged validation completely eliminated the v1 overfitting.
> 2. **We didn't cheat:** If we had allowed look-ahead leakage or data snooping, we could have easily shown 70% accuracy, which would be scientifically invalid.
> 3. **We identified the exact bottleneck:** 5 correlated mega-caps don't give cross-sectional models enough breadth—expanding to the full NIFTY 500 is where pooled models and ranking can find real dispersion."

### Q2: "Why did you use 4 completely different models instead of just one Deep Learning / LSTM model?"
> **Answer:** "Because financial time series have very low signal-to-noise and limited independent samples (~165 non-overlapping 15-day blocks in 10 years). Deep neural networks easily memorize noise here. Instead, we combined **four complementary probabilistic paradigms**: visible state persistence (Markov), hidden macro regimes (HMM), linear feature uncertainty (Bayesian HMC), and non-linear interactions (regularized GBM)—and our results proved that the ensemble beats every single model alone."

### Q3: "Why is Down Recall 0% in your confusion matrix?"
> **Answer:** "Because `argmax` picks whichever single class has the highest probability. Since Stable (~39%) and Up (~36%) occurred much more often than Down (~25%) from 2021–2026, a well-calibrated model rarely gives $P(\text{Down}) > 40\%$ on large-caps. However, $P(\text{Down})$ *does* still vary meaningfully and drives our **Avoid List** and **Edge** score—which is why proper probabilistic scoring rules (Brier/Log-Loss) are much better metrics here than raw accuracy."

### Q4: "How do you know there is no data leakage in your back-test?"
> **Answer:** "We enforce 5 code-level guards—causal rolling features, forward-only HMM filtering (never Viterbi/smoothing), frozen volatility bands, a 15-session purge gap between train and validation, and an expanding stacker—and we verified it with an **automated unit test** that deletes and randomizes all future prices after date $b$ and asserts that the forecasts are bit-for-bit identical."

### Q5: "What is the role of Groq AI? Is the LLM predicting stock prices?"
> **Answer:** "No, Sir—the LLM **never** predicts prices or alters probabilities. All math is done strictly by our statistical models. Groq only receives the engine's final JSON numbers with `temperature = 0.2` and translates them into readable reports, with a deterministic rule-based fallback if the API is unavailable."
