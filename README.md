# Deep Learning End-Sem Project: Viva Preparation Notes
**Project Title:** Image Segmentation of SAR-Based Images for Estimating Flooded Areas  
**Dataset:** Sen1Floods11 (15-Channel Co-registered Sentinel-1 SAR + Sentinel-2 Optical)  
**Core Progression:** 6 Baselines (Assignments 2 & 3) $\rightarrow$ 10 Skip-Attention Ablations (Stage 1) $\rightarrow$ 4 Global Context Ablations (Stage 2) $\rightarrow$ Weighted Metric-Diverse Specialist Ensemble

---

## 1. How to Answer Your Professor's Core Questions (The "Why" & "Where")

Your professor explicitly warned against *"blindly adding attentions and transformers at incorrect positions"* and emphasized proving **why** each component was chosen across **10–15 experiments**. Here is your exact defense strategy:

1. **Why did we start with Vanilla UNet++ (ResNet-34)?**
   * Across Assignments 2 and 3, we tested 6 baselines: U-Net ($0.4313$ IoU), LinkNet ($0.4378$), PSPNet ($0.4308$), BASNet ($0.5935$), DeepLabV3+ ($0.6002$), and Vanilla UNet++ ($0.6122$).
   * Vanilla UNet++ won because nested dense skip connections bridge the semantic gap between raw multi-sensor features and high-level flood masks.
   * **Error Analysis of Vanilla UNet++:** On the 4,474-image evaluation, it still produced **$56.80\text{M}$ False Negatives** (broken thin rivers/tributaries) and **$29.31\text{M}$ False Positives** (SAR speckle noise, mountain shadows, and smooth asphalt roads).

2. **Why did we insert Stage 1 Attention Modules at the Encoder Skip Connections ($e_1 \dots e_5$)?**
   * **Exact Position:** Directly on the 5 ResNet-34 encoder outputs (`features[1..5]` in `EnhancedUNetPP`) *before* they enter the UNet++ nested decoder.
   * **Why NOT in the decoder or input?**
     * At the **input** ($15 \times 512 \times 512$), spatial resolution is too high and features are raw/unabstracted.
     * In the **decoder**, corrupted features from cloudy Sentinel-2 channels or noisy SAR speckle have *already* been concatenated and mixed.
     * Placing attention on **$e_1 \dots e_5$** acts as a **dynamic quality gate** right before skip-fusion: channel attention suppresses cloud-corrupted optical channels in favor of all-weather Sentinel-1 SAR (VV/VH), while spatial/directional attention suppresses isolated speckle pixels while preserving continuous river paths.

3. **Why did we insert Stage 2 Context Modules at the Bottleneck ($e_5$) / Neck ($e_2 \dots e_5$)?**
   * **Exact Position:** At the deepest encoder layer $e_5$ ($16 \times 16 \times 512$) for ASPP, ViT, and 2D-SSM, and across $e_2 \dots e_5$ for FPN.
   * **Why here?** Standard $3 \times 3$ convolutions have a small local receptive field, causing flood basins split by bridges or cloud banks to fragment. Placing global context at $e_5$ ($16 \times 16 = 256$ spatial positions) gives every pixel a global view of the watershed with minimal compute overhead ($\approx 153\text{ GFLOPs}$ vs. $152.53\text{ GFLOPs}$ baseline).

4. **Why a Weighted Metric-Diverse Specialist Ensemble instead of a single model?**
   * Our 14 controlled ablations revealed a fundamental trade-off in flood mapping:
     * **EMA (Exp 10)** achieved the highest Clean Precision ($0.9340$) and Combined Accuracy ($0.9287$) — best at killing speckle false positives.
     * **GCT (Exp 09)** achieved the highest attention Recall ($0.8334$) and near-best Area MAE ($0.3282\text{ km}^2$) — best at capturing full flood extent.
     * **CoordAtt (Exp 05)** achieved the highest single-model Combined IoU ($0.6142$) — best at preserving directional river geometry.
     * **ASPP (Exp 11)** achieved the highest Stage-2 Clean IoU ($0.7542$) — best at multi-scale flood basins.
   * Combining them via **leak-free Simplex Grid Search on the 89-image Validation Set** yielded weights $[0.30, 0.40, 0.05, 0.25]$ (Val IoU $0.8115$), achieving the **highest Combined IoU ($0.6156$), Combined Dice ($0.7620$), and Clean Accuracy ($0.9776$)** in the entire study.

---

## 2. Dataset & Preprocessing Pipeline (`dataset_v4.py`, `convert_to_tensors`)

* **Sen1Floods11 Benchmark:** $4,831$ paired $512 \times 512$ chips at $10\text{m}$ resolution ($1\text{ pixel} = 100\text{ m}^2 = 10^{-4}\text{ km}^2$).
  * **Hand-Labeled Tier ($446$ chips):** Split with `seed=42` into $60\%$ Train ($\approx 267$), $20\%$ Val ($89$), and $20\%$ Clean Test ($\approx 90$).
  * **Weakly Labeled Tier ($4,384$ paired chips):** Otsu-thresholded SAR labels held out *strictly* for large-scale combined evaluation ($90 + 4,384 = 4,474$ chips) to test generalization across global biomes without polluting supervised training.
* **15-Channel Fusion:**
  * **Sentinel-1 ($2$ channels: VV, VH):** Per-channel min-max normalization clipped to $[0, 1]$. All-weather microwave backscatter (smooth water = specular reflection = dark/low backscatter).
  * **Sentinel-2 ($13$ multispectral channels):** Divided by $10000.0$ (surface reflectance scaling) and clipped to $[0, 1]$. Provides spectral water cues (NDWI/MNDWI) when cloud-free.
  * **Invalid Pixels (`-1`):** Mapped to `0.0` so cloud/no-data masks do not corrupt loss gradients.

---

## 3. Baseline Architecture: U-Net vs. UNet++ (Exp 00)

### Standard U-Net (Assignment 2 Baseline)
* Symmetric encoder-decoder with **direct skip connections** that concatenate low-level encoder features ($e_i$) directly with high-level upsampled decoder features ($d_i$).
* **Limitation (Semantic Gap):** $e_1$ contains raw edges and SAR speckle, while $d_1$ contains abstract semantic water masks. Direct concatenation forces the network to fuse semantically incompatible feature maps.

### Vanilla UNet++ (Exp 00 Baseline — ResNet-34 Encoder)
* Replaces plain skip connections with **nested, dense convolutional skip pathways** ($X^{i,j}$):
  $$x^{i,j} = \begin{cases} \mathcal{H}(e_i), & j = 0 \\ \mathcal{H}\Big(\big[\, [x^{i,k}]_{k=0}^{j-1},\; \mathcal{U}(x^{i+1, j-1}) \,\big]\Big), & j > 0 \end{cases}$$
* **How it works:** Intermediate conv blocks ($\mathcal{H}$) gradually enrich encoder features semantically *before* fusing them with upsampled ($\mathcal{U}$) deeper features, while dense connections ($[x^{i,0}, \dots, x^{i,j-1}]$) preserve fine spatial boundaries.
* **Encoder Channels (ResNet-34):** $e_1: 64$, $e_2: 64$, $e_3: 128$, $e_4: 256$, $e_5: 512$ (from $256 \times 256$ down to $16 \times 16$).

---

## 4. Loss Function & Evaluation Metrics (Viva Formulas & Intuition)

### Why Binary Focal Loss ($\alpha = 0.25, \gamma = 2.5$)?
$$\mathcal{L}_{\text{Focal}}(p_t) = -\alpha (1 - p_t)^{\gamma} \log(p_t)$$
* **Reason:** Satellite flood chips are heavily **class-imbalanced** ($\approx 85\text{--}92\%$ dry land, $\approx 8\text{--}15\%$ water). Standard Binary Cross-Entropy (BCE) gets overwhelmed by millions of easy background land pixels. The modulating factor $(1 - p_t)^\gamma$ down-weights easy background pixels and forces the model to focus on hard flood boundaries and narrow rivers.

### Why IoU and Dice Score instead of just Pixel Accuracy?
* **The Accuracy Trap:** If an image is $90\%$ dry land and a model predicts *all zeros (no flood)*, it still gets **$90\%$ Pixel Accuracy** while completely failing disaster response!
* **IoU (Jaccard Index):** Penalizes both False Positives (speckle) and False Negatives (missed water) strictly relative to the union of predicted and true flood regions:
  $$\text{IoU} = \frac{TP}{TP + FP + FN}$$
* **Dice Score (F1-Score):** Harmonic mean of Precision and Recall; gives $2\times$ weight to True Positives in both numerator and denominator, making it sensitive to boundary overlap on thin river networks:
  $$\text{Dice} = \frac{2TP}{2TP + FP + FN} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
* **Flooded Surface Area MAE ($\text{km}^2$):** Converts pixel-level segmentation errors into physical hydrological impact ($1\text{ pixel at }10\text{m} = 100\text{ m}^2 = 10^{-4}\text{ km}^2$):
  $$\text{Area MAE} = \frac{1}{M} \sum_{m=1}^{M} |\hat{A}_m - A_m| \times 10^{-4}\;[\text{km}^2]$$

---

## 5. Quick-Reference Cheat Sheet: All 14 Modules Tested

### Stage 1: Encoder-Skip Attention Mechanisms (Exp 01–10)
*Inserted on $e_1 \dots e_5$ to dynamically weight SAR vs. Optical channels and filter spatial speckle.*

| Exp | Module | Core Mechanism | Why It Matters in Our Study |
| :--- | :--- | :--- | :--- |
| **01** | **SE** (CVPR '18) | Global Avg Pool $\rightarrow$ $C/16$ MLP $\rightarrow$ Sigmoid channel weights | Reweights the 15 SAR/Optical channels globally; boosts Comb. IoU ($0.5918 \rightarrow 0.6089$). |
| **02** | **ECA** (CVPR '20) | Adaptive 1D conv ($k \ge 3$) on GAP without dimensionality reduction | Avoids MLP bottleneck; parameter-free overhead ($26.116\text{M}$ params). |
| **03** | **CBAM** (ECCV '18) | Sequential Channel (GAP+GMP) $\rightarrow$ $7\times 7$ Spatial gate | Strong Combined IoU ($0.6123$) & Precision ($0.9226$), validating literature [16]. |
| **04** | **scSE** (MICCAI '18) | Parallel Channel SE + $1\times 1$ pixel-wise Spatial gate | Additive recalibration; high Clean Precision ($0.9114$). |
| **05** | **CoordAtt** (CVPR '21) | Factorizes 2D pooling into $H\times 1$ and $1\times W$ directional pools | **Best single-model Combined IoU ($0.6142$)** — preserves long, thin meandering rivers! |
| **06** | **SimAM** (ICML '21) | Closed-form 3D neuron energy attention ($0$ learnable params) | **Best Area MAE ($0.3234\text{ km}^2$)** & 2nd-best Comb. IoU ($0.6131$) with **zero** extra params. |
| **07** | **BAM** (BMVC '18) | Parallel Channel + Dilated $3\times 3$ ($d=4$) Spatial residual gate | Captures wider spatial context around flood edges ($0.7352$ Clean IoU). |
| **08** | **Triplet** (WACV '21) | 3-branch cross-dimension rotation: $(C,H)$, $(C,W)$, $(H,W)$ | High Clean Precision ($0.9322$), though channel rotation slightly hurt weak-set recall. |
| **09** | **GCT** (CVPR '20) | $L_2$-norm channel embedding + cross-channel normalization + $\tanh$ gate | **Highest attention Recall ($0.8334$)** & $0.3282\text{ km}^2$ Area MAE; **40% weight in Ensemble**. |
| **10** | **EMA** (ICASSP '23) | $g=8$ channel groups combining $1\times 1$ directional + $3\times 3$ local via cross-spatial Softmax | **Highest Clean Precision ($0.9340$) & Comb. Acc ($0.9287$)**; **30% weight in Ensemble**. |

### Stage 2: Global Context & Multi-Scale Modules (Exp 11–14)
*Inserted at bottleneck $e_5$ (or neck $e_2 \dots e_5$) to capture long-range watershed connectivity.*

| Exp | Module | Core Mechanism | Key Finding |
| :--- | :--- | :--- | :--- |
| **11** | **ASPP** | Parallel $1\times 1$, dilated $3\times 3$ ($d=3,6,9$), and image GAP on $e_5$ | **Best Stage-2 model ($0.7542$ Clean IoU, $0.8034$ Val IoU)**; **25% weight in Ensemble**. |
| **12** | **FPN Neck** | Top-down lateral fusion ($e_5 \rightarrow e_4 \rightarrow e_3 \rightarrow e_2$) with $3\times 3$ smoothing | Multi-scale neck ($0.7393$ Clean IoU), redundant with UNet++'s existing dense skips. |
| **13** | **Bottleneck ViT** | 2-layer 8-head MHSA on $16\times 16$ tokens ($N=256$) with 2D sin-cos PE | Global self-attention ($0.9235$ Precision), but quadratic token attention needs more data than $267$ clean chips. |
| **14** | **Bottleneck 2D-SSM** | Mamba-style 4-way bidirectional selective scan ($\text{Left}\leftrightarrow\text{Right}, \text{Top}\leftrightarrow\text{Bottom}$) | Linear $O(N)$ global scan; outperforms ViT on Combined IoU ($0.5950$ vs. $0.5877$). |

---

## 6. Rapid-Fire Viva Q&A (Likely Questions from Your Examiner)

* **Q1: Why did Vanilla UNet++ (`Exp 00`) get $0.7556$ on Clean Test, while your Ensemble got $0.7536$, yet you claim the Ensemble is better?**
  * **A:** Clean Test has only $\approx 90$ chips from hand-labeled regions, where Vanilla UNet++ overfits slightly. When tested across **all $4,474$ global chips (Combined Test + Weak)**, Vanilla UNet++ drops sharply to **$0.5918$ IoU**, whereas our Weighted Specialist Ensemble achieves the **highest Combined IoU ($0.6156$), Combined Dice ($0.7620$), and Clean Accuracy ($0.9776$)** across the entire 15-experiment study.
* **Q2: Why didn't ViT (Exp 13) or 2D-SSM (Exp 14) beat ASPP (Exp 11)?**
  * **A:** Transformers and State-Space Models lack convolutional inductive bias and require thousands of training images to learn spatial locality from scratch. With only $\approx 267$ hand-labeled training chips, **ASPP's multi-rate dilated convolutions ($d=1,3,6,9$)** provide strong translation-equivariant multi-scale receptive fields without overfitting.
* **Q3: How did you ensure there was no data leakage when finding the ensemble weights $[0.30, 0.40, 0.05, 0.25]$?**
  * **A:** In `optimize_weights_on_val()`, the simplex grid search (step $0.05$, minimum weight $0.05$) was executed **strictly on the 89-image Validation Set** (`val_loader`). Neither the Clean Test Set ($90$ chips) nor the Weakly Labeled Set ($4,384$ chips) was touched until final evaluation.
* **Q4: What is the computational cost of the Ensemble, and how would you deploy it in real time?**
  * **A:** Running all 4 specialists takes $106.82\text{M}$ parameters and $612.45\text{ GFLOPs}$ at $512 \times 512$ (which takes milliseconds on a data-center GPU for disaster mapping). For edge/on-board satellite deployment, we propose **Knowledge Distillation**—using our 4-specialist ensemble as a teacher to train a single lightweight student like **UNet++ + SimAM ($26.12\text{M}$ params, $152.53\text{ GFLOPs}$)**.
* **Q5: Why normalize Sentinel-1 per image (min-max) but Sentinel-2 by dividing by $10,000$?**
  * **A:** Sentinel-2 Level-2A surface reflectance values are physically calibrated integers scaled by $10,000$ ($0$ to $1$ reflectance). Sentinel-1 SAR backscatter in decibels ($\text{dB}$) varies across incidence angles and orbits, so per-chip min-max scaling stabilizes neural network activations while preserving local water-vs-land contrast.
