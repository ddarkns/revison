# Deep Learning Project: Complete Viva Preparation Notes

**Project:** Image Segmentation of SAR-Based Images for Estimating Flooded Areas

**Dataset:** Sen1Floods11 ($15$-Channel Co-Registered Sentinel-1 SAR + Sentinel-2 Optical, $512 \times 512$ pixels)

---

## 1. What is U-Net? (The Foundation Architecture)

### Core Idea
**U-Net** (Ronneberger et al., 2015) is a fully convolutional **Encoder–Decoder** network built specifically for pixel-level image segmentation (classifying *every single pixel* as `1 = Flood/Water` or `0 = Non-Water/Land`). It gets its name from its symmetric **U-shaped** architecture.

### How U-Net Works (Step-by-Step)
1. **Encoder (Contracting Path — Left Side of the "U"):**
   * Acts like a standard CNN classifier (in our code, we use a **ResNet-34** backbone).
   * Repeatedly applies convolutions and downsampling (stride-2 / pooling).
   * **What happens as you go deeper ($e_1 \rightarrow e_5$)?**
     * **Spatial resolution shrinks:** $256 \times 256 \rightarrow 128 \times 128 \rightarrow 64 \times 64 \rightarrow 32 \times 32 \rightarrow 16 \times 16$.
     * **Channel depth grows:** $64 \rightarrow 64 \rightarrow 128 \rightarrow 256 \rightarrow 512$.
     * **Trade-off:** Deeper layers understand *"what"* is in the image (semantic context: "this is a flooded river basin"), but lose *"where"* the exact pixel boundaries are.

2. **Bottleneck (Bottom of the "U" — $e_5$):**
   * The deepest layer ($16 \times 16 \times 512$) holding the most compressed, abstract global representation of the entire $5.12\text{ km} \times 5.12\text{ km}$ satellite chip.

3. **Decoder (Expanding Path — Right Side of the "U"):**
   * Repeatedly upsamples ($2\times$ bilinear upsampling) the feature maps back up to $512 \times 512$ to reconstruct the final flood segmentation mask.

4. **Skip Connections (Horizontal Bridges):**
   * Copy high-resolution feature maps directly from the Encoder ($e_i$) and concatenate them with the upsampled Decoder feature maps ($d_i$) at the same resolution.
   * **Why?** They restore fine spatial details (thin rivers, sharp shorelines) that were lost during downsampling.

### The Problem with Standard U-Net (Why We Upgraded to UNet++)
In standard U-Net, a **raw low-level encoder feature map** ($e_1$, which is full of SAR speckle noise and raw edges) is concatenated *directly* with a **high-level semantic decoder feature map** ($d_1$). Because $e_1$ and $d_1$ are at completely different semantic levels, fusing them directly creates a **"semantic gap"** that causes broken rivers and noisy predictions (our Assignment 2 U-Net only scored **$0.4313$ IoU**).

---

## 2. What is UNet++? (Our Baseline Model — Exp 00)

**UNet++** (Zhou et al., 2018) solves U-Net's semantic gap by redesigning the plain horizontal skip connections into **nested, dense convolutional skip pathways**.

### How UNet++ Works
Instead of jumping directly from Encoder node $X^{i,0}$ to Decoder node $X^{i,4}$, UNet++ places **intermediate convolutional blocks** ($X^{i,1}, X^{i,2}, X^{i,3}$) along every skip pathway:

$$
x^{i,j} = \begin{cases} \mathcal{H}(e_i), & j = 0 \\ \mathcal{H}\Big(\big[\, [x^{i,k}]_{k=0}^{j-1},\; \mathcal{U}(x^{i+1, j-1}) \,\big]\Big), & j > 0 \end{cases}
$$

* $\mathcal{H}(\cdot)$: A $3 \times 3$ Convolution + BatchNorm + ReLU block.
* $\mathcal{U}(\cdot)$: $2\times$ upsampling from the deeper layer $i+1$.
* $[\cdot]$: Channel concatenation of **all previous nodes** in the same row ($k = 0 \dots j-1$).

### Why UNet++ is Superior for SAR + Optical Flood Mapping
1. **Bridges the Semantic Gap:** Each intermediate node enriches the encoder features semantically *before* they meet the decoder, so raw SAR speckle is filtered out progressively.
2. **Dense Multi-Scale Feature Reuse:** Every decoder node receives features from *all* preceding resolutions along that row (like DenseNet), preserving both wide flood plains and $1\text{–}2$ pixel wide meandering streams.
3. **Empirical Proof:** Upgrading to Vanilla UNet++ (ResNet-34) jumped our performance from $0.4313$ IoU (U-Net) to **$0.6122$ IoU** in Assignment 3 and **$0.7556$ Clean IoU** in Exp 00.

---

## 3. What Are Attention Mechanisms & Where Are They Added?

### What is an Attention Mechanism?
In a standard CNN, every channel and every spatial pixel is treated with equal static filter weights. An **Attention Mechanism** is a lightweight neural module that dynamically computes **importance weights (between $0$ and $1$)** and multiplies them with the feature map:
* **Channel Attention ("WHAT to look at"):** Learns *which of the 15 channels* are reliable right now. If thick clouds block Sentinel-2 optical bands, channel attention suppresses those corrupted optical channels and amplifies the cloud-penetrating Sentinel-1 SAR channels (VV, VH).
* **Spatial Attention ("WHERE to look"):** Learns *which $(x, y)$ pixels* belong to real water bodies versus isolated salt-and-pepper SAR speckle or mountain radar shadows.

### Exact Insertion Position in Our Code (`EnhancedUNetPP` in `models_exp.py`)

Your professor specifically warned: *"Students are blindly adding attentions and transformers at incorrect positions... Please ensure the modifications are done at the correct positions."* Here is **where** we put ours and **why**:

```text
Input (15 x 512 x 512)
       │
       ▼
┌─────────────────────────────────────────┐
│         ResNet-34 Encoder               │
│  e1 (64)  e2 (64)  e3 (128)  e4 (256)  e5 (512)
└────┬────────┬─────────┬─────────┬─────────┘
     │        │         │         │         │
     ▼        ▼         ▼         ▼         ▼
  [Att 1]  [Att 2]   [Att 3]   [Att 4]   [Att 5]   ◄── STAGE 1: Skip Attention (Exp 01–10)
     │        │         │         │         │
     │        │         │         │         ▼
     │        │         │         │    [Context]   ◄── STAGE 2: Global Context on e5 (Exp 11, 13, 14)
     │        │         │         │    (or FPN on e2..e5 in Exp 12)
     ▼        ▼         ▼         ▼         ▼
┌─────────────────────────────────────────┐
│     UNet++ Nested Dense Decoder         │
└────────────────────┬────────────────────┘
                     ▼
         Segmentation Head (1 x 512 x 512)
```

* **Stage 1 Insertion Point — Encoder Skip Features (`features[1..5]` = $e_1 \dots e_5$):**
  * **Why right here?** This is the exact boundary between the ResNet-34 encoder and the UNet++ nested decoder. Filtering $e_1 \dots e_5$ *before* they enter the nested skip pathways stops cloud noise and SAR speckle from propagating into the decoder's dense concatenations.
  * **Why NOT at the input?** Raw pixels lack semantic context to distinguish dark asphalt roads from water.
  * **Why NOT after the decoder?** By then, noisy and clean features have already been irreversibly mixed.

* **Stage 2 Insertion Point — Bottleneck $e_5$ (`features[-1]`, size $16 \times 16 \times 512$):**
  * **Why right here?** At $16 \times 16$ resolution ($256$ spatial positions), a global module (ASPP, ViT, or 2D-SSM) can connect flood basins separated by bridges or cloud banks across the entire $5.12\text{ km}$ tile at minimal compute cost ($\approx 153\text{ GFLOPs}$).

---

## 4. Detailed Explanation of All 10 Stage-1 Attention Modules (Exp 01–10)

1. **Exp 01 — Squeeze-and-Excitation (SE):**
   * *How it works:* Squeezes each channel into a single number using **Global Average Pooling (GAP)**, passes it through a bottleneck MLP ($C \rightarrow C/16 \rightarrow C$) with ReLU + Sigmoid, and scales each channel.
   * *Role:* Pure channel recalibration (weights SAR vs. Optical bands).
2. **Exp 02 — Efficient Channel Attention (ECA):**
   * *How it works:* Replaces SE's dimensionality-reducing MLP with a fast **1D Convolution** of adaptive kernel size $k$ across neighboring channels.
   * *Role:* Avoids information loss from channel compression; zero parameter overhead ($26.116\text{M}$).
3. **Exp 03 — Convolutional Block Attention Module (CBAM):**
   * *How it works:* Applies **Channel Attention** (using *both* Global Average Pool + Global Max Pool) sequentially followed by **Spatial Attention** (a $7 \times 7$ conv over channel-wise average & max maps).
   * *Role:* Filters *what* sensors to trust first, then *where* the flood pixels are ($0.6123$ Combined IoU, $0.9226$ Precision).
4. **Exp 04 — Concurrent Spatial & Channel SE (scSE):**
   * *How it works:* Runs Channel SE ($cSE$) and a $1 \times 1$ pixel-wise Spatial gate ($sSE$) **in parallel** and adds them: $Y = X \odot cSE(X) + X \odot sSE(X)$.
   * *Role:* Fine-grained pixel-level spatial gating tailored for segmentation.
5. **Exp 05 — Coordinate Attention (CoordAtt) [ENSEMBLE SPECIALIST]:**
   * *How it works:* Standard GAP collapses $(H, W)$ into $1 \times 1$, destroying positional coordinates. CoordAtt splits pooling into **two 1D directional pools**: horizontal $(H \times 1)$ and vertical $(1 \times W)$, encodes them with $1 \times 1$ conv + HardSwish, and generates separate horizontal and vertical attention maps.
   * *Why it excelled:* Rivers and flood channels are long, continuous directional structures. CoordAtt achieved the **highest single-model Combined IoU ($0.6142$) and Combined Dice ($0.7610$)** across all $4,474$ images!
6. **Exp 06 — SimAM (Parameter-Free 3D Attention):**
   * *How it works:* Uses neuroscience energy theory to compute a closed-form 3D importance weight for every neuron $(c, h, w)$ based on how much it stands out from surrounding neurons in the same channel—with **zero learnable parameters**.
   * *Why it excelled:* Achieved the **lowest Area MAE ($0.3234\text{ km}^2$)** and 2nd-best Combined IoU ($0.6131$) with $0$ extra parameters.
7. **Exp 07 — Bottleneck Attention Module (BAM):**
   * *How it works:* Parallel Channel branch + **Dilated $3 \times 3$ ($d=4$) Spatial branch** combined inside a residual gate $X \odot (1 + \sigma(M_c + M_s))$.
   * *Role:* Wider spatial receptive field inside the skip gate.
8. **Exp 08 — Triplet Attention:**
   * *How it works:* Captures cross-dimension interactions across three rotated tensor branches—$(C, H)$, $(C, W)$, and $(H, W)$—using Z-pool (max + avg) and $7 \times 7$ convolutions, then averages all three.
   * *Role:* High Clean Precision ($0.9322$).
9. **Exp 09 — Gated Channel Transformation (GCT) [ENSEMBLE SPECIALIST]:**
   * *How it works:* Instead of Global Average Pooling, it uses **$L_2$-norm channel embeddings**, applies **cross-channel normalization** (forcing channels to compete/cooperate), and modulates via learnable $(\alpha, \gamma, \beta)$ with $1 + \tanh(\cdot)$.
   * *Why it excelled:* Achieved the **highest attention Recall ($0.8334$)** and near-best Area MAE ($0.3282\text{ km}^2$), capturing subtle shallow floodwaters missed by other models (**$40\%$ weight in our Ensemble**).
10. **Exp 10 — Efficient Multi-Scale Attention (EMA) [ENSEMBLE SPECIALIST]:**
    * *How it works:* Splits channels into $g=8$ groups and combines a **$1 \times 1$ directional pooling branch** with a **$3 \times 3$ local spatial branch** via GroupNorm and **cross-spatial Softmax matrix multiplication**.
    * *Why it excelled:* Achieved the **highest Clean Precision ($0.9340$) and Combined Accuracy ($0.9287$)** by aggressively suppressing SAR speckle false positives (**$30\%$ weight in our Ensemble**).

---

## 5. Detailed Explanation of All 4 Stage-2 Global Context Modules (Exp 11–14)

1. **Exp 11 — ASPP (Atrous Spatial Pyramid Pooling) [ENSEMBLE SPECIALIST]:**
   * *How it works:* Places 5 parallel branches on bottleneck $e_5$: a $1 \times 1$ conv, three **dilated (atrous) $3 \times 3$ convolutions** with dilation rates $d = 3, 6, 9$, and image-level Global Average Pooling.
   * *Why it won Stage 2:* Dilated convolutions expand the receptive field to capture narrow streams ($d=1,3$), medium lakes ($d=6$), and wide floodplains ($d=9$) simultaneously without losing resolution. Best Stage-2 Clean IoU (**$0.7542$**) and Val IoU (**$0.8034$**) (**$25\%$ weight in our Ensemble**).
2. **Exp 12 — FPN Neck (Feature Pyramid Network):**
   * *How it works:* Projects $e_2 \dots e_5$ to $128$ channels and passes strong semantic features **top-down** ($e_5 \rightarrow e_4 \rightarrow e_3 \rightarrow e_2$) with $3 \times 3$ smoothing.
   * *Finding:* Scored $0.7393$ Clean IoU—solid, but partially redundant because UNet++ already has dense multi-scale decoder connections.
3. **Exp 13 — Bottleneck Vision Transformer (ViT / MHSA):**
   * *How it works:* Flattens $e_5$ ($16 \times 16 \times 512$) into $N = 256$ spatial tokens, adds **2D sinusoidal positional encodings**, and runs **2 Transformer Encoder layers (8-head Multi-Head Self-Attention)**.
   * *Finding:* Connects any two pixels across the entire chip ($0.9235$ Precision), but Transformers lack convolutional inductive bias and slightly overfit when trained on only $\approx 267$ hand-labeled chips.
4. **Exp 14 — Bottleneck 2D Selective State-Space Model (2D-SSM / Mamba-style):**
   * *How it works:* Splits features into $(u, z)$ streams, applies a $3 \times 3$ depthwise conv, and runs a **4-way bidirectional selective scan** ($\text{Left} \leftrightarrow \text{Right}$ and $\text{Top} \leftrightarrow \text{Bottom}$) using input-dependent decay ($\delta_t$) and gate ($g_t$) recurrences:
     $$h_t = \delta_t \odot h_{t-1} + g_t \odot u_t$$
   * *Finding:* Achieves global receptive field in **linear $O(N)$ complexity** (unlike ViT's quadratic $O(N^2)$) and outperformed ViT on Combined IoU ($0.5950$ vs. $0.5877$).

---

## 6. Loss Functions: Why Binary Focal Loss?

### What Loss Function Did We Use?
In `train_exp.py`, all 15 models are trained using **Binary Focal Loss** ($\alpha = 0.25, \gamma = 2.5$) applied directly to raw model logits $\hat{y}$:

$$
\text{BCE}(\hat{y}, y) = -\big[y \log(\sigma(\hat{y})) + (1 - y)\log(1 - \sigma(\hat{y}))\big]
$$

$$
p_t = e^{-\text{BCE}} = \begin{cases} \sigma(\hat{y}), & y = 1 \\ 1 - \sigma(\hat{y}), & y = 0 \end{cases}
$$

$$
\mathcal{L}_{\text{Focal}} = \alpha (1 - p_t)^{\gamma} \cdot \text{BCE}(\hat{y}, y)
$$

### Why NOT Standard Binary Cross-Entropy (BCE) or Plain Dice Loss?
1. **Severe Class Imbalance:** In satellite imagery, $\sim 90\%$ of pixels are dry land ($y=0$) and only $\sim 10\%$ are floodwater ($y=1$).
2. **How Focal Loss Solves It:**
   * If a pixel is an **easy dry-land pixel** where the model is already $99\%$ confident ($p_t = 0.99$), then $(1 - 0.99)^{2.5} = 0.00001$. Its loss is shrunk by **$100,000\times$**!
   * If a pixel is a **hard flood boundary or thin river pixel** where the model is uncertain ($p_t = 0.50$), $(1 - 0.50)^{2.5} = 0.177$. The gradient stays strong, forcing the network to focus its learning on hard flood edges and ambiguous SAR speckle regions.
3. **Numerical Stability (`binary_cross_entropy_with_logits`):** Computing Focal Loss directly from raw logits inside PyTorch AMP (`float16`) avoids $\log(0)$ numerical underflow.

---

## 7. Evaluation Metrics: Dice Score, IoU, Accuracy & Area MAE

Because flood pixels are a minority class, standard **Pixel Accuracy** ($\frac{TP + TN}{TP + TN + FP + FN}$) is misleading (predicting "no flood anywhere" still gives $\sim 90\%$ accuracy). Instead, we evaluate segmentation overlap using **IoU** and **Dice Score**:

### 1. Intersection over Union (IoU / Jaccard Index)
Measures the overlap between the Predicted Flood Mask ($P$) and Ground Truth Mask ($G$) divided by their total union:

$$
\text{IoU} = \frac{|P \cap G|}{|P \cup G|} = \frac{TP}{TP + FP + FN}
$$

* **Strict Penalty:** Both False Positives (SAR speckle predicted as water) and False Negatives (missed floodwater) directly increase the denominator and lower IoU. It is the gold-standard benchmark metric in remote sensing.

### 2. Dice Score (F1-Score)
Measures the harmonic mean of Precision and Recall, giving $2\times$ weight to True Positives:

$$
\text{Dice} = \frac{2|P \cap G|}{|P| + |G|} = \frac{2TP}{2TP + FP + FN} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
$$

* **Why report both IoU and Dice?**
  * $\text{Dice}$ is mathematically related to $\text{IoU}$ via $\text{Dice} = \frac{2\,\text{IoU}}{1 + \text{IoU}}$ (so $\text{Dice} \ge \text{IoU}$ always).
  * **IoU** penalizes worst-case single-image errors much more harshly, while **Dice** reflects average boundary overlap (especially important for thin river networks). Reporting both is standard practice across all segmentation papers.

### 3. Flooded Surface Area MAE ($\text{km}^2$)
At Sentinel's $10\text{m}$ spatial resolution, every pixel equals $10\text{m} \times 10\text{m} = 100\text{ m}^2 = 10^{-4}\text{ km}^2$. We compute the physical error in estimated flooded area per tile:

$$
\text{Area MAE} = \frac{1}{M} \sum_{m=1}^{M} \big|\hat{A}_m - A_m\big| \times 10^{-4}\;[\text{km}^2]
$$

* **Why?** Disaster management agencies care about **how many square kilometers are flooded** for relief allocation, not just abstract pixel ratios.

---

## 8. How Our Ensemble Works: Sigmoid vs. Softmax & Weighted Probability Fusion

### Crucial Viva Point: Sigmoid vs. Softmax!
* **Why do our models use `Sigmoid` ($\sigma(z) = \frac{1}{1 + e^{-z}}$) instead of `Softmax`?**
  * Our task is **binary semantic segmentation** (`classes = 1`: Flood Water vs. Background), so each model outputs a single logit map $f_m(x) \in \mathbb{R}^{1 \times 512 \times 512}$.
  * Applying **Sigmoid** converts each pixel's logit into an independent flood probability $P_m(x) = \sigma(f_m(x)) \in [0, 1]$ (if you applied Softmax across a 1-channel tensor, every pixel would trivially equal $1.0$!).
* **Where DOES Softmax appear in our project?**
  1. **Inside EMA Attention (`EMABlock` in `models_exp.py`):** Uses `F.softmax(..., dim=-1)` across global channel descriptors to compute cross-spatial attention weights between the $1 \times 1$ and $3 \times 3$ branches.
  2. **Inside Bottleneck ViT (`Exp 13`):** Multi-Head Self-Attention computes $\text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$ across the $256$ spatial tokens.
  3. **Simplex Weight Constraint in our Ensemble:** Our ensemble weights $w = [w_1, w_2, w_3, w_4]$ lie on the probability simplex ($w_m \ge 0.05$, $\sum_{m=1}^4 w_m = 1.0$), just like a Softmax distribution!

### How Our Weighted Metric-Diverse Specialist Ensemble Fuses Predictions (`ensemble_exp.py`)

1. **Selecting 4 Complementary Specialists (Not Random Models):**
   * **Exp 10 (`UNet++ + EMA`):** Highest Clean Precision ($0.9340$) & Combined Accuracy ($0.9287$) $\rightarrow$ *Eliminates SAR speckle false alarms.*
   * **Exp 09 (`UNet++ + GCT`):** Highest attention Recall ($0.8334$) & $0.3282\text{ km}^2$ Area MAE $\rightarrow$ *Recovers shallow/missed floodwater.*
   * **Exp 05 (`UNet++ + CoordAtt`):** Highest single-model Combined IoU ($0.6142$) $\rightarrow$ *Connects narrow meandering rivers.*
   * **Exp 11 (`UNet++ + ASPP`):** Highest Stage-2 Clean IoU ($0.7542$) $\rightarrow$ *Captures multi-scale flood basins.*

2. **Soft Probability Voting (Logit $\rightarrow$ Sigmoid $\rightarrow$ Weighted Average):**
   For every pixel $(h, w)$, we average the calibrated Sigmoid probabilities (rather than hard binary $0/1$ masks, which lose confidence information):
   

   $$
   P_{\text{ens}}(x) = \sum_{m=1}^{4} w_m \, \sigma\big(f_m(x)\big), \qquad \hat{y}_{\text{ens}}(x) = \mathbb{I}\big(P_{\text{ens}}(x) > 0.5\big)
   $$

3. **Leak-Free Weight Optimization (`optimize_weights_on_val`):**
   * We ran an exhaustive **Simplex Grid Search** (step size $0.05$, minimum weight $0.05$ so every specialist contributes) **strictly on the 89-image Validation Set** (`val_loader`).
   * **Resulting Optimal Weights:**
     $$w = [0.30\text{ (EMA)},\; 0.40\text{ (GCT)},\; 0.05\text{ (CoordAtt)},\; 0.25\text{ (ASPP)}]$$
   * **Validation IoU:** Improved from $0.8104$ (equal weights) to **$0.8115$**.
   * **Final Unseen Test Performance:** Achieved **$0.7536$ Clean IoU**, **$0.8595$ Clean Dice**, **$0.9776$ Clean Accuracy**, **$0.3465\text{ km}^2$ Area MAE**, and the **#1 Combined IoU ($0.6156$) & Combined Dice ($0.7620$)** across all $4,474$ test + weakly-labeled images.
