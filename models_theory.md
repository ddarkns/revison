All **15 variations** build on your best Assignment 3 baseline—**`Exp 00: Vanilla UNet++ (ResNet-34)`** (`0.6122` IoU, `0.7594` Dice, `26.12M` params)—where standard dense skip connections treat all 15 satellite bands equally and rely purely on local $3\times3$ convolutions.

---

## Stage 1: The 10 Attention Variations (`Exp 01` – `Exp 10`)

Every attention block is inserted at the exact same location—refining all five encoder feature maps (`e1` through `e5`) before they enter UNet++'s nested skip pathways. This creates a fair, controlled 10-way benchmark answering **which feature-recalibration mechanism best handles 15-channel SAR + Optical flood imagery**.

### Exp 01 — UNet++ + SE (Squeeze-and-Excitation, CVPR 2018)
* **What it does:** Compresses each feature map into a single average value per channel (**Squeeze** via Global Average Pooling), passes that vector through a two-layer bottleneck MLP with sigmoid activation (**Excitation**), and multiplies each channel by its learned importance score $s \in (0, 1)$.
* **Why we used it:** Your input stacks 2 Sentinel-1 SAR bands and 13 Sentinel-2 optical bands. When thick clouds block optical bands, Vanilla UNet++ still processes them at full weight; SE dynamically turns down corrupted optical feature channels and boosts radar channels on a per-chip basis.
* **Analysis:** Very low FLOP cost and strong baseline for sensor weighting, but it has two structural blind spots: (1) global averaging erases *where* the flood is spatially, and (2) compressing channels through a $C/16$ bottleneck can lose fine inter-band relationships. Expect cleaner Precision on cloudy tiles, but limited help on thin rivers.

### Exp 02 — UNet++ + ECA (Efficient Channel Attention, CVPR 2020)
* **What it does:** Keeps SE's global average pooling, but replaces the two-layer dimensionality-reduction MLP with a single fast **1D convolution** of adaptive kernel size $k$ across neighboring channels, followed by a sigmoid gate.
* **Why we used it:** In multispectral remote sensing, water signatures depend on direct relationships across spectral bands (e.g., Green vs. NIR/SWIR water indices) without lossy compression. ECA tests whether preserving full channel dimensionality beats SE's bottleneck.
* **Analysis:** Adds virtually **zero extra parameters** (just a few scalars per encoder stage) compared to SE. In your report, compare `Exp 02` directly against `Exp 01`: if ECA beats SE, it proves that dimensionality reduction hurts 15-band cross-sensor fusion while saving compute.

### Exp 03 — UNet++ + CBAM (Convolutional Block Attention Module, ECCV 2018)
* **What it does:** Applies **two sequential stages**: first a Channel Attention block using *both* Average Pooling and Max Pooling (capturing both mean background and peak activations), then a Spatial Attention block that pools across channels and runs a $7\times7$ convolution to produce a 2D pixel-importance mask.
* **Why we used it:** Directly motivated by your Literature Review Paper [16] (`DualEff-CBAMNet`). Flood segmentation needs both *"which sensor bands to trust"* (channel) and *"which pixels are genuine water vs. SAR speckle noise"* (spatial). Max pooling specifically helps isolate sharp radar contrast at water boundaries.
* **Analysis:** Strong all-rounder because sequential filtering first cleans sensor noise, then focuses spatially on water bodies. Its weakness is that a $7\times7$ spatial kernel is still local—it cannot link a river broken by a wide cloud patch—and sequential pooling can slightly over-suppress faint, fragmented flood pools if recall drops.

### Exp 04 — UNet++ + scSE (Concurrent Spatial & Channel SE, MICCAI 2018)
* **What it does:** Runs Channel SE (`cSE`) and Spatial SE (`sSE`, a $1\times1$ convolution producing a per-pixel gate) **in parallel** on the same input feature map, then sums both recalibrated outputs: $Y = X \cdot \text{cSE}(X) + X \cdot \text{sSE}(X)$.
* **Why we used it:** Originally invented for fine-grained medical segmentation, scSE uses a $1\times1$ pixel-level spatial gate rather than CBAM's $7\times7$ smoothing kernel. We test it to see if pixel-sharp concurrent gating preserves tiny scattered flood pockets and narrow drainage ditches better than sequential smoothing.
* **Analysis:** Adds minimal compute and generally boosts **Recall** on small fragmented water patches (directly addressing your Assignment 3 baseline's 56.8M false-negative water pixels). However, because its $1\times1$ spatial gate has no neighborhood context, it can occasionally let isolated dark SAR speckle dots pass through as false positives.

### Exp 05 — UNet++ + CoordAtt (Coordinate Attention, CVPR 2021)
* **What it does:** Instead of collapsing an entire 2D feature map to one scalar (like SE/ECA), it factorizes global pooling into **two 1D directional pools**—one averaging along rows (`H × 1`) and one along columns (`1 × W`)—encodes them jointly, and applies separate horizontal and vertical attention masks.
* **Why we used it:** Rivers, canals, embankments, and flood channels are **long, thin, directional structures**. Standard global pooling destroys their geometry; CoordAtt embeds exact $(x, y)$ positional coordinates directly into channel attention so the network tracks continuous meandering rivers without breaking them.
* **Analysis:** One of the strongest candidates for flood segmentation at very low parameter/FLOP cost. Look specifically at your Assignment 3 meandering-river failure case: CoordAtt should visibly reduce broken river segments and improve both Recall and Dice with $<1\%$ GFLOP overhead.

### Exp 06 — UNet++ + SimAM (Simple Parameter-Free Attention Module, ICML 2021)
* **What it does:** Inspired by visual neuroscience (spatial suppression), it computes a closed-form 3D energy weight for every single neuron $(c, h, w)$ based on how much that pixel deviates from the channel's mean and variance: $e_t^{-1} = \frac{(t - \mu)^2}{4(\sigma^2 + \lambda)} + 0.5$, scaled via sigmoid—using **strictly zero learnable parameters**.
* **Why we used it:** Serves as a crucial **zero-overhead control experiment** in your Pareto efficiency analysis. Smooth open floodwater produces distinctly uniform, low-backscatter regions in SAR compared to rough surrounding terrain; SimAM tests whether pure statistical outlier/contrast highlighting improves segmentation without adding a single weight or risking overfitting on 267 training chips.
* **Analysis:** Impossible to overfit because it adds **0 parameters** and negligible FLOPs. Even a modest +0.5% to +1.0% IoU gain places SimAM on the Pareto frontier. Its limitation is rigidity—because there are no learned weights, it cannot learn sensor-specific rules (like ignoring cloudy optical channels).

### Exp 07 — UNet++ + BAM (Bottleneck Attention Module, BMVC 2018)
* **What it does:** Combines a Channel Attention branch and a **Dilated Spatial Attention branch** ($3\times3$ conv with dilation $d=4$) in parallel, sums them via broadcasting, applies sigmoid, and wraps everything in a residual connection: $Y = X \cdot (1 + \sigma(M_c + M_s))$.
* **Why we used it:** Mountain shadows and dark asphalt roads mimic floodwater locally in SAR imagery. Unlike CBAM's dense $7\times7$ kernel or scSE's $1\times1$ gate, BAM's dilated spatial branch inspects a wider surrounding neighborhood to tell whether a dark region sits inside a coherent floodplain or is just an isolated shadow.
* **Analysis:** The residual `(1 + att)` formulation makes optimization very stable and prevents vanishing gradients in deeper encoder stages. Slightly heavier than SE/ECA/CoordAtt due to its dilated conv branch, so check whether its Precision gain (fewer terrain-shadow false positives) justifies the extra parameters.

### Exp 08 — UNet++ + Triplet Attention (WACV 2021)
* **What it does:** Uses **three parallel lightweight branches** that rotate (permute) the tensor `(C, H, W)` to compute cross-dimension attention across `(C, H)`, `(C, W)`, and `(H, W)` using simple pooling + $7\times7$ convolutions, then averages all three branches.
* **Why we used it:** Traditional attentions (SE, CBAM) treat channels and spatial coordinates as independent steps. In multi-sensor fusion, *which* channel matters depends directly on *where* you are in the image (e.g., SAR matters under a cloud on the left side of a chip, while Optical NIR/SWIR shines on the clear right side). Triplet Attention directly couples channels with spatial axes without heavy matrix multiplications.
* **Analysis:** Extremely parameter-efficient (almost as cheap as ECA) while capturing richer cross-sensor spatial interactions. Watch its wall-clock runtime slightly closely because tensor permutations add minor memory-bandwidth overhead, though FLOPs stay minimal.

### Exp 09 — UNet++ + GCT (Gated Channel Transformation, CVPR 2020)
* **What it does:** Replaces global average pooling with **L2-norm channel embedding**, applies cross-channel normalization to enforce competition/cooperation between channels, and modulates features via a learnable `1 + tanh(...)` gate with just 3 tiny per-channel vectors ($\alpha, \gamma, \beta$).
* **Why we used it:** Directly bridges your Literature Review Paper [8] (`MFGF-UNet`, which used GCT on Sen1Floods11 S1+S2 data) into your own UNet++ pipeline. SAR backscatter and optical reflectance have very different statistical distributions and scales; GCT's L2 normalization explicitly balances competing sensor feature magnitudes.
* **Analysis:** Ultra-lightweight (only $3C$ parameters per stage) and stabilizes training when fusing heterogeneous modalities. Because it operates purely across channels with no spatial branch, compare it directly against `SE` and `ECA` to see which pure channel-gating strategy wins for S1+S2 fusion.

### Exp 10 — UNet++ + EMA (Efficient Multi-Scale Attention, ICASSP 2023)
* **What it does:** Reshapes part of the channel dimension into the batch dimension (grouped processing to avoid dimensionality reduction), runs parallel **$1\times1$ directional-pooling branches** (like CoordAtt) alongside a **$3\times3$ local convolution branch**, and fuses them via **cross-spatial matrix multiplication** to capture both short- and long-range spatial dependencies.
* **Why we used it:** Flood boundaries are fractal and multi-scale—jagged shorelines sit next to broad homogeneous lakes. EMA is a modern attention upgrade over CBAM/CoordAtt designed to capture multi-scale spatial texture and directional structure simultaneously without shrinking channels.
* **Analysis:** Expressive modern attention with strong multi-scale discrimination. Because it performs grouped cross-spatial dot products at high-resolution encoder stages (`e1`, `e2`), monitor its GFLOPs and VRAM relative to `CoordAtt` and `CBAM`—if its Clean IoU lead is large, it is a top contender for Stage 3.

---

## Stage 2: The 4 Global Context & Multi-Scale Variations (`Exp 11` – `Exp 14`)

Even with encoder attention, ResNet-34 + UNet++ remains bounded by local convolutional receptive fields. Stage 2 benchmarks **four distinct macro-architectural paradigms** from your professor's prompt (Dilated Pyramids, FPN, Transformers, and State-Space Models) applied cleanly at the bottleneck/neck so you can compare global context mechanisms head-to-head.

### Exp 11 — UNet++ + ASPP Bottleneck (Atrous Spatial Pyramid Pooling)
* **What it does:** Wraps the deepest encoder feature map (`e5`, $16\times16$) in five parallel branches—a $1\times1$ conv, three dilated $3\times3$ convolutions with dilation rates $d \in \{3, 6, 9\}$, and a global average pooling branch—concatenates them, projects back to 512 channels, and adds a residual skip.
* **Why we used it:** In Assignment 3, **DeepLabV3+** beat UNet++ on **Recall** (`0.7182` vs `0.7053`) specifically because its ASPP module captures multi-scale spatial context at once. Adding ASPP to UNet++ tests whether we can import DeepLabV3+'s recall advantage while keeping UNet++'s superior boundary precision.
* **Analysis:** Purely convolutional, fast to converge on small datasets (~267 chips), and strong at capturing both small isolated flood pools (rate 1/3) and wide inundated plains (rate 6/9 + global pool). Its main weakness is fixed-grid sampling ("gridding artifacts") compared to dynamic content-aware attention in ViT or SSM.

### Exp 12 — UNet++ + FPN Neck (Feature Pyramid Network)
* **What it does:** Inserts a top-down lateral pyramid across `e2`–`e5`: each encoder level is projected to a shared 128-channel space, deep semantic features (`e5`) are progressively upsampled and added into shallower levels (`e4 → e3 → e2`), smoothed with $3\times3$ convs, and residually injected back before UNet++'s decoder.
* **Why we used it:** UNet++ already has dense skip connections, but shallow encoder features (`e2`, `e3`) carry raw SAR speckle and lack global semantic awareness. Pre-fusing them with a top-down FPN neck injects *"this entire region is a floodplain"* semantics into high-resolution maps *before* decoding.
* **Analysis:** Directly targets **dry-island hallucinations and scattered background speckle** while preserving crisp edges. Check whether it reduces False Positives (higher Precision) and improves flooded surface area accuracy ($\text{km}^2$), keeping in mind that UNet++'s nested decoder already does partial multi-scale aggregation—so gains here measure the value of explicit pre-decoder top-down alignment.

### Exp 13 — UNet++ + Bottleneck ViT (Vision Transformer / Multi-Head Self-Attention)
* **What it does:** Projects the $16\times16$ bottleneck (`e5`) into $256$ spatial tokens ($d=256$), adds resolution-agnostic 2D sinusoidal positional encodings, runs **2 Transformer Encoder layers** (8-head global self-attention + GELU FFN), and projects back residually.
* **Why we used it:** Every single spatial patch in the $512\times512$ satellite tile directly attends to every other patch in one step. When a large cloud bank or bridge splits a flooded river in half, global self-attention links the two visible water segments across the entire chip—something local CNNs cannot do.
* **Analysis:** True global receptive field with manageable compute because it runs on only 256 tokens at the bottleneck (avoiding full-image quadratic blowup). The key empirical question on Sen1Floods11 is **data efficiency**: Transformers have weak spatial inductive bias and can overfit slightly on 267 hand-labeled chips unless regularized well—watch its Train vs. Val loss gap carefully against `ASPP` and `2D-SSM`.

### Exp 14 — UNet++ + Bottleneck 2D-SSM (Mamba-Style Selective State-Space Model)
* **What it does:** Applies a pure-PyTorch **4-way bidirectional selective state-space scan** across the bottleneck: a local $3\times3$ depthwise conv extracts local cues, followed by bidirectional horizontal recurrence (Left $\leftrightarrow$ Right across every row) and bidirectional vertical recurrence (Top $\leftrightarrow$ Bottom across every column) with input-dependent selective decay and gating, modulated by a SiLU gate.
* **Why we used it:** Directly aligned with cutting-edge 2026 flood segmentation literature—specifically **FM-Mamba** (*Scientific Reports*, June 2026) and **FloodSeg** (*IJGI*, June 2026), which show Mamba-style state-space models capture global watershed connectivity with **linear $O(N)$ complexity**. Because water flows continuously across terrain, sweeping a selective state along rows and columns acts like a natural hydrological continuity tracker while retaining stronger 2D spatial locality than a flat ViT.
* **Analysis:** Bridges the gap between CNNs and Transformers: full global receptive field across the entire tile, stronger 2D structural bias than ViT (often generalizing better on small datasets like Sen1Floods11's 267 chips), and linear scaling. Compare `Exp 14` head-to-head against `Exp 13 (ViT)` and `Exp 11 (ASPP)` on Clean IoU, Recall, and GFLOPs.

---

## Stage 3: Final Proposed Hybrid (`Exp 15`)

### Exp 15 — Proposed Hybrid (`UNet++ + Stage-1 Winner + Stage-2 Winner`)
* **What it does:** Combines the **best encoder-skip attention** from `Exp 01–10` (operating at full multi-scale spatial resolutions `e1`–`e5`) with the **best global context module** from `Exp 11–14` (operating at the deep semantic bottleneck/neck).
* **Why we used it:** The two modules solve **complementary, non-overlapping problems**:
  1. The **Stage-1 Attention** cleans local multi-sensor noise, suppresses SAR speckle, and sharpens fine river/shoreline boundaries across skip connections.
  2. The **Stage-2 Global Module** models long-range floodplain coherence across the entire $5.12\text{ km} \times 5.12\text{ km}$ tile to resolve clouds, shadows, and disconnected basins.
* **Analysis (The 30-Mark Proof):** In your final ablation table, show the 4-row progression (`Baseline UNet++` $\to$ `+ Stage-1 Winner` $\to$ `+ Stage-2 Winner` $\to$ `Proposed Hybrid`). If `Exp 15` outperforms both individual upgrades on Clean IoU, Dice, and Flooded Area MAE ($\text{km}^2$), you have rigorous empirical proof of **positive component synergy**—directly fulfilling every line of your professor's grading rubric.

---

## Quick Viva Cheat-Sheet: Comparing All 15 Variations

| Group | Models | What Axis They Operate On | Compute Overhead | Primary Error Mode Targeted |
| :--- | :--- | :--- | :---: | :--- |
| **Pure Channel Attention** | `SE`, `ECA`, `GCT` | Channels ($C$) only | Ultra-Low | Cloudy Sentinel-2 bands & S1/S2 scale mismatch |
| **Channel + Spatial** | `CBAM`, `scSE`, `BAM` | Channels ($C$) + Local Space ($H \times W$) | Low | SAR speckle noise & terrain shadows |
| **Directional / Cross-Dim** | `CoordAtt`, `Triplet`, `EMA` | Coupled $(C, H)$ & $(C, W)$ + Multi-Scale | Low–Med | Broken meandering rivers & jagged shorelines |
| **Parameter-Free Energy** | `SimAM` | 3D Neuron Contrast ($C, H, W$) | **0 Params** | Efficiency frontier / zero-overfit speckle suppression |
| **Multi-Scale CNN** | `ASPP`, `FPN` | Dilated / Top-Down Multi-Scale | Medium | Small flood pools vs. wide basins & dry islands |
| **Global Sequence Models** | `Bottleneck ViT`, `2D-SSM` | Full-Image Global ($O(N^2)$ vs. $O(N)$) | Med–High | Cloud-split rivers & global watershed continuity |
| **Proposed Hybrid** | `Exp 15` | Local Skips + Global Bottleneck | Balanced | Joint precision, recall & $\text{km}^2$ area accuracy |
