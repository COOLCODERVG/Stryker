# Stryker: Transformer-based Multi-Label Action Recognition in Soccer Matches

## Abstract
This repository introduces **Stryker**, a temporal Transformer architecture designed for **multi-label action recognition** in broadcast soccer videos. The framework integrates **self-supervised frame-level representations** derived from **DINOv2 (ViT-S/14)** with a **6-layer Transformer encoder** for temporal modeling. By subsampling raw clips from **SoccerNet-v2**, Stryker constructs context-aware spatiotemporal embeddings that jointly capture **intra-action dependencies** and **long-range temporal correlations**. Empirical evaluation demonstrates that Stryker achieves a **micro-averaged F1-score of ~60%**, highlighting the effectiveness of Transformer-based sequence modeling in sports video understanding.

---

## 1. Introduction
Automatic parsing of soccer videos into fine-grained **semantic action categories** (e.g., *goal*, *foul*, *substitution*) is a central challenge in **sports analytics** and **event detection**. Prior approaches leveraging **CNN-RNN hybrids** or **3D convolutions** exhibit limited capacity to model **long-range dependencies** and **multi-label co-occurrences**.  

Transformers, originally developed for NLP, have demonstrated **state-of-the-art performance** in sequential reasoning tasks. We hypothesize that a **temporal Transformer**, when coupled with **self-supervised vision features**, provides a scalable solution for recognizing overlapping and temporally entangled soccer actions.

---

## 2. Dataset
We utilize **SoccerNet-v2**, reformatted into a large-scale collection of labeled video clips:

- **Clips**: 45,675 samples  
- **Clip length**: 60 seconds  
- **Frame rate**: 1 FPS (≈180 frames/clip)  
- **Subsampling**: step size = 3 → **60 frames per clip**  
- **Labels**: 17 action classes, including both frequent (kick-off, throw-in) and rare (penalty, red card) events  

### Dataset Challenges
- **Severe class imbalance**: rare actions (e.g., penalties, substitutions) are underrepresented.  
- **Multi-label nature**: actions co-occur within overlapping temporal windows (e.g., *goal* + *celebration*).  
- **High intra-class variability** due to differing camera angles, lighting, and match contexts.  

---

## 3. Methodology

### 3.1 Frame-Level Representation
- Each frame is resized to **224×224 pixels** and embedded using **DINOv2 (ViT-S/14)** pretrained on ImageNet.  
- DINOv2 outputs high-dimensional descriptors capturing **semantic object-level features** and **contextual cues**.  
- A **linear projection layer** maps embeddings into a **768-dimensional latent space**, aligned with the Transformer encoder’s input requirements.  

### 3.2 Temporal Transformer Encoder
- The projected embeddings are enriched with **sinusoidal positional encodings** to preserve temporal ordering.  
- A **class token** is prepended to aggregate sequence-level information.  
- A **6-layer Transformer encoder** with **12 self-attention heads** and hidden dimension = 768 models long-range dependencies across frames.  
- The encoder captures **inter-frame correlations**, enabling recognition of temporally extended and co-occurring events.  

### 3.3 Multi-Label Classification Head
- The final hidden state of the **class token** undergoes **layer normalization** and is passed through a **linear classification head**.  
- The classifier outputs **17 logits**, each corresponding to an action class.  
- A **sigmoid activation** function produces independent per-class probabilities.  
- Training employs **Binary Cross-Entropy with Logits (BCEWithLogitsLoss)**, suitable for **multi-label prediction** tasks.  

---

## 4. Model Architecture
- **Backbone**: DINOv2 (ViT-S/14) pretrained on ImageNet  
- **Projection Layer**: Linear (to 768-dim Transformer embedding space)  
- **Transformer Encoder**: 6 layers, 12 attention heads, hidden dim = 768, MLP dim = 3072  
- **Classification Head**: Linear → 17 sigmoid outputs  
- **Loss Function**: BCEWithLogitsLoss  

---

## 5. Training Protocol
- **Optimizer**: AdamW  
- **Learning rate**: 1e-4 with linear warmup and scheduling  
- **Batch size**: 64 (distributed across GPUs)  
- **Epochs**: 20  
- **Gradient clipping** applied for stability  
- **Distributed training**: PyTorch DDP (torchrun)  

---

## 6. Evaluation Metrics
Model performance is quantified using **multi-label classification metrics**:  

- **Precision**:  
  TP / (TP + FP) 
  

- **Recall**:  
TP / (TP + FN)  

- **F1-score**: harmonic mean of precision and recall  


We report **micro-averaged F1-score** across all 17 classes, emphasizing balanced evaluation in the presence of **class imbalance**.

---

## 7. Results
- **Micro F1-score**: ~60% on the held-out test set.  
- Model learns **temporal correlations** (e.g., *goal → celebration*, *foul → card*).  
- Training and validation loss curves, along with F1 evolution, are plotted in `figures/loss_f1_plot.png`.  

### Observed Limitations
- **Dataset imbalance** severely degrades rare-class detection.  
- **Overfitting tendencies** observed under limited data regime.  
- Computational constraints restricted experimentation with **deeper architectures** and **alternative backbones**.  

---

## 8. Installation
```bash
git clone https://github.com/COOLCODERVG/Stryker.git
cd stryker
pip install -r requirements.txt