# 🏈 NFL Big Data Bowl 2026  
### **Hybrid Physics Model + Dual Transformers + Global Fusion Network**

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3-red?logo=pytorch)
![Kaggle](https://img.shields.io/badge/Kaggle-Competition-blue?logo=kaggle)

This repository contains a full end-to-end solution for the **NFL Big Data Bowl 2026 (Kaggle Official Competition)**. 
Link: https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction
 
The model implements a **hybrid architecture** that blends:

- ✔ **Physics-based player motion priors**
- ✔ **Two specialized Residual Set Transformers**  
  - one for *offense*  
  - one for *defense*
- ✔ **A Global Fusion Transformer**  
  that learns optimal weights between:
  - physics prior  
  - offensive residuals  
  - defensive residuals  

The result is a model capable of generating **stable**, **role-aware**, and **highly accurate** motion trajectories for all NFL players.

---

# 📌 Key Highlights

### 🔬 **1. Physics-Based Prior**
Each player is rolled forward using:
- role-dependent max speed
- acceleration boost
- directional damping
- player-ball geometry

This produces a robust initial trajectory `(x_phys, y_phys)` used as a strong baseline.

---

### 🤖 **2. Dual Transformers (OFFENSE + DEFENSE)**

Both networks share the same architecture:

- Set Transformer for unordered player tokens  
- Positional Encoding for time expansion  
- Cross-player context encoding (ball + players)  
- Output: **residuals** Δx, Δy per player, per frame  

Specialization:
- **OFF Transformer** → trained with focus on the **Targeted Receiver**
- **DEF Transformer** → trained with focus on **Coverage Defenders**

---

### 🧠 **3. Global Fusion Network**

A lightweight Transformer encoder that learns **mixture weights** for:
[physics , offense_residual , defense_residual]

Softmax ensures:
- stable mixing  
- entropy regularization to avoid mode collapse  

Final output:
xy_pred = physics_xy + fused_residual

---

### 📊 **4. Evaluation Metrics**
The repository includes competition-ready evaluation:

- 🧮 **RMSE** between true and predicted frames  
- 🧭 **Trajectory IoU** using a 1-yard discretized field grid  
- 📈 Visualizations of predicted vs. true trajectories  

---

# 📂 Repository Structure
nfl-big-data-bowl-2026-hybrid-transformers
│
├── src/
│   └── nfl_hybrid_model.py          # Full training + evaluation + submission
│
├── notebooks/
│   └── nfl_big_data_bowl_2026_hybrid.ipynb   # Optional Kaggle notebook
│
├── data/                            # Local competition data (ignored by git)
├── figures/                         # Visualizations, generated plots
│
├── requirements.txt
├── .gitignore
└── README.md
