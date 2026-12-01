# Regression-2: Core Concepts & Study Summary

A concise reference covering model fit metrics, error evaluation, and regularization techniques in linear regression.

---

## 1. Goodness-of-Fit Metrics ($R^2$ vs. Adjusted $R^2$)

* **$R^2$ (Coefficient of Determination):** Measures the proportion of variance in the target variable ($y$) explained by the model.
  $$R^2 = 1 - \frac{SSR}{SST} = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$
  * *Limitation:* Always increases (or stays flat) when new predictors are added—even if they are pure noise—making it unreliable for comparing models with different feature counts.

* **Adjusted $R^2$ ($\bar{R}^2$):** Modifies $R^2$ by penalizing the number of predictors ($p$) relative to sample size ($n$).
  $$\bar{R}^2 = 1 - \left[ \frac{(1 - R^2)(n - 1)}{n - p - 1} \right]$$
  * *Key Takeaway:* Increases only when a new feature improves the model more than expected by chance. **Use Adjusted $R^2$** during feature selection or when comparing models with different numbers of predictors.

---

## 2. Regression Error Metrics (MAE, MSE, RMSE)

All three quantify prediction error ($y_i - \hat{y}_i$), where **lower is better**:

| Metric | Formula | Units | Outlier Sensitivity | Best Used When... |
| :--- | :--- | :--- | :--- | :--- |
| **MAE** | $\frac{1}{n}\sum \vert y_i - \hat{y}_i \vert$ | Same as $y$ | **Low** (linear penalty) | Outliers exist and all errors should be weighted equally. |
| **MSE** | $\frac{1}{n}\sum (y_i - \hat{y}_i)^2$ | Squared $y$ | **High** (squared penalty) | Optimizing models (smooth gradient) or heavily penalizing big errors. |
| **RMSE** | $\sqrt{\text{MSE}}$ | Same as $y$ | **High** (squared before root) | Large errors are costly, but you want error in interpretable target units. |

* **Rule of Thumb for Model Comparison:** Never compare **RMSE** of one model directly against **MAE** of another—always evaluate candidate models on the **exact same validation metric** aligned with business cost. Note that $\text{RMSE} \ge \text{MAE}$ always holds.

---

## 3. Regularization: Preventing Overfitting (Ridge vs. Lasso)

Regularization adds a penalty ($\lambda$ or $\alpha$) on coefficient sizes to the loss function, trading a slight increase in bias for much lower variance on unseen data.

* **Ridge Regression ($L_2$ Penalty):** $\text{Loss} = \text{MSE} + \lambda \sum \beta_j^2$
  * Shrinks all coefficients smoothly toward zero without eliminating them (keeps a **dense** model).
  * Handles multicollinearity well by distributing weights across correlated features.

* **Lasso Regression ($L_1$ Penalty):** $\text{Loss} = \text{MSE} + \lambda \sum \vert \beta_j \vert$
  * Can force unimportant coefficients to **exact zero**, performing automatic **feature selection** (creates a **sparse** model).
  * Best when only a subset of features truly drives the target; can be unstable when features are strongly correlated.

### Key Caveats of Regularized Linear Models
1. **Feature Scaling is Mandatory:** Standardization (mean $0$, variance $1$) is required before applying penalties so features on different scales are penalized fairly.
2. **Hyperparameter Tuning:** $\lambda$ must be tuned via cross-validation (too small $\rightarrow$ overfitting; too large $\rightarrow$ underfitting).
3. **Linearity Assumption:** Still limited to linear relationships unless non-linear features are engineered.