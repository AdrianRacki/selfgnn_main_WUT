# IDAC data cleaning and refitting pipeline

This document describes the end-to-end procedure implemented in
[`clean_data_idac.ipynb`](clean_data_idac.ipynb). The pipeline preserves the
original measurements, adds three complementary anomaly diagnostics, removes
only observations selected by the two model-based diagnostics, refits each
retained ionic-liquid/solute series, and exports a uniform 20-point temperature
grid for downstream modeling.

## 1. Input data and series identity

The input is `../data/raw/idac.csv`. The columns used by the pipeline are:

| Column | Meaning |
| --- | --- |
| `smiles` | Canonical combined cation-anion-solute structure and series key |
| `cation_id`, `anion_id`, `solute_id` | Component identifiers |
| `cation_smiles`, `anion_smiles`, `solute_smiles` | Canonical component structures |
| `reference_id` | Experimental source identifier |
| `T` | Experimental temperature in kelvin |
| `idac` | Infinite-dilution activity coefficient, $\gamma_i^\infty$ |
| `value` | Logarithmic target, $y=\ln\gamma_i^\infty$ |

The notebook copies `T` to `physical_temperature` and treats `value` as already
log-transformed. It does not recompute `value` from `idac` during cleaning.

A series is the complete `smiles` identity, so changing the cation, anion, or
solute creates a different series. Rows are not deduplicated. In particular,
measurements from different references at the same temperature are retained as
independent experimental observations. This preserves conflicting publication
branches for diagnosis instead of silently selecting one source.

## 2. Diagnostic eligibility

The minimum series size is five rows:

$$
n \geq 5.
$$

V1 is attempted for every such series with nonmissing `smiles`, temperature,
and target values. V2 and V3 additionally require at least three distinct
temperatures. Rows and series that do not satisfy these conditions are retained,
but their unavailable scores remain missing and their corresponding flags are
false.

All three methods operate independently within each complete cation-anion-solute
series. Their roles differ:

- **V1** measures disagreement with the global IDAC temperature equation while
  accounting for leverage.
- **V2** detects unusually large local departures from neighboring temperatures.
- **V3** identifies observations outside the dominant equation-shaped branch.

## 3. V1: internally studentized equation residuals

### 3.1 Model

V1 uses the same three-parameter equation later used for refitting:

$$
y(T)=A+\frac{B}{T}+C\ln T.
$$

For numerical stability, the two raw predictors are standardized within each
series. Let

$$
x_{i1}=\frac{1}{T_i}, \qquad x_{i2}=\ln T_i,
$$

and

$$
z_{ik}=\frac{x_{ik}-\mu_k}{\sigma_k},
$$

where $\mu_k$ and $\sigma_k$ are the within-series mean and population standard
deviation (`numpy.std`, hence `ddof=0`) of predictor $k$. The design matrix is

$$
X=
\begin{bmatrix}
1 & z_{11} & z_{12}\\
\vdots & \vdots & \vdots\\
1 & z_{n1} & z_{n2}
\end{bmatrix}.
$$

The coefficients are estimated with a pseudoinverse:

$$
\hat\beta=(X^\mathsf{T}X)^+X^\mathsf{T}y,
$$

and the residuals are

$$
e=y-X\hat\beta.
$$

### 3.2 Leverage correction and flag

The leverage of observation $i$ is the $i$th diagonal element of the hat matrix:

$$
H=X(X^\mathsf{T}X)^+X^\mathsf{T},
\qquad h_{ii}=H_{ii}.
$$

With $p=3$ fitted coefficients, the residual variance is

$$
s^2=\frac{e^\mathsf{T}e}{n-p}.
$$

The internally studentized residual is

$$
r_i=\frac{e_i}{s\sqrt{1-h_{ii}}}.
$$

The denominator is clipped away from zero at machine precision. A row is marked
`V1_tbd` when

$$
|r_i|>2.5.
$$

If a predictor has zero or nonfinite scale, or if the design matrix is rank
deficient, V1 returns missing scores. If the fitted residual variance is zero,
all V1 scores are set to zero.

**Justification.** Raw residuals are not directly comparable across a series
because points near the temperature boundaries may have high leverage.
Studentization scales residuals by both the estimated noise level and leverage,
so the threshold targets observations that are unusually inconsistent with the
global equation rather than merely influential because of their temperature.

## 4. V2: local leave-one-temperature-out jumps

V2 first computes the median target at every distinct temperature:

$$
m_j=\operatorname{median}\{y_i:T_i=T_j\},
$$

with distinct temperatures ordered as $T_1<\cdots<T_M$. For each interior
temperature $T_j$, the expected value is obtained by linearly interpolating
between the immediately adjacent temperature medians:

$$
\hat y_j^{(-j)}
=m_{j-1}
+\frac{T_j-T_{j-1}}{T_{j+1}-T_{j-1}}
\left(m_{j+1}-m_{j-1}\right),
\qquad 1<j<M.
$$

Every original observation at $T_j$ is compared with the same local expectation:

$$
e_i^{\mathrm{local}}=y_i-\hat y_j^{(-j)}.
$$

This is deliberately evaluated on the original rows, not only the temperature
medians, so separate references at the same temperature remain visible.

Let the center of the finite local errors be

$$
	ilde e=\operatorname{median}_i e_i^{\mathrm{local}}.
$$

Two robust scales are calculated:

$$
s_{\mathrm{MAD}}
=1.4826\operatorname{median}_i
\left|e_i^{\mathrm{local}}-\tilde e\right|,
$$

and

$$
s_{\mathrm{adj}}
=\operatorname{median}
\left\{|m_j-m_{j-1}|:|m_j-m_{j-1}|>0\right\}.
$$

The final local scale and score are

$$
s_{\mathrm{local}}=\max(s_{\mathrm{MAD}},s_{\mathrm{adj}}),
\qquad
z_i=\frac{e_i^{\mathrm{local}}-\tilde e}{s_{\mathrm{local}}}.
$$

At least three finite local errors and a positive finite scale are required. A
row is marked `V2_tbd` when

$$
|z_i|>3.5.
$$

The two endpoint temperatures cannot be interpolated from both sides, so their
V2 scores remain missing.

**Justification.** The median limits the influence of repeated or conflicting
references at one temperature. Taking the larger of the MAD scale and the
typical adjacent-temperature change prevents a naturally steep but smooth
series from being over-flagged. V2 is intentionally diagnostic only: a local
jump can represent a genuine secondary publication branch, and local
interpolation alone is not sufficient evidence for automatic deletion.

## 5. V3: dominant-branch RANSAC

V3 uses the standardized predictors $1/T$ and $\ln T$ from V1, but estimates the
equation robustly with RANSAC. Its residual tolerance is derived from the
temperature medians:

$$
	au_{\mathrm{V3}}
=1.5\operatorname{median}
\left\{|m_j-m_{j-1}|:|m_j-m_{j-1}|>0\right\}.
$$

RANSAC is fitted to all original observations in the series, with:

| Parameter | Value |
| --- | ---: |
| Base estimator | Ordinary linear regression |
| Minimum sample size | 3 |
| Maximum trials | 200 |
| Residual threshold | $\tau_{\mathrm{V3}}$ |
| Random seed | 42 |

After RANSAC selects and refits the dominant consensus branch, every original
row receives the normalized residual

$$
q_i=\frac{y_i-\hat y_i^{\mathrm{RANSAC}}}{\tau_{\mathrm{V3}}}.
$$

A row is marked `V3_tbd` when

$$
|q_i|>1.
$$

If all adjacent median changes are zero, no positive tolerance can be formed;
V3 then returns missing scores and no V3 flags.

**Justification.** V1 asks whether a point disagrees with a least-squares fit to
the whole series, while V3 asks whether it disagrees with the strongest
equation-shaped consensus branch. This makes V3 useful when a minority
publication branch would otherwise pull the global least-squares curve toward
it. The fixed seed makes the branch selection reproducible.

## 6. Cleaning decision and preserved audit data

The three diagnostics are added to every original row and written to
`../results/idac_clean.csv`. This file is the audit-level cleaning result: no
input row is deleted from it.

The columns added by the diagnostic stage include:

- `physical_temperature`
- `V1_studentized_residual` and `V1_tbd`
- `V2_local_score`, `V2_local_scale`, and `V2_tbd`
- `V3_score`, `V3_residual_threshold`, and `V3_tbd`

Only V1 and V3 control the retained set used for refitting:

$$
\mathcal R
=\left\{i:\neg\mathrm{V1\_tbd}_i
\land\neg\mathrm{V3\_tbd}_i\right\}.
$$

Equivalently, a row is excluded from fitting if V1 or V3 flags it. `V2_tbd`
does not remove a row. Missing diagnostic scores do not by themselves remove a
row because their flags remain false. However, rows missing `smiles`,
temperature, or `value` are omitted later when fit inputs are formed.

This separation preserves traceability: `idac_clean.csv` records every original
measurement and every review signal, while the fitted dataset records only the
smoothed representation derived from the retained subset.

## 7. Refitting retained measurements

### 7.1 Equal weighting by unique temperature

Within each retained series, targets at the same temperature are collapsed to
their median for fitting only:

$$
	ilde y(T_j)=\operatorname{median}\{y_i:i\in\mathcal R,\ T_i=T_j\}.
$$

The original rows remain unchanged in `idac_clean.csv`. This temporary collapse
prevents a temperature with many publications or repeated measurements from
receiving more weight than a temperature represented by one measurement.

### 7.2 Model selected by available temperatures

Let $M$ be the number of unique retained temperatures.

- If $M=1$, the series is skipped because a temperature trend cannot be fit.
- If $M=2$, the reduced equation is used:

  $$
  y(T)=A+\frac{B}{T}, \qquad C=0.
  $$

- If $M\geq3$, the full equation is used:

  $$
  y(T)=A+\frac{B}{T}+C\ln T.
  $$

Using the reduced model for two temperatures avoids attempting to identify
three coefficients from only two distinct points.

### 7.3 Numerically stable least squares and back-transformation

The fit is solved in standardized predictor coordinates with
`numpy.linalg.lstsq`. For the full equation, suppose

$$
y=\alpha_0+\alpha_1z_1+\alpha_2z_2,
\qquad
z_k=\frac{x_k-\mu_k}{\sigma_k},
$$

where $x_1=1/T$ and $x_2=\ln T$. The stored physical coefficients are recovered
as

$$
A=\alpha_0-\alpha_1\frac{\mu_1}{\sigma_1}
-\alpha_2\frac{\mu_2}{\sigma_2},
$$

$$
B=\frac{\alpha_1}{\sigma_1},
\qquad
C=\frac{\alpha_2}{\sigma_2}.
$$

For the two-temperature model, only $x_1=1/T$ is standardized, giving

$$
A=\alpha_0-\alpha_1\frac{\mu_1}{\sigma_1},
\qquad
B=\frac{\alpha_1}{\sigma_1},
\qquad
C=0.
$$

Standardization improves numerical conditioning because $1/T$ and $\ln T$
have very different magnitudes. Back-transformation keeps the exported
coefficients interpretable in the original equation.

## 8. Uniform 20-point series generation

For each fitted series, 20 temperatures are generated uniformly between its
minimum and maximum retained experimental temperatures, including both
endpoints:

$$
T_k=T_{\min}+\frac{k}{19}(T_{\max}-T_{\min}),
\qquad k=0,\ldots,19.
$$

The fitted log target and activity coefficient are

$$
\hat y_k=A+\frac{B}{T_k}+C\ln T_k,
\qquad
\hat\gamma_{i,k}^{\infty}=\exp(\hat y_k).
$$

The generated rows are written to
`../results/idac_fitted_20_points.csv`. Along with the fitted values, this file
stores the equation type, coefficients, retained-row count, number of unique
experimental temperatures, fitted temperature bounds, and derivative
diagnostics.

The derivative of the full equation is

$$
\frac{dy}{dT}=-\frac{B}{T^2}+\frac{C}{T}
=\frac{-B+CT}{T^2}.
$$

When $C\neq0$, the stationary temperature is

$$
T_*=\frac{B}{C}.
$$

The notebook records derivatives at both fitted interval boundaries and whether
$T_*$ lies strictly inside that interval. These values are diagnostics only.
No derivative-sign or monotonicity filter is applied because increasing,
decreasing, and turning IDAC curves can all be physically admissible.

## 9. Final export

The fitted rows are merged with the first nonmissing metadata record for each
complete `smiles` series:

- cation, anion, and solute identifiers;
- cation, anion, and solute canonical SMILES.

Cation and anion family identifiers are then joined from
`../data/sources/cation.csv` and `../data/sources/anion.csv`.

The final temperature feature is normalized using the global minimum and
maximum `T` in the original input dataset, not the bounds of each individual
series:

$$
T_{\mathrm{norm}}
=\frac{T-T_{\min}^{\mathrm{raw}}}
{T_{\max}^{\mathrm{raw}}-T_{\min}^{\mathrm{raw}}}.
$$

The final columns are:

| Column | Meaning |
| --- | --- |
| `smiles` | Complete cation-anion-solute series identity |
| component IDs and SMILES | Structural metadata |
| `value` | Fitted $\ln\gamma_i^\infty$ |
| `temperature` | Globally normalized fitted temperature |
| `og_temperature` | Fitted temperature in kelvin |
| `og_value` | Fitted $\gamma_i^\infty=\exp(\mathrm{value})$ |
| `cation_family_id`, `anion_family_id` | Component family labels |

Rows are sorted by `smiles` and `og_temperature`, then written to
`../results/idac_final.csv`. The training configuration expects
`data/raw/idac_final.csv`; promoting the reviewed result from `results` to that
location is a separate handoff and is not performed by the notebook.

## 10. Reproducibility constants

| Constant | Value |
| --- | ---: |
| Minimum series size | 5 rows |
| V1 threshold | $2.5$ |
| V2 threshold | $3.5$ |
| V3 tolerance multiplier | $1.5$ |
| V3 maximum RANSAC trials | 200 |
| V3 random seed | 42 |
| Generated points per fitted series | 20 |
| Minimum unique temperatures for fitting | 2 |

## 11. Interpretation and limitations

1. The anomaly labels are deterministic review rules, not uncertainty-calibrated
	statistical guarantees. Their thresholds encode practical robustness choices.
2. No measurement uncertainty is available to weight references. Temperature
	medians provide robust equal-temperature aggregation, but they do not model
	source-specific precision or systematic bias.
3. RANSAC identifies the dominant branch, which need not be the scientifically
	correct branch when a valid minority source disagrees with the majority.
	Preserving all rows and flags in `idac_clean.csv` makes such cases auditable.
4. V2 is retained as a warning rather than a deletion rule because sharp local
	structure and alternate experimental branches can be real.
5. The 20-point outputs are model-generated values, not additional experimental
	measurements. They regularize series length and temperature coverage for
	downstream machine learning.
6. Metadata merging assumes component metadata are consistent within each
	canonical `smiles` series. The notebook selects the first available metadata
	values rather than resolving conflicting identities.
