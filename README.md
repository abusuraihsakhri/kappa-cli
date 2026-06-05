# 🤝 kappa-cli

**Inter-rater Agreement Calculator** — Cohen's kappa (unweighted & weighted) and Fleiss' kappa from a CSV in one command. With 95% bootstrap CI, plain-English interpretation, and a Landis-Koch scale bar. No API key. No R. No SPSS.

---

## Features

- ✅ **Cohen's unweighted kappa** — categorical ratings, 2 raters
- ✅ **Cohen's weighted kappa** — ordinal ratings, linear or quadratic weights
- ✅ **Fleiss' kappa** — >2 raters, categorical ratings
- ✅ **95% bootstrap confidence interval** for all kappas
- ✅ **z-statistic and p-value** testing κ > 0
- ✅ **Confusion matrix** printed for two-rater analyses
- ✅ **Per-category κ** for Fleiss analyses
- ✅ **Landis-Koch interpretation** (Poor → Slight → Fair → Moderate → Substantial → Almost perfect)
- ✅ ASCII scale bar showing position on the agreement scale
- ✅ Output formats: terminal | markdown | JSON
- ✅ Zero API key required

---

## Installation

```bash
pip install kappa-cli
```

Or from source:

```bash
git clone https://github.com/abusuraih/kappa-cli
cd kappa-cli
pip install -e .
```

**Requires Python 3.10+**

---

## Usage

### Two raters — unweighted (categorical data)

```bash
kappa two-raters examples/pathology_two_raters.csv
```

### Two raters — weighted (ordinal grades)

```bash
kappa two-raters examples/grading_ordinal.csv --weights linear
kappa two-raters examples/grading_ordinal.csv --weights quadratic
```

### Named columns

```bash
kappa two-raters data.csv --col1 "Pathologist_A" --col2 "Pathologist_B"
```

### Fleiss' kappa (3+ raters)

```bash
kappa fleiss examples/fleiss_three_raters.csv
```

### Markdown output (for reports)

```bash
kappa two-raters data.csv --output markdown
```

### JSON output (for pipelines)

```bash
kappa two-raters data.csv --output json > kappa_results.json
```

---

## CSV formats

### Two-rater CSV

```csv
Pathologist_A,Pathologist_B
benign,benign
malignant,malignant
benign,malignant
...
```

### Multi-rater CSV for Fleiss (subjects × raters)

```csv
Rater_1,Rater_2,Rater_3
benign,benign,benign
malignant,malignant,malignant
benign,benign,malignant
...
```

---

## Terminal output example

```
══════════════════════════════════════════════════════════
  Cohen's Kappa  [Unweighted]
══════════════════════════════════════════════════════════
  n (paired ratings) : 20
  Categories (2)     : benign, malignant
──────────────────────────────────────────────────────────
  κ (kappa)          : +0.7600
  SE                 : 0.1026
  95% Bootstrap CI   : [+0.5391, +0.9500]
  z                  : 7.411
  p-value            : 0.000000  ***
──────────────────────────────────────────────────────────
  Observed agr (Po)  : 0.9000
  Expected agr (Pe)  : 0.5800
──────────────────────────────────────────────────────────
  Scale position     : [████████████████████████████░░░░░░░░░░░░] +0.760
  Interpretation     : Substantial
  Substantial agreement. Good reliability for most research purposes.
══════════════════════════════════════════════════════════
```

---

## When to use weighted kappa

Use **weighted kappa** when categories have a natural order (e.g. tumour grades 1–4, Likert scales). Weighted kappa penalises disagreements proportionally to how far apart they are.

| Scheme | Formula | Use when |
|---|---|---|
| `none` | Exact match only | Nominal categories (benign/malignant) |
| `linear` | `1 − \|i−j\| / (k−1)` | Ordinal, equal intervals |
| `quadratic` | `1 − ((i−j)/(k−1))²` | Ordinal, large disagreements penalised more |

---

## Landis-Koch interpretation scale

| κ range | Label |
|---|---|
| > 0.80 | Almost perfect |
| 0.61–0.80 | Substantial |
| 0.41–0.60 | Moderate |
| 0.21–0.40 | Fair |
| 0.01–0.20 | Slight |
| ≤ 0.00 | Poor/None |

*Landis JR, Koch GG. Biometrics. 1977;33(1):159-174.*

---

## Running tests

```bash
pip install pytest
pytest
```

All 25 tests run without internet or an API key.

---

## References

Cohen J. *A coefficient of agreement for nominal scales.* Educ Psychol Meas. 1960;20(1):37–46.

Cohen J. *Weighted kappa.* Psychol Bull. 1968;70(4):213–220.

Fleiss JL. *Measuring nominal scale agreement among many raters.* Psychol Bull. 1971;76(5):378–382.

Landis JR, Koch GG. *The measurement of observer agreement for categorical data.* Biometrics. 1977;33(1):159–174.

---

## License

MIT © Abu Suraih


Developed by Dr. Abu Suraih Sakhri
