# Primase Pipeline - Cheatsheet (How to run a flow)

קובץ עזר מהיר: איך מריצים את ה-pipeline, מה כל פלואו עושה, ואיזה דגלים יש.

---

## 1. הבסיס - מאיפה מריצים

להרצה מלאה של פרימאז אחד מקצה לקצה יש פקודה אחת (פירוט ב-`docs/PIPELINE.md`):

```bash
python run_pipeline.py --primase MT
```

להרצת פלואו בודד נקודת הכניסה היא `mainClass.py`, מתוך תיקיית הפרויקט:

```bash
python mainClass.py --flow <FLOW> --config <CONFIG.yaml>
```

- ברירת המחדל ל-`--config`: `config/DNASequenceAnalysisConfiguration.yaml`
- ברירת המחדל ל-`--flow`: `eda`
- אפשר להריץ כמה פלואים יחד (מופרדים ברווח, לא בפסיק):

```bash
python mainClass.py --flow eda baseline stats
```

---

## 2. הדגלים (CLI flags)

| דגל | מה הוא עושה |
|-----|-------------|
| `--flow` | אילו פלואים להריץ (רווח בין כמה). ברירת מחדל: `eda` |
| `--config` | נתיב לקובץ YAML. ברירת מחדל: `config/DNASequenceAnalysisConfiguration.yaml` |
| `--data` | קובץ אימון, דורס את מה שב-config |
| `--val` | קובץ ולידציה, דורס את ה-config |
| `--seed N` | seed לשחזוריות (ברירת מחדל = `DEFAULT_SEED`). מודפס בהרצה |
| `--model-type` | `auto` / `regression` / `classification` |
| `--filter` | קובץ filter לבדיקת חפיפה |
| `--debug` | פלט debug |
| `--top-n N` | כמה features מובילים להציג (ל-`feature_ranking`, ברירת מחדל 20) |
| `--experimental-csv` | CSV של אוליגוים ניסיוניים (ל-`experimental_validation` / `candidate_comparison`) |
| `--candidates-csv` | CSV של רצפים מועמדים (לאותם פלואים) |
| `--compare-config` | config של פרימאז שני (ל-`center_validation` cross-comparison) |
| `--cluster-encoding` | `onehot` / `ordinal` |

---

## 3. החלפת פרימאז = החלפת config

הנתונים והנתיבים מוגדרים ב-YAML. כדי לעבוד על פרימאז אחר, מצביעים על ה-config שלו (או דורסים עם `--data`/`--val`):

```bash
# דוגמה - הרצה על פרימאז אחר
python mainClass.py --flow eda --config config/T7_700_new_config.yaml

# או דריסה ידנית של קובצי הנתונים
python mainClass.py --flow baseline \
  --data data/primase_MT_train_data.csv \
  --val  data/primase_MT_val_data.csv
```

הגדרות מפתח ב-config: `data_path`, `val_data_path`, `target_column` (=`score`),
`sequence_column` (=`Sequence`), `random_state` (=42), פרמטרי XGBoost, feature engineering ו-feature selection.

---

## 4. הפלואים הזמינים (`--flow`)

### EDA וסטטיסטיקה
- `eda` - ניתוח חוקר בסיסי
- `advanced_eda` / `deep_eda` - EDA מעמיק
- `bio_eda` - ניתוח features ביולוגיים
- `shape_eda` - features של גאומטריית stacking
- `stats` - מבחנים סטטיסטיים על מוטיבים
- `k-mer_window` - ניתוח k-mers בחלון
- `synthesis` - ניתוח סינתזה (מודל דו-אותי: GC step + GT)

### מודלים ובייסליין
- `baseline` - מודל בסיס
- `baseline_comp` / `baseline_comp_withCV` - השוואת בייסליינים (עם/בלי CV)
- `train` - אימון מודל
- `enhanced_best` - המודל המשופר הטוב ביותר
- `shape_model` - מודל מועשר ב-features גאומטריים
- `quality_features_training` - אימון על features איכותיים
- `top_k_important_features_training` - אימון על top-k features
- `optuna_tuning` - כיוונון היפר-פרמטרים (Optuna)
- `select_tune` - בחירת features + tuning
- `model_comparison` - השוואת מודלים
- `model_analysis` - ניתוח מעמיק של המודל
- `residuals` - ניתוח שאריות

### Features
- `features` / `extract` - חילוץ features
- `analyze` / `analyze_features` - חשיבות features
- `select` / `feature_reduction` - בחירת/צמצום features
- `feature_ranking` - דירוג features (עם `--top-n`)
- `swaps` - ניתוח החלפת נוקלאוטידים

### Clustering
- `pca_clustering` - PCA + clustering
- `cluster_training` - אימון מודל מודע-אשכולות
- `assign_val_clusters` - שיוך ולידציה לאשכולות
- `cluster_viz` - ויזואליזציה של אשכולות
- `improved_cluster` - אשכולות משופרים
- `cluster_weighted` / `cluster_id_feature` / `cluster_diagnostics` - ניסויי חיזוי-אשכול (Barak feedback #5)
- `robust_centers` - מרכזים יציבים

### RL ו-Validation
- `generate_seq` - **ייצור רצפים ב-RL** (ה-generator שממקסם/ממזער binding)
- `center_validation` - ולידציה של center (עם `--compare-config` להשוואה בין פרימאזים)
- `experimental_validation` - ולידציה מול נתונים ניסיוניים (עם `--experimental-csv` / `--candidates-csv`)
- `candidate_comparison` - השוואת מועמדים

### הכל
- `all` - הרצת כל הפלואים

---

## 5. דוגמאות מהירות

```bash
# EDA מלא על ברירת המחדל
python mainClass.py --flow eda

# בייסליין + סטטיסטיקה, עם seed קבוע לשחזור
python mainClass.py --flow baseline stats --seed 42

# ייצור רצפים ב-RL
python mainClass.py --flow generate_seq --config config/DNASequenceAnalysisConfiguration.yaml

# דירוג 30 ה-features המובילים
python mainClass.py --flow feature_ranking --top-n 30

# ולידציה ניסיונית של מועמדי RL
python mainClass.py --flow candidate_comparison \
  --candidates-csv data/rl_candidates.csv \
  --experimental-csv data/experimental_oligos.csv
```

---

## 6. פלט

- תוצאות: תיקיית `results/` (מוגדר ב-`results_path`)
- מודלים שמורים: תיקיית `models/` (מוגדר ב-`model_path`)
- הרצה מדפיסה את ה-seed שנקבע (`INFO: Global random seed set to ...`).
