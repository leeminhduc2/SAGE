import argparse
import re
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# ============================
# 1. CONFIG (defaults; overridable via CLI/UI)
# ============================

# Model paths
MODEL_PATH_CR = "leeminhduc2/deberta-v3-large-finetuned-context_relevance_judge"
MODEL_PATH_AR = "leeminhduc2/deberta-v3-large-finetuned-answer_relevance_judge"
MODEL_PATH = MODEL_PATH_CR  # choose the one matching your label type

# Data paths
UNLABELED_FILE = "fever_ratio_0.6_test.tsv"  # U: Query, Document, may have hidden label
LABELED_FILE = "fever_ratio_0.6_cv.tsv"      # L: Query, Document, Label (0/1)

# File separator (TSV by default)
SEP = "\t"   # change to "," for CSV

# Limits
MAX_LABELED_SAMPLES = 100           # None = use all
MAX_UNLABELED_EVAL_SAMPLES = 200    # None = use all
MAX_UNLABELED_PRINT_SAMPLES = 2

# Label configuration for labeled set
LABELED_HAS_LABEL = True
LABELED_LABEL_COLUMN = "Context_Relevance_Label"

# Label configuration for unlabeled set (used for eval only)
UNLABELED_HAS_LABEL = True
UNLABELED_LABEL_COLUMN = "Context_Relevance_Label"

# Whether to include Answer in the input (auto-computed from label col, overridable)
USE_ANSWER = LABELED_LABEL_COLUMN == "Answer_Relevance_Label"

# Column name for answer text (if used)
ANSWER_COLUMN = "Answer"


def _str2bool(v):
    if isinstance(v, bool):
        return v
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in {"true", "1", "yes", "y", "t"}:
        return True
    if s in {"false", "0", "no", "n", "f"}:
        return False
    raise argparse.ArgumentTypeError(f"Cannot interpret boolean value from '{v}'")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run PPI accuracy estimation with configurable inputs."
    )
    parser.add_argument("--model_path", type=str, default=None, help="Path or HF id to the fine-tuned model.")
    parser.add_argument("--unlabeled_file", type=str, default=None, help="TSV/CSV file for unlabeled data (Query, Document, optional Answer).")
    parser.add_argument("--labeled_file", type=str, default=None, help="TSV/CSV file for labeled data.")
    parser.add_argument("--sep", type=str, default=None, help="Field separator, default '\\t'.")
    parser.add_argument("--max_labeled_samples", type=int, default=None, help="Limit labeled samples for PPI; use -1 for no limit.")
    parser.add_argument("--labeled_has_label", type=_str2bool, default=None, help="Whether labeled file truly has labels.")
    parser.add_argument("--labeled_label_column", type=str, default=None, help="Column name of the label in labeled file.")
    parser.add_argument("--unlabeled_has_label", type=_str2bool, default=None, help="Whether unlabeled file has labels for evaluation.")
    parser.add_argument("--unlabeled_label_column", type=str, default=None, help="Column name of the label in unlabeled file.")
    parser.add_argument("--answer_column", type=str, default=None, help="Column name containing the answer text (if using Answer relevance).")
    parser.add_argument("--use_answer", type=_str2bool, default=None, help="Force using Answer in input regardless of label column name.")
    parser.add_argument("--max_unlabeled_eval_samples", type=int, default=None, help="Limit samples when evaluating on unlabeled file; -1 for no limit.")
    parser.add_argument("--max_unlabeled_print_samples", type=int, default=None, help="How many rows to print in eval preview.")
    parser.add_argument("--model_path_context", type=str, default=None, help="Optional override specifically for context relevance model.")
    parser.add_argument("--model_path_answer", type=str, default=None, help="Optional override specifically for answer relevance model.")
    return parser.parse_args()


def apply_overrides(args):
    """
    Override global config values from CLI/UI inputs.
    """
    global MODEL_PATH, MODEL_PATH_CR, MODEL_PATH_AR
    global UNLABELED_FILE, LABELED_FILE, SEP
    global MAX_LABELED_SAMPLES, LABELED_HAS_LABEL, LABELED_LABEL_COLUMN
    global UNLABELED_HAS_LABEL, UNLABELED_LABEL_COLUMN, ANSWER_COLUMN
    global MAX_UNLABELED_EVAL_SAMPLES, MAX_UNLABELED_PRINT_SAMPLES, USE_ANSWER

    if args.model_path_context:
        MODEL_PATH_CR = args.model_path_context
    if args.model_path_answer:
        MODEL_PATH_AR = args.model_path_answer

    if args.model_path:
        MODEL_PATH = args.model_path
    if args.unlabeled_file:
        UNLABELED_FILE = args.unlabeled_file
    if args.labeled_file:
        LABELED_FILE = args.labeled_file
    if args.sep is not None:
        SEP = args.sep

    if args.max_labeled_samples is not None:
        MAX_LABELED_SAMPLES = None if args.max_labeled_samples < 0 else args.max_labeled_samples
    if args.labeled_has_label is not None:
        LABELED_HAS_LABEL = args.labeled_has_label
    if args.labeled_label_column:
        LABELED_LABEL_COLUMN = args.labeled_label_column

    if args.unlabeled_has_label is not None:
        UNLABELED_HAS_LABEL = args.unlabeled_has_label
    if args.unlabeled_label_column:
        UNLABELED_LABEL_COLUMN = args.unlabeled_label_column
    if args.answer_column:
        ANSWER_COLUMN = args.answer_column

    if args.max_unlabeled_eval_samples is not None:
        MAX_UNLABELED_EVAL_SAMPLES = None if args.max_unlabeled_eval_samples < 0 else args.max_unlabeled_eval_samples
    if args.max_unlabeled_print_samples is not None:
        MAX_UNLABELED_PRINT_SAMPLES = args.max_unlabeled_print_samples

    if args.use_answer is not None:
        USE_ANSWER = args.use_answer
    else:
        USE_ANSWER = LABELED_LABEL_COLUMN == "Answer_Relevance_Label"

    # Auto-switch model if not explicitly set
    if args.model_path is None:
        MODEL_PATH = MODEL_PATH_AR if USE_ANSWER else MODEL_PATH_CR


def validate_config():
    if LABELED_LABEL_COLUMN != UNLABELED_LABEL_COLUMN:
        raise ValueError(
            "LABELED_LABEL_COLUMN and UNLABELED_LABEL_COLUMN must match "
            "('Answer_Relevance_Label' or 'Context_Relevance_Label')."
        )


# ============================
# 2. TEXT UTILITIES
# ============================

def clean_text(text: str) -> str:
    if text is None:
        return ""
    text = str(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_input(query: str, document: str, answer: str = None) -> str:
    q = clean_text(query)
    d = clean_text(document)
    if answer is not None:
        a = clean_text(answer)
        return f"{q} | {d} | {a}"
    else:
        return f"{q} | {d}"


# ============================
# 3. LOAD MODEL & TOKENIZER
# ============================

def load_model_and_tokenizer(model_path: str):
    print(f"Loading model from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    print(f"Using device: {device}")
    return tokenizer, model, device


# ============================
# 4. PREDICT PROBABILITIES
# ============================

def predict_proba(texts, tokenizer, model, device, batch_size: int = 32):
    all_probs = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        enc = tokenizer(
            batch_texts,
            truncation=True,
            max_length=512,
            padding=True,
            return_tensors="pt"
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            logits = model(**enc).logits
            probs = F.softmax(logits, dim=-1).cpu().numpy()

        all_probs.append(probs)

    if not all_probs:
        return np.zeros((0, model.config.num_labels), dtype=float)

    return np.vstack(all_probs)


# ============================
# 5. LOAD DATA
# ============================

def load_unlabeled_data_for_ppi(path: str, sep: str = "\t"):
    """Load U for PPI (labels ignored even if present)."""
    print(f"Loading unlabeled data (for PPI U) from: {path}")
    df = pd.read_csv(path, sep=sep)

    if UNLABELED_HAS_LABEL and UNLABELED_LABEL_COLUMN in df.columns:
        df = df.dropna(subset=[UNLABELED_LABEL_COLUMN]).reset_index(drop=True)

    required_cols = {"Query", "Document"}
    if USE_ANSWER:
        required_cols.add(ANSWER_COLUMN)

    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"UNLABELED_FILE must contain: {', '.join(sorted(required_cols))}"
        )

    if MAX_UNLABELED_EVAL_SAMPLES is not None and len(df) > MAX_UNLABELED_EVAL_SAMPLES:
        print(
            f"Unlabeled data has {len(df)} rows. "
            f"Sampling {MAX_UNLABELED_EVAL_SAMPLES} rows for PPI..."
        )
        df = df.sample(
            n=MAX_UNLABELED_EVAL_SAMPLES, random_state=123
        ).reset_index(drop=True)

    if USE_ANSWER:
        texts = [
            build_input(q, d, a)
            for q, d, a in zip(df["Query"], df["Document"], df[ANSWER_COLUMN])
        ]
    else:
        texts = [build_input(q, d) for q, d in zip(df["Query"], df["Document"])]

    return texts


def load_unlabeled_data_with_labels_for_eval(path: str, sep: str = "\t"):
    """Load U with labels for evaluation (if available)."""
    print(f"Loading unlabeled data (for EVAL) from: {path}")
    df = pd.read_csv(path, sep=sep)

    df = df.dropna(subset=[UNLABELED_LABEL_COLUMN]).reset_index(drop=True)

    required_cols = {"Query", "Document"}
    if USE_ANSWER:
        required_cols.add(ANSWER_COLUMN)

    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"UNLABELED_FILE must contain: {', '.join(sorted(required_cols))}"
        )

    if not UNLABELED_HAS_LABEL:
        print("UNLABELED_HAS_LABEL = False -> skip evaluation on unlabeled file.")
        return None, None, None

    if UNLABELED_LABEL_COLUMN not in df.columns:
        raise ValueError(
            f"UNLABELED_HAS_LABEL = True but column '{UNLABELED_LABEL_COLUMN}' not found."
        )

    if MAX_UNLABELED_EVAL_SAMPLES is not None and len(df) > MAX_UNLABELED_EVAL_SAMPLES:
        print(
            f"Unlabeled data has {len(df)} rows. "
            f"Sampling {MAX_UNLABELED_EVAL_SAMPLES} rows for EVAL..."
        )
        df = df.sample(
            n=MAX_UNLABELED_EVAL_SAMPLES, random_state=123
        ).reset_index(drop=True)

    if USE_ANSWER:
        texts = [
            build_input(q, d, a)
            for q, d, a in zip(df["Query"], df["Document"], df[ANSWER_COLUMN])
        ]
    else:
        texts = [build_input(q, d) for q, d in zip(df["Query"], df["Document"])]

    labels = df[UNLABELED_LABEL_COLUMN].values.astype(int)
    return texts, labels, df


def load_labeled_data(path: str, sep: str = "\t"):
    """Load L for PPI (with human labels)."""
    print(f"Loading labeled data from: {path}")
    df = pd.read_csv(path, sep=sep)

    df = df.dropna(subset=[LABELED_LABEL_COLUMN]).reset_index(drop=True)

    required_cols = {"Query", "Document"}
    if USE_ANSWER:
        required_cols.add(ANSWER_COLUMN)

    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"LABELED_FILE must contain: {', '.join(sorted(required_cols))}"
        )

    if not LABELED_HAS_LABEL:
        raise ValueError("LABELED_HAS_LABEL = False but PPI needs labels on L.")

    if LABELED_LABEL_COLUMN not in df.columns:
        raise ValueError(
            f"Column '{LABELED_LABEL_COLUMN}' not found in LABELED_FILE."
        )

    if MAX_LABELED_SAMPLES is not None and len(df) > MAX_LABELED_SAMPLES:
        print(
            f"Labeled data has {len(df)} rows. "
            f"Sampling {MAX_LABELED_SAMPLES} rows for PPI..."
        )
        df = df.sample(
            n=MAX_LABELED_SAMPLES, random_state=42
        ).reset_index(drop=True)

    if USE_ANSWER:
        texts = [
            build_input(q, d, a)
            for q, d, a in zip(df["Query"], df["Document"], df[ANSWER_COLUMN])
        ]
    else:
        texts = [build_input(q, d) for q, d in zip(df["Query"], df["Document"])]

    labels = df[LABELED_LABEL_COLUMN].values.astype(int)
    return texts, labels


# ============================
# 6. PPI POSITIVE RATE ESTIMATE
# ============================

def ppi_positive_rate(
    texts_U,
    texts_L,
    labels_L,
    tokenizer,
    model,
    device,
    batch_size: int = 32,
    ci_level: float = 0.95,
):
    """
    Estimate E[Y] with Y in {0,1}.
    - m(x) = P_model(Y=1 | x) = probs[:, 1]
    - g(x, y) = y
    """
    n_U = len(texts_U)
    n_L = len(texts_L)

    if n_L == 0:
        raise ValueError("No labeled data (n_L = 0).")

    print("Predicting on unlabeled data (U) for PPI...")
    probs_U = predict_proba(texts_U, tokenizer, model, device, batch_size=batch_size)
    m_U = probs_U[:, 1] if n_U > 0 else np.array([])

    print("Predicting on labeled data (L) for PPI...")
    probs_L = predict_proba(texts_L, tokenizer, model, device, batch_size=batch_size)
    m_L = probs_L[:, 1]
    y_L = labels_L.astype(int)

    term_U = m_U.mean() if n_U > 0 else 0.0
    term_L = (y_L - m_L).mean()
    mu_hat_ppi = term_U + term_L

    residual = y_L - m_L
    s2 = residual.var(ddof=1) if n_L > 1 else 0.0
    SE = np.sqrt(s2 / n_L) if n_L > 0 else 0.0

    from scipy.stats import norm
    alpha = 1.0 - ci_level
    z = norm.ppf(1 - alpha / 2.0)

    ci_low = mu_hat_ppi - z * SE
    ci_high = mu_hat_ppi + z * SE

    return {
        "ppi_positive_rate": float(mu_hat_ppi),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_U": int(n_U),
        "n_L": int(n_L),
    }


# ============================
# 7. EVAL ON UNLABELED WITH LABELS
# ============================

def eval_on_unlabeled_with_labels(
    texts_U_eval,
    labels_U_eval,
    df_U_eval,
    tokenizer,
    model,
    device,
    batch_size: int = 32,
    max_print: int = 20,
):
    if texts_U_eval is None or labels_U_eval is None:
        print("No labels available in UNLABELED_FILE for evaluation.")
        return

    n = len(texts_U_eval)
    print(f"\nEvaluating model on 'unlabeled' file with labels (n = {n})...")

    probs = predict_proba(texts_U_eval, tokenizer, model, device, batch_size=batch_size)
    yhat = probs.argmax(axis=1)
    ytrue = labels_U_eval.astype(int)

    gt_pos_rate = ytrue.mean()
    model_pos_rate = (yhat == 1).mean()
    acc = (yhat == ytrue).mean()

    print(f"Ground Truth Positive Rate in UNLABELED_FILE: {gt_pos_rate:.4f}")
    print(f"Model Predicted Positive Rate (argmax==1):   {model_pos_rate:.4f}")
    print(f"Accuracy on UNLABELED_FILE:                  {acc:.4f}")

    k = min(max_print, n)
    print(f"\nShowing first {k} samples (true_label vs pred_label):\n")
    for i in range(k):
        true_label = int(ytrue[i])
        pred_label = int(yhat[i])
        probs_i = probs[i]
        q_short = str(df_U_eval.loc[i, "Query"])
        d_short = str(df_U_eval.loc[i, "Document"])
        if len(q_short) > 80:
            q_short = q_short[:77] + "..."
        if len(d_short) > 80:
            d_short = d_short[:77] + "..."
        print(f"--- Sample #{i}")
        print(f"Query: {q_short}")
        print(f"Doc:   {d_short}")
        print(f"True label: {true_label} | Pred label: {pred_label} | Probs: {probs_i}")
        print()


# ============================
# 8. MAIN
# ============================

def main():
    args = parse_args()
    apply_overrides(args)
    validate_config()

    tokenizer, model, device = load_model_and_tokenizer(MODEL_PATH)

    texts_U_for_ppi = load_unlabeled_data_for_ppi(UNLABELED_FILE, sep=SEP)
    texts_U_eval, labels_U_eval, df_U_eval = load_unlabeled_data_with_labels_for_eval(
        UNLABELED_FILE, sep=SEP
    )
    texts_L, labels_L = load_labeled_data(LABELED_FILE, sep=SEP)

    print(f"\nNum unlabeled samples for PPI (U): {len(texts_U_for_ppi)}")
    print(f"Num labeled samples for PPI (L):   {len(texts_L)} (after sampling limit if any)")

    results = ppi_positive_rate(
        texts_U=texts_U_for_ppi,
        texts_L=texts_L,
        labels_L=labels_L,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=32,
        ci_level=0.95,
    )

    print("\n=== PPI Estimate of Ground-Truth Positive Rate (E[Y]) ===")
    print(f"PPI positive rate estimate: {results['ppi_positive_rate']:.4f}")
    print(f"95% CI: [{results['ci_low']:.4f}, {results['ci_high']:.4f}]")
    print(f"(n_U = {results['n_U']}, n_L = {results['n_L']})")

    eval_on_unlabeled_with_labels(
        texts_U_eval=texts_U_eval,
        labels_U_eval=labels_U_eval,
        df_U_eval=df_U_eval,
        tokenizer=tokenizer,
        model=model,
        device=device,
        batch_size=32,
        max_print=MAX_UNLABELED_PRINT_SAMPLES,
    )


if __name__ == "__main__":
    main()
