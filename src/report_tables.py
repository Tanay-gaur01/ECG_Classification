"""Small helpers for writing the result tables."""
import csv

MODEL_NAMES = {"gda": "Gaussian (LDA)", "mlp": "MLP"}


def ci_text(value, ci):
    return f"{value:.3f} ({ci[0]:.3f} to {ci[1]:.3f})"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_text(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
