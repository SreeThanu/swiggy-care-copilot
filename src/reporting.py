"""Helpers that turn results into Markdown for the reports in docs/.

Written in plain Python so the reports need no extra package.
"""
import numpy as np
import pandas as pd


def format_cell(value, decimals=3):
    """Format one value for a Markdown table."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return ""
        if float(value).is_integer() and abs(value) < 1e15:
            return f"{int(value):,}"
        return f"{value:,.{decimals}f}"
    return str(value).replace("|", "\\|")


def markdown_table(table, index=True, index_label="", decimals=3):
    """Return a DataFrame (or Series) as a Markdown table string."""
    if isinstance(table, pd.Series):
        table = table.to_frame()
    headers = ([index_label] if index else []) + [str(column) for column in table.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row_label, row in table.iterrows():
        cells = [format_cell(row_label, decimals)] if index else []
        cells += [format_cell(value, decimals) for value in row.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
