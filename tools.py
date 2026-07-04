import io
import os
import math
import uuid
import contextlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STATE = {"df": None}
CHART_DIR = "charts"
os.makedirs(CHART_DIR, exist_ok=True)


def _json_safe(obj):
    """Recursively convert a value into something JSON-serializable.
    NaN/inf -> None, numpy scalars -> python scalars, exotic types -> str.
    Gemini's API rejects payloads containing NaN, so every tool output must pass through this.
    """
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()  # numpy scalar -> native python
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    return str(obj)  # timestamps, etc.


def load_csv(path: str) -> None:
    """Called once by the app when a CSV is uploaded. Not a tool the agent calls."""
    STATE["df"] = pd.read_csv(path)


def profile_dataset() -> dict:
    """Profiles the currently loaded dataset: shape, columns, dtypes, missing values, and summary stats.

    Use this FIRST, before any analysis, to understand what the data looks like.

    Returns:
        dict: A structured profile of the dataset.
    """
    df = STATE["df"]
    if df is None:
        return {"status": "error", "error_message": "No dataset is loaded."}

    profile = {
        "status": "success",
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(n) for c, n in df.isnull().sum().items() if n > 0},
        "numeric_summary": df.describe().round(3).to_dict(),
        "sample_rows": df.head(3).to_dict(orient="records"),
    }
    return _json_safe(profile)


def run_python(code: str) -> dict:
    """Executes Python code against the loaded dataset to analyze it or create a chart.

    The dataframe is already available as the variable `df`. pandas is `pd`, matplotlib.pyplot is `plt`.
    Use print() to output any result you want to see. To make a chart, use plt (do NOT call plt.show()).

    Args:
        code (str): Python code to execute. Example: "print(df.groupby('country')['sales'].mean())"

    Returns:
        dict: status, printed output, and the filename of any chart created.
    """
    df = STATE["df"]
    if df is None:
        return {"status": "error", "error_message": "No dataset is loaded."}

    namespace = {"df": df, "pd": pd, "plt": plt, "np": np}
    output = io.StringIO()
    chart_file = None

    try:
        with contextlib.redirect_stdout(output):
            exec(code, namespace)
        if plt.get_fignums():
            chart_file = os.path.join(CHART_DIR, f"chart_{uuid.uuid4().hex[:8]}.png")
            plt.savefig(chart_file, bbox_inches="tight", dpi=100)
            plt.close("all")
    except Exception as e:
        plt.close("all")
        return {"status": "error", "error_message": f"{type(e).__name__}: {e}"}

    return _json_safe({
        "status": "success",
        "output": output.getvalue()[:3000],
        "chart_file": chart_file,
    })