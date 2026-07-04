from tools import load_csv, profile_dataset, run_python

load_csv("titanic.csv")

print("--- PROFILE ---")
p = profile_dataset()
print("rows:", p["rows"], "cols:", p["columns"])
print("columns:", p["column_names"])
print("missing:", p["missing_values"])

print("\n--- RUN_PYTHON (compute) ---")
r = run_python("print(df.groupby('Sex')['Survived'].mean())")
print(r["output"])

print("\n--- RUN_PYTHON (chart) ---")
r = run_python("df['Age'].hist(); plt.title('Age distribution')")
print("chart saved to:", r["chart_file"])