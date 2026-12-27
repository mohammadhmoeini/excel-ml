"""Save the public UCI Wine data (178 real chemical analyses) as an Excel file."""
from sklearn.datasets import load_wine

wine = load_wine(as_frame=True)
table = wine.data.copy()
table["cultivar"] = wine.target.map({0: "A", 1: "B", 2: "C"})
table.to_excel("example_wine.xlsx", index=False)
print(f"Saved example_wine.xlsx ({len(table)} rows)")
