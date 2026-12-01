import pandas as pd
import numpy as np
from pathlib import Path

rng = np.random.default_rng(42)
products = [
    ("Cotton T-Shirt", "T-Shirts", 499, 220),
    ("Printed Kurti", "Kurtis", 899, 420),
    ("Denim Jeans", "Jeans", 1299, 650),
    ("Casual Shirt", "Shirts", 999, 480),
    ("Summer Dress", "Dresses", 1499, 720),
    ("Leggings", "Bottomwear", 399, 160),
    ("Hoodie", "Winterwear", 1199, 590),
    ("Palazzo Pants", "Bottomwear", 799, 360),
]
regions = ["Chennai", "Coimbatore", "Madurai", "Trichy"]
rows = []
for date in pd.date_range("2024-01-01", "2025-12-01", freq="MS"):
    for product, category, price, cost in products:
        for region in regions:
            seasonal = 1.25 if date.month in [4, 5, 10, 11, 12] else (0.85 if date.month in [6, 7] else 1.0)
            trend = 1 + (date.year - 2024) * 0.10 + (date.month - 1) * 0.006
            units = max(5, int(rng.normal(32, 8) * seasonal * trend))
            selling_price = round(price * rng.uniform(0.94, 1.06), 2)
            cost_price = round(cost * rng.uniform(0.97, 1.03), 2)
            revenue = round(units * selling_price, 2)
            profit = round(units * (selling_price - cost_price), 2)
            marketing = round(rng.uniform(500, 2200), 2)
            rows.append([date.strftime("%Y-%m-%d"), product, category, region, units,
                         selling_price, cost_price, revenue, profit, marketing])
columns = ["date","product","category","region","units_sold","unit_price",
           "unit_cost","revenue","profit","marketing_spend"]
out = Path("dataset")
out.mkdir(exist_ok=True)
pd.DataFrame(rows, columns=columns).to_csv(out / "clothing_sales.csv", index=False)
print("Created dataset/clothing_sales.csv")
