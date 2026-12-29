# Geospatial Data Analysis — India Sales & Business Expansion Opportunities

**VirtualWorks Data Analytics Internship — Task 4**

## Project Overview
This project analyzes 2024–2025 retail office-supplies sales across India to measure state- and city-level revenue, profit, orders, unique customers, and year-over-year (YoY) growth. Using interactive geospatial maps and transparent data-driven definitions of **Presence** and **Demand**, the analysis identifies **three high-potential states for expansion** (**Kerala**, **Odisha**, and **Assam**) and **two lower-priority states to postpone** (**Bihar** and **Jharkhand**).

## Problem Statement
How can the company expand into under-penetrated Indian states where customer demand is high and growing, while avoiding premature expansion in markets suffering from shrinking revenue and margin erosion?

## Dataset Source
Provided in the VirtualWorks Task 4 project package (preserved untouched in `data/`):
- `data/store_sales_india.csv` — 8,979 order-line transactions (2024–2025) across 5,401 unique orders, 1,596 unique customers, 45 cities, and 22 Indian states/union territories. (Synthetic training dataset created by VirtualWorks.)
- `data/city_coordinates.csv` — Latitude and longitude coordinates for all 45 cities.
- `data/india_states.geojson` — Official Indian state & union territory polygon boundaries (36 features; Survey of India / DataMeet derived GeoJSON sourced from GitHub Gist `jbrobst/india_states.geojson`) used for state choropleth rendering and coordinate-in-polygon validation.

## Technologies Used
- **Python 3.14**
- **Data Processing:** `pandas`, `numpy`
- **Geospatial & Statistical Visualization:** `plotly`, `kaleido`, `matplotlib`, `seaborn`
- **Interactive Dashboard:** `streamlit` (v1.69+)
- **Notebook & Reporting:** `jupyter`, `nbconvert`, `python-docx`

## Project Folder Structure
```text
Geospatial_Data_Analysis/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── store_sales_india.csv
│   ├── city_coordinates.csv
│   ├── store_sales_india_cleaned.csv
│   ├── state_sales_summary.csv
│   ├── city_sales_summary.csv
│   └── india_states.geojson
├── notebooks/
│   └── geospatial_analysis.ipynb
├── dashboard/
│   └── app.py
├── charts/
│   ├── sales_by_state.png
│   ├── profit_by_state.png
│   ├── customers_by_state.png
│   ├── sales_growth_by_state.png
│   ├── sales_per_customer_by_state.png
│   └── demand_vs_presence.png
├── maps/
│   ├── india_sales_map.html
│   ├── india_sales_map.png
│   ├── india_city_sales_map.html
│   └── india_city_sales_map.png
├── reports/
│   └── Geospatial_Data_Analysis_Report.docx
├── README.md
└── requirements.txt
```

## Analysis Methodology & Dynamic Scoring
1. **Validation & Cleaning:** Checked missing values (0), exact duplicates (0), numeric bounds (`sales_inr > 0`, `quantity > 0`), and date validity (`2024-01-01` to `2025-12-31`). Preserved all 8,979 valid order lines (including multi-line orders sharing `order_id` and loss-making discounted lines). Merged `city_coordinates.csv` cleanly 1-to-1 and verified all 45 city coordinates fall within their matching state polygons.
2. **Entity-Safe Aggregation:** Aggregated orders with `order_id.nunique()` (5,401) and customers with `customer_id.nunique()` (1,596) to prevent double-counting multi-item orders.
3. **Growth & Margin Formulas (zero-denominator guarded):**
   - `Profit Margin (%) = (Total Profit / Total Sales) × 100`
   - `Average Sales per Customer = Total Sales / Unique Customers`
   - `Sales Growth (%) = ((2025 Sales - 2024 Sales) / 2024 Sales) × 100`
4. **Reproducible Dynamic Ranking System (No Hardcoding):**
   - Min-Max normalized metrics (`[0, 1]`): `demand_score = 0.50 * norm_sales_per_customer + 0.50 * norm_sales_growth`, `low_presence_score = 1 - norm_presence`, `profitability_score = 0.50 * norm_profit_margin + 0.50 * norm_total_profit`.
   - `expansion_score = 0.45 * demand_score + 0.30 * low_presence_score + 0.25 * profitability_score` ranks profitable, growing *High Demand – Low Presence* states dynamically to select the **Top 3 Expansion Opportunities**.
   - `market_health_score = 0.35 * norm_sales_per_customer + 0.30 * norm_sales_growth + 0.35 * norm_profit_margin` ranks non-expansion states ascending to dynamically isolate the **Bottom 2 Lower-Priority States**.

## Demand and Presence Definitions
- **Presence:** Measured by **unique customers (`unique_customers`)** in each state.
  - *High Presence:* `unique_customers > 44.0` (national state median)
  - *Low Presence:* `unique_customers <= 44.0`
- **Demand:** Measured using **Average Sales per Customer** (median `₹48,360.32`) and **YoY Sales Growth 2024–2025** (median `5.50%`).
  - *High Demand:* Both `avg_sales_per_customer > ₹48,360.32` **and** `sales_growth_pct > 5.50%`.
  - *Low Demand:* States below either benchmark.

## Key Findings
- **Overall Totals:** ₹7,77,06,001.22 (`₹7.77 Cr`) total sales, ₹23,89,298.99 (`₹23.89 L`) net profit (3.07% margin), 5,401 orders, 1,596 unique customers, and +8.85% overall YoY sales growth.
- **Top 3 Expansion States (High Demand – Low Presence):**
  1. **Kerala:** ₹29,19,596.72 sales | ₹2,17,436.85 profit (7.45% margin — highest in India) | 43 customers | 145 orders | ₹67,897.60/customer | **+38.0% YoY growth**
  2. **Odisha:** ₹16,30,947.15 sales | ₹65,875.40 profit (4.04% margin) | 24 customers | 84 orders | ₹67,956.13/customer | **+36.0% YoY growth**
  3. **Assam:** ₹10,47,027.77 sales | ₹45,669.19 profit (4.36% margin) | 16 customers | 56 orders | ₹65,439.24/customer | **+33.0% YoY growth**
- **Notable Scale-Up Market (High Demand – High Presence):** **Telangana** leads India in both spend per customer (₹78,023.71) and YoY growth (+42.0%) with 48 customers (just above the 44-customer median).
- **Two Lower-Priority States to Postpone:**
  1. **Bihar:** ₹11,27,568.35 sales | **-₹1,36,873.29 loss (-12.14% margin)** | 34 customers | ₹33,163.78/customer | **-2.0% YoY growth** (34% avg discount)
  2. **Jharkhand:** ₹8,07,707.13 sales | **-₹62,279.37 loss (-7.71% margin)** | 22 customers | ₹36,713.96/customer | **-4.0% YoY growth** (32% avg discount)

## How to Run the Notebook
```bash
pip install -r requirements.txt
python -m jupyter notebook notebooks/geospatial_analysis.ipynb
```

## How to Launch the Streamlit Dashboard
Run from the project root directory (`Geospatial_Data_Analysis_Final/` or `Geospatial_Data_Analysis_Final_Updated/`) so `.streamlit/config.toml` and `data/` resolve cleanly:
```bash
python -m streamlit run dashboard/app.py
```
*(Or `streamlit run dashboard/app.py` if your Python `Scripts` directory is on `PATH`.)*

## Dataset Limitations and Real-World Business Considerations
1. The dataset (`store_sales_india.csv`) is synthetic and does not represent verified real-world company transactions.
2. Only 45 selected cities are represented, so the results may not represent the entire Indian market.
3. The dataset covers a limited time period (2024–2025), which may not capture long-term market trends or seasonal changes.
4. Sales and customer counts alone cannot confirm the actual potential of a new physical store location.
5. Actual expansion decisions require additional market feasibility research, including:
   - Population and market size
   - Competitor presence
   - Rental and operating costs
   - Customer purchasing power
   - Logistics and transportation costs
   - Local demand research

> *The identified states represent potential expansion opportunities based on the available sales data. These recommendations should be treated as preliminary analytical findings rather than confirmed business decisions. Real-world expansion requires additional market research and financial feasibility analysis.*
