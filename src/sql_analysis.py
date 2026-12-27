"""
Loads the cleaned, store-merged Rossmann dataset into an in-memory SQLite
database and runs the analytical queries in sql/rossmann_analysis.sql,
saving each result set to reports/ as a CSV.

The Python pipeline (src/data_pipeline.py) handles cleaning, feature
engineering, and sequence building for the RNN models; this script covers
the exploratory, aggregate-level SQL analysis (trends, promo/holiday
impact, store rankings).
"""

# ==============================================================================
# 1. IMPORTS & DEPENDENCIES
# ==============================================================================
import re            # Regular expressions library (for pattern matching/text operations)
import sqlite3       # Built-in lightweight SQL database engine in Python
from pathlib import Path  # Object-oriented filesystem path management

import pandas as pd  # Data manipulation library used to read SQL results & save CSVs

# Import custom data loading and cleaning functions from our data pipeline
from data_pipeline import load_raw_data, merge_and_clean

# ==============================================================================
# 2. PATHS & GLOBAL CONFIGURATION
# ==============================================================================
# ROOT points to the main project directory (SalesForcasting/)
ROOT = Path(__file__).resolve().parent.parent

# SQL_FILE points to the .sql file where the 7 SQL analytical queries are stored
SQL_FILE = ROOT / "sql" / "rossmann_analysis.sql"

# REPORTS_DIR points to the folder where CSV query outputs will be saved
REPORTS_DIR = ROOT / "reports"

# Names for each query in the exact order they appear in rossmann_analysis.sql.
# These names will be used when saving the output CSV files (e.g. sql_weekly_sales_trend.csv)
QUERY_NAMES = [
    "weekly_sales_trend",            # Query 1: Revenue & customer count by week
    "promo_impact_by_storetype",     # Query 2: Sales with promo vs without promo per store type
    "holiday_impact",                # Query 3: Sales during state and school holidays
    "day_of_week_seasonality",       # Query 4: Sales and customer traffic across Mon-Sun
    "top20_stores",                  # Query 5: 20 highest-selling stores by average daily sales
    "competition_distance_impact",   # Query 6: Average sales binned by competitor distance
    "monthly_seasonality",           # Query 7: Average sales grouped by month (1-12)
]


# ==============================================================================
# 3. HELPER FUNCTION: PARSING THE SQL FILE
# ==============================================================================
def split_queries(sql_text: str) -> list[str]:
    """
    Takes the raw text of a SQL file containing multiple queries separated by ';',
    removes comments, and returns a clean list of individual SQL query strings.
    """
    # Filter out full-line SQL comments (lines starting with '--')
    lines = [l for l in sql_text.splitlines() if not l.strip().startswith("--")]
    
    # Recombine the remaining lines back into a single text block
    cleaned = "\n".join(lines)
    
    # Split the text on semicolons ';' to separate each individual query,
    # and strip any surrounding whitespace from each query string
    queries = [q.strip() for q in cleaned.split(";") if q.strip()]
    
    return queries


# ==============================================================================
# 4. MAIN EXECUTION PIPELINE
# ==============================================================================
def main():
    # Ensure the reports/ folder exists on disk; create it if it doesn't
    REPORTS_DIR.mkdir(exist_ok=True)

    # STEP A: Load the raw train.csv and store.csv files
    train, store = load_raw_data()
    
    # STEP B: Merge tables and filter for open days with sales > 0 (844,338 rows)
    df = merge_and_clean(train, store)
    print(f"Loaded {len(df):,} cleaned rows into SQLite (in-memory)")

    # STEP C: Create a temporary SQLite database directly in RAM (:memory:)
    # (Fast execution without creating an extra database file on disk)
    conn = sqlite3.connect(":memory:")
    
    # STEP D: Write the pandas DataFrame into the SQLite database as a table named 'sales'
    df.to_sql("sales", conn, index=False, if_exists="replace")

    # STEP E: Read the SQL file and parse it into individual query strings
    queries = split_queries(SQL_FILE.read_text())
    
    # Sanity check: Ensure the number of parsed queries matches our expected QUERY_NAMES list (7 queries)
    assert len(queries) == len(QUERY_NAMES), f"{len(queries)} queries found, expected {len(QUERY_NAMES)}"

    # STEP F: Loop through each query, execute it in SQLite, and save the result
    for name, q in zip(QUERY_NAMES, queries):
        # pd.read_sql runs the query 'q' against the in-memory SQLite table 'sales'
        # and returns the result as a pandas DataFrame
        result = pd.read_sql(q, conn)
        
        # Build the destination file path (e.g. reports/sql_top20_stores.csv)
        out_path = REPORTS_DIR / f"sql_{name}.csv"
        
        # Save the query result to CSV on disk
        result.to_csv(out_path, index=False)
        
        # Print a preview of the results to the terminal
        print(f"\n=== {name} ({len(result)} rows) -> {out_path.name} ===")
        print(result.head(10).to_string(index=False))

    # STEP G: Close the database connection (releases the memory in RAM)
    conn.close()


# Entry point: runs main() only when this script is directly executed from terminal
if __name__ == "__main__":
    main()
