import pandas as pd
from sqlalchemy import create_engine

# Set pandas to display all columns
pd.set_option('display.max_columns', None)

# Connect to the same database file
DATABASE_URL = "sqlite:///credit_data.db"
engine = create_engine(DATABASE_URL)

print("--- Inspecting 'stock_prices' Table ---")
try:
    # Load the stock_prices table into a DataFrame
    stock_df = pd.read_sql("stock_prices", engine)

    # Print the column names
    print("Columns:", stock_df.columns.tolist())

    # Print the first 5 rows
    print("\nFirst 5 rows of data:")
    print(stock_df.head())

except Exception as e:
    print(f"Error loading 'stock_prices' table: {e}")

# Add a separator for clarity
print("\n" + "="*60 + "\n")

print("--- Inspecting 'macro_data' Table ---")
try:
    # Load the macro_data table into a DataFrame
    macro_df = pd.read_sql("macro_data", engine)

    # Print the column names
    print("Columns:", macro_df.columns.tolist())

    # Print the first 5 rows
    print("\nFirst 5 rows of data:")
    print(macro_df.head())

except Exception as e:
    print(f"Error loading 'macro_data' table: {e}")