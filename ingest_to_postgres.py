import pandas as pd
from sqlalchemy import create_engine
import os

# 1. Define your connection string
# Format: postgresql://username:password@host:port/database_name
USERNAME = 'postgres'
PASSWORD = 'password' # <-- CHANGE THIS TO YOUR POSTGRES PASSWORD
HOST = 'localhost'
PORT = '5432'
DATABASE = 'logistics_db'

engine_url = f"postgresql://{USERNAME}:{PASSWORD}@{HOST}:{PORT}/{DATABASE}"

print("Connecting to PostgreSQL...")
# Create the SQLAlchemy engine
try:
    engine = create_engine(engine_url)
    
    # 2. Define file paths
    shipments_csv = 'data/raw/augmented_shipments.csv'
    events_csv = 'data/raw/transit_events.csv'

    print("Loading data from CSVs...")
    shipments_df = pd.read_csv(shipments_csv)
    events_df = pd.read_csv(events_csv)
    
    # 3. Write to PostgreSQL
    print("Writing data to SQL tables...")
    
    # Push shipments data
    shipments_df.to_sql('raw_shipments', engine, if_exists='replace', index=False)
    print(" - 'raw_shipments' table created successfully.")
    
    # Push events data
    events_df.to_sql('raw_transit_events', engine, if_exists='replace', index=False)
    print(" - 'raw_transit_events' table created successfully.")
    
    print("\nSuccess! All data ingested into PostgreSQL.")

except Exception as e:
    print(f"An error occurred: {e}")