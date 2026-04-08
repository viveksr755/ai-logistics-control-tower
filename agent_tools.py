import os
import requests
import pandas as pd
from sqlalchemy import create_engine
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()

# Database Connection setup
USERNAME = 'postgres'
PASSWORD = 'password' # <-- CHANGE THIS
HOST = 'localhost'
PORT = '5432'
DATABASE = 'logistics_db'
engine_url = f"postgresql://{USERNAME}:{PASSWORD}@{HOST}:{PORT}/{DATABASE}"
engine = create_engine(engine_url)

# ---------------------------------------------------------
# TOOL 1: The Database Query Tool
# ---------------------------------------------------------
# ---------------------------------------------------------
# TOOL 1: The Database Query Tool
# ---------------------------------------------------------
@tool
def get_shipment_details(order_id: str) -> str:
    """
    Use this tool to look up the details of a specific shipment using its order_id.
    It returns the carrier name, the risk flag, and the estimated transit days.
    """
    # 1. SANITIZE: Strip out any accidental quotes the LLM passed
    clean_order_id = order_id.strip("'\"")
    
    # 2. LOG: Print to the terminal so we can see what the LLM is doing
    print(f"\n[DEBUG TOOL 1] Executing SQL for order_id: {clean_order_id}")
    
    try:
        query = f"""
            SELECT 
                carrier_name, 
                risk_flag, 
                (CAST(order_estimated_delivery_date AS TIMESTAMP) - CAST(order_purchase_timestamp AS TIMESTAMP)) as transit_interval
            FROM gold_shipments 
            WHERE order_id = '{clean_order_id}'
        """
        df = pd.read_sql(query, engine)
        
        if df.empty:
            print("[DEBUG TOOL 1] Result: No rows found in database.")
            return f"Shipment '{clean_order_id}' not found in database."
        
        # Convert PostgreSQL interval to integer days
        transit_days = df['transit_interval'].dt.days.iloc[0]
        
        data = {
            "carrier_name": df['carrier_name'].iloc[0],
            "risk_flag": int(df['risk_flag'].iloc[0]),
            "est_transit_days": int(transit_days)
        }
        
        print(f"[DEBUG TOOL 1] Result: {data}")
        return f"Shipment Found: {data}"
        
    except Exception as e:
        print(f"[DEBUG TOOL 1] SQL ERROR: {str(e)}")
        return f"Database query failed: {str(e)}"

# ---------------------------------------------------------
# TOOL 2: The ML Prediction Tool
# ---------------------------------------------------------
@tool
def predict_shipment_delay(carrier_name: str, risk_flag: int, est_transit_days: int) -> str:
    """
    Use this tool to predict if a shipment will be delayed. 
    You MUST provide the carrier_name, risk_flag, and est_transit_days.
    """
    try:
        # This points to your running FastAPI server!
        url = "http://127.0.0.1:8000/predict"
        
        payload = {
            "carrier_name": carrier_name,
            "risk_flag": risk_flag,
            "est_transit_days": est_transit_days
        }
        
        response = requests.post(url, json=payload)
        if response.status_code == 200:
            result = response.json()
            prob = result['delay_probability'] * 100
            status = "DELAYED" if result['is_delayed'] else "ON TIME"
            return f"Prediction: {status} (Probability of delay: {prob:.2f}%)"
        else:
            return f"API Error: {response.text}"
    except Exception as e:
        return f"Failed to connect to ML Model: {str(e)}"