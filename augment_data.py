import pandas as pd
import numpy as np
import random
from datetime import timedelta

# 1. Load the real Olist Data (Make sure the path matches your setup)
print("Loading Olist Orders...")
orders_df = pd.read_csv('data/raw/olist_orders_dataset.csv')

# Drop rows where essential timestamps are missing to keep our baseline clean
orders_df = orders_df.dropna(subset=['order_purchase_timestamp', 'order_estimated_delivery_date'])

# Convert to datetime
orders_df['order_purchase_timestamp'] = pd.to_datetime(orders_df['order_purchase_timestamp'])
orders_df['order_estimated_delivery_date'] = pd.to_datetime(orders_df['order_estimated_delivery_date'])
orders_df['order_delivered_customer_date'] = pd.to_datetime(orders_df['order_delivered_customer_date'])

# 2. Generate Synthetic Carriers
print("Generating Carriers...")
carriers = ['FedEx', 'UPS', 'DHL', 'XPO Logistics', 'Maersk', 'Local Freight Co']
orders_df['carrier_name'] = np.random.choice(carriers, size=len(orders_df))

# 3. Augment: Inject Synthetic Delay Flags (Target Variable for ML)
# We will define a shipment as "delayed" if it arrived after the estimate
orders_df['is_delayed'] = orders_df['order_delivered_customer_date'] > orders_df['order_estimated_delivery_date']

# 4. Generate Transit Logs (The "Messy" Data for the Agent to query)
print("Generating Transit Logs...")
logs = []
delay_reasons = ['Weather - Port Congestion', 'Truck Breakdown', 'Customs Hold', 'Missing Paperwork', 'Driver Shortage']

# For speed during testing, let's just generate logs for a sample of 5,000 orders
sample_orders = orders_df.sample(5000)

for _, row in sample_orders.iterrows():
    order_id = row['order_id']
    start_time = row['order_purchase_timestamp']
    
    # Event 1: Picked up
    logs.append({
        'order_id': order_id,
        'event_timestamp': start_time + timedelta(hours=random.randint(2, 24)),
        'status': 'Picked Up',
        'notes': 'Scanned at origin facility.',
        'risk_flag': 0
    })
    
    # Event 2: In Transit
    logs.append({
        'order_id': order_id,
        'event_timestamp': start_time + timedelta(days=random.randint(1, 3)),
        'status': 'In Transit',
        'notes': 'Departed hub.',
        'risk_flag': 0
    })
    
    # Event 3: Injecting the Delay Reason if applicable
    if row['is_delayed']:
        logs.append({
            'order_id': order_id,
            'event_timestamp': start_time + timedelta(days=random.randint(3, 5)),
            'status': 'Exception',
            'notes': random.choice(delay_reasons),
            'risk_flag': 1 # High risk!
        })

transit_logs_df = pd.DataFrame(logs)

# 5. Save the Augmented Data
print("Saving Augmented Data...")
orders_df.to_csv('data/raw/augmented_shipments.csv', index=False)
transit_logs_df.to_csv('data/raw/transit_events.csv', index=False)
print("Done! You now have a logistics database ready for dbt.")