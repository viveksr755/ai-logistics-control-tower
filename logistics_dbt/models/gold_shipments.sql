{{ config(materialized='table') }}

-- 1. Find the absolute latest tracking event for every shipment
WITH latest_events AS (
    SELECT 
        order_id,
        status AS current_status,
        notes AS latest_notes,
        risk_flag,
        -- This window function sorts events by time and assigns a '1' to the newest event
        ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY event_timestamp DESC) as rn
    FROM raw_transit_events
)

-- 2. Join that latest event back to our main shipments table
SELECT 
    s.order_id,
    s.order_purchase_timestamp,
    s.order_estimated_delivery_date,
    s.carrier_name,
    s.is_delayed,
    e.current_status,
    e.latest_notes,
    COALESCE(e.risk_flag, 0) AS risk_flag  -- If there's no event, assume risk is 0
FROM raw_shipments s
LEFT JOIN latest_events e 
    ON s.order_id = e.order_id 
    AND e.rn = 1