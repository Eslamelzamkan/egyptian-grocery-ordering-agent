-- Migration: 03_demo_cart_and_orders.sql
-- WhatsApp Grocery Ordering Demo: Sessions, Cart Items, and Completed Orders

-- Ensure integer identifier on products for integer-based tool calling
ALTER TABLE products 
ADD COLUMN IF NOT EXISTS product_numeric_id BIGSERIAL UNIQUE;

CREATE INDEX IF NOT EXISTS idx_products_numeric_id ON products(product_numeric_id);

CREATE TABLE IF NOT EXISTS demo_sessions (
    session_id UUID PRIMARY KEY,
    customer_name TEXT,
    status TEXT DEFAULT 'active',
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS demo_cart_items (
    session_id UUID REFERENCES demo_sessions(session_id) ON DELETE CASCADE,
    product_id BIGINT,
    product_name TEXT,
    qty INT CHECK (qty > 0),
    unit_price NUMERIC(10,2),
    PRIMARY KEY (session_id, product_id)
);

CREATE TABLE IF NOT EXISTS demo_orders (
    order_id SERIAL PRIMARY KEY,
    session_id UUID,
    total_price NUMERIC(10,2),
    items_json JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Index for session queries
CREATE INDEX IF NOT EXISTS idx_demo_cart_items_session ON demo_cart_items(session_id);
CREATE INDEX IF NOT EXISTS idx_demo_orders_session ON demo_orders(session_id);
