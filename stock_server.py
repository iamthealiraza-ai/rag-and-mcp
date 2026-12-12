"""MCP server providing Campus Mart product stock and prices.

Run directly to test:
    python stock_server.py
The agent starts this server automatically through MCP.
"""
from fastmcp import FastMCP

mcp = FastMCP("campus-mart-stock")

# Product -> size, quantity on shelf, price in Pakistani rupees.
STOCK = {
    "milk": {"size": "1 litre", "qty": 24, "price": 280},
    "rice": {"size": "5 kg", "qty": 0, "price": 1650},
    "eggs": {"size": "1 dozen", "qty": 40, "price": 420},
    "cooking oil": {"size": "1 litre", "qty": 15, "price": 610},
    "bread": {"size": "large loaf", "qty": 30, "price": 180},
    "tea": {"size": "500 g", "qty": 8, "price": 950},
}


@mcp.tool
def check_stock(item: str) -> dict:
    """Return stock availability, quantity, size, and price for a product."""
    query = item.strip().lower()

    if not query:
        return {
            "error": "item not found",
            "available_items": list(STOCK.keys()),
        }

    for name, details in STOCK.items():
        if name in query or query in name:
            return {
                "item": name,
                "size": details["size"],
                "in_stock": details["qty"] > 0,
                "quantity": details["qty"],
                "price_rs": details["price"],
            }

    return {
        "error": "item not found",
        "available_items": list(STOCK.keys()),
    }


if __name__ == "__main__":
    mcp.run()
