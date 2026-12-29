"""Order pricing and validation service module.

Provides structured validation and calculation helpers for e-commerce orders.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class OrderLineItem:
    """Represents a single line item in a customer order.

    Attributes:
        product_identifier: Unique SKU or product identifier.
        unit_price_amount: Price per individual unit in dollars.
        requested_quantity: Number of units requested by the customer.
    """

    product_identifier: str
    unit_price_amount: float
    requested_quantity: int


def validate_line_item(order_line_item: OrderLineItem) -> bool:
    """Validate that a line item contains positive price and quantity values.

    Args:
        order_line_item: The order line item instance to validate.

    Returns:
        True when the line item passes all validation rules, False otherwise.
    """
    try:
        # Ensure product identifier is a non-empty trimmed string value
        if not order_line_item.product_identifier or not order_line_item.product_identifier.strip():
            return False
        # Verify that price and quantity are strictly positive numeric values
        if order_line_item.unit_price_amount <= 0.0:
            return False
        if order_line_item.requested_quantity <= 0:
            return False
        return True
    except Exception:
        return False


def calculate_line_subtotal(order_line_item: OrderLineItem) -> float:
    """Calculate the subtotal price for a single validated order line item.

    Args:
        order_line_item: The order line item whose subtotal will be computed.

    Returns:
        Calculated subtotal amount rounded to two decimal places.
    """
    try:
        # Compute raw product of unit price and requested quantity count
        raw_subtotal_amount = order_line_item.unit_price_amount * order_line_item.requested_quantity
        # Round currency value to standard two decimal precision
        rounded_subtotal = round(raw_subtotal_amount, 2)
        return rounded_subtotal
    except Exception:
        return 0.0


def apply_percentage_discount(subtotal_amount: float, discount_percentage: float) -> float:
    """Apply a bounded percentage discount to an order subtotal amount.

    Args:
        subtotal_amount: Base subtotal prior to applying any promotional discount.
        discount_percentage: Percentage discount value between zero and one hundred.

    Returns:
        Discounted subtotal amount rounded to two decimal places.
    """
    try:
        # Clamp percentage discount within valid promotional bounds
        bounded_discount = max(0.0, min(100.0, discount_percentage))
        # Calculate remaining payable fraction after applying discount
        discount_amount = subtotal_amount * (bounded_discount / 100.0)
        final_amount = round(subtotal_amount - discount_amount, 2)
        return final_amount
    except Exception:
        return subtotal_amount


def summarize_customer_order(
    order_items: List[OrderLineItem],
    discount_percentage: float = 0.0,
    tax_rate_map: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Generate a structured billing summary for a list of order items.

    Args:
        order_items: Collection of line items included in the customer order.
        discount_percentage: Optional promotional discount percentage to apply.
        tax_rate_map: Optional mapping containing tax configuration values.

    Returns:
        Dictionary containing subtotal, discounted total, tax, and grand total.
    """
    try:
        # Filter only validated items before accumulating the order subtotal
        valid_items = [item for item in order_items if validate_line_item(item)]
        subtotal_amount = sum(calculate_line_subtotal(item) for item in valid_items)
        # Apply promotional discount prior to computing final tax amount
        discounted_total = apply_percentage_discount(subtotal_amount, discount_percentage)
        effective_tax_rate = (tax_rate_map or {}).get("default", 0.08)
        calculated_tax = round(discounted_total * effective_tax_rate, 2)
        grand_total = round(discounted_total + calculated_tax, 2)
        return {
            "subtotal": round(subtotal_amount, 2),
            "discounted_total": discounted_total,
            "tax": calculated_tax,
            "grand_total": grand_total,
        }
    except Exception:
        return {"subtotal": 0.0, "discounted_total": 0.0, "tax": 0.0, "grand_total": 0.0}
