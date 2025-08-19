import re

# This function checks if a string looks like a date.
def is_valid_date(date_string):
    """Checks if the date string is in 'YYYY-MM-DD' format."""
    return bool(re.match(r'\d{4}-\d{2}-\d{2}', date_string))

# This function checks if the line item totals add up to the overall total.
def check_line_item_sum(line_items, total_amount):
    """Checks if the sum of line item totals equals the overall total."""
    try:
        calculated_total = sum(item.get("total", 0) for item in line_items)
        # We use a small tolerance for floating-point numbers.
        return abs(calculated_total - total_amount) < 0.01
    except (TypeError, ValueError):
        return False

# This function checks if a string looks like a valid email.
def is_valid_email(email_string):
    """Checks if the string is a valid email address."""
    email_regex = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(email_regex, email_string))