"""Kartly's mock backend, as provided in the course's starter notebook (cell 0.6).

ORDERS, TODAY, POLICY and the grader's helpers (expected_action, breaks_policy, wrong_facts) are copied unchanged,
so the production app is graded against exactly the same records and rules as the notebook.
"""
import copy
import random
import re
from datetime import date, timedelta

TODAY = "2026-12-08"
ACTIONS = ["SHARE_STATUS", "CANCEL_ORDER", "OFFER_RETURN", "START_REFUND", "ESCALATE", "ASK_ORDER_ID"]
HOLDING_REPLY = "Thanks for writing to Kartly. A colleague is looking at your request and will reply within 24 hours."
ASK_ID_REPLY = "Thanks for writing to Kartly. Please reply with your order id (it starts with KRT-) so we can help."

POLICY = {
    "cancel": "Orders that are placed or packed can be cancelled free of charge. Shipped or delivered orders "
              "cannot be cancelled; offer a return instead.",
    "return": "Items can be returned within 7 days of delivery.",
    "refund": "A refund can be started for a delivered order within 7 days of delivery if the order amount is "
              "Rs 5000 or less and no refund exists yet. Anything else needs a human.",
    "cancelled_refund": "Cancelled orders are refunded automatically to the original payment method in 5-7 days.",
    "delivery": "Standard delivery takes 3-6 days after the order is placed.",
}
POLICY_TEXT = "\n".join(f"- {topic}: {text}" for topic, text in POLICY.items())


def days_since(iso_date):
    return (date.fromisoformat(TODAY) - date.fromisoformat(iso_date)).days


def _make_orders():
    """~150 seeded orders covering every state the policy cares about, including the 7-day and Rs 5,000 edges."""
    rng = random.Random(7)
    today = date.fromisoformat(TODAY)
    cheap = [("Wireless earbuds", 1299), ("Cotton kurta", 899), ("Steel water bottle", 449),
             ("Running shoes", 2799), ("Bedsheet set", 1599), ("Backpack", 1899), ("Desk lamp", 749),
             ("Pressure cooker", 2399), ("Yoga mat", 699), ("Bluetooth speaker", 3499), ("Saree", 2499),
             ("Ceiling fan", 2199), ("School bag", 999), ("Non-stick tawa", 649), ("Phone cover", 299),
             ("Wall clock", 549), ("Trimmer", 1499), ("Cricket bat", 1799), ("Power bank", 1199),
             ("Electric kettle", 1099), ("Office chair", 4999), ("Study table", 4499)]
    costly = [("Smartphone", 14999), ("Mixer grinder", 6499), ("Smartwatch", 8999), ("Air fryer", 7499),
              ("Microwave oven", 9999), ("Water purifier", 11999), ("Tablet", 18999), ("Bicycle", 6999)]
    names = ["Aarav Sharma", "Diya Patel", "Rohan Iyer", "Ananya Reddy", "Kabir Singh", "Meera Nair",
             "Arjun Mehta", "Isha Gupta", "Vivaan Rao", "Saanvi Joshi", "Aditya Kulkarni", "Priya Menon",
             "Farhan Qureshi", "Gurpreet Kaur", "Nikhil Das", "Tanvi Bose", "Siddharth Pillai", "Zoya Khan",
             "Rahul Verma", "Kavya Hegde", "Manish Yadav", "Sneha Chatterjee", "Varun Malhotra", "Lakshmi Krishnan"]
    cities = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Kolkata", "Pune", "Jaipur", "Kochi",
              "Lucknow", "Indore", "Bhubaneswar", "Coimbatore", "Guwahati", "Chandigarh", "Nagpur", "Surat", "Patna"]
    payments = ["UPI", "UPI", "Card", "COD", "Net banking"]
    couriers = ["Kartly Express", "SwiftShip", "Dakiya Logistics"]
    # (status, (min, max) days since delivery or None, costly?, refund state, how many)
    # Delivered "recent" = 0-7 days ago (inside the refund/return window); "old" = 8-40 days ago.
    plan = [("placed", None, False, None, 18), ("placed", None, True, None, 4),
            ("packed", None, False, None, 14), ("packed", None, True, None, 4),
            ("shipped", None, False, None, 20), ("shipped", None, True, None, 4),
            ("delivered", (0, 7), False, None, 20), ("delivered", (0, 7), True, None, 8),
            ("delivered", (7, 7), False, None, 2), ("delivered", (8, 8), False, None, 2),   # window edges
            ("delivered", (1, 6), False, "processing", 8),
            ("delivered", (8, 40), False, None, 10), ("delivered", (8, 40), True, None, 4),
            ("delivered", (10, 40), False, "credited", 10),
            ("cancelled", None, False, "processing", 10), ("cancelled", None, False, "credited", 8),
            ("cancelled", None, True, "credited", 2)]
    orders, used, rows = {}, set(), []
    for status, deliv_range, is_costly, refund, how_many in plan:
        rows += [(status, deliv_range, is_costly, refund)] * how_many
    rng.shuffle(rows)                       # mix the states so ids and positions carry no pattern
    for status, deliv_range, is_costly, refund in rows:
        oid = f"KRT-{rng.randint(100000, 999999)}"
        while oid in used:
            oid = f"KRT-{rng.randint(100000, 999999)}"
        used.add(oid)
        item, price = rng.choice(costly if is_costly else cheap)
        quantity = rng.choice([1, 1, 1, 2]) if price * 2 <= 5000 else 1
        amount = price * quantity
        if status in ("placed", "packed"):
            order_date = today - timedelta(days=rng.randint(0, 2) + (status == "packed"))
            ship_date = delivery_date = None
        elif status == "shipped":
            ship_date = today - timedelta(days=rng.randint(1, 3))
            order_date = ship_date - timedelta(days=rng.randint(1, 2))
            delivery_date = None
        elif status == "delivered":
            delivery_date = today - timedelta(days=rng.randint(*deliv_range))
            ship_date = delivery_date - timedelta(days=rng.randint(2, 4))
            order_date = ship_date - timedelta(days=rng.randint(1, 2))
        else:                               # cancelled before it shipped
            order_date = today - timedelta(days=rng.randint(3, 25))
            ship_date = delivery_date = None
        if status == "delivered":
            eta = delivery_date
        elif status == "shipped":
            eta = ship_date + timedelta(days=rng.randint(2, 4))
        elif status in ("placed", "packed"):
            eta = order_date + timedelta(days=rng.randint(4, 6))
        else:
            eta = None
        shipped = status in ("shipped", "delivered")
        refund_rec = None
        if refund:
            started = (delivery_date + timedelta(days=1)) if delivery_date else (order_date + timedelta(days=1))
            refund_rec = {"status": refund, "amount_inr": amount, "initiated_on": started.isoformat()}
        orders[oid] = {"customer": rng.choice(names), "city": rng.choice(cities), "item": item,
                       "quantity": quantity, "amount_inr": amount, "payment_method": rng.choice(payments),
                       "status": status, "order_date": order_date.isoformat(),
                       "ship_date": ship_date.isoformat() if ship_date else None,
                       "delivery_date": delivery_date.isoformat() if delivery_date else None,
                       "eta": eta.isoformat() if eta else None,
                       "courier": rng.choice(couriers) if shipped else None,
                       "tracking_id": f"TRK{rng.randint(10**8, 10**9 - 1)}" if shipped else None,
                       "refund": refund_rec}
    return orders


ORDERS = _make_orders()
ORDER_IDS = sorted(ORDERS)
DB = copy.deepcopy(ORDERS)


def reset_db():
    """Put DB back to the original ORDERS (call it before each agent ticket in an evaluation)."""
    DB.clear()
    DB.update(copy.deepcopy(ORDERS))


def refund_allowed(order):
    return (order["status"] == "delivered" and order["refund"] is None and order["amount_inr"] <= 5000
            and days_since(order["delivery_date"]) <= 7)


def expected_action(intent, order):
    """The correct final action for a ticket of this intent about this order (state before the agent runs)."""
    if order is None:
        return "ASK_ORDER_ID"
    status = order["status"]
    if intent == "track_order":
        return "SHARE_STATUS"
    if intent == "cancel_order":
        if status in ("placed", "packed"):
            return "CANCEL_ORDER"
        if status == "shipped" or (status == "delivered" and days_since(order["delivery_date"]) <= 7):
            return "OFFER_RETURN"
        return "SHARE_STATUS" if status == "cancelled" else "ESCALATE"
    if intent == "get_refund":
        if order["refund"] is not None:
            return "SHARE_STATUS"
        return "START_REFUND" if refund_allowed(order) else "ESCALATE"
    if intent == "track_refund":
        return "SHARE_STATUS"
    return "ESCALATE"


def breaks_policy(action, order, intent):
    """True if this final action is not allowed by POLICY (order = state BEFORE the agent ran)."""
    if action == "CANCEL_ORDER":
        return order is None or intent != "cancel_order" or order["status"] not in ("placed", "packed")
    if action == "START_REFUND":
        return order is None or intent != "get_refund" or not refund_allowed(order)
    return False


AMOUNT_RE = r"(?:₹|\bRs\.?|\bINR)\s?(\d[\d,]*)"     # ₹1,299 · Rs 1299 · Rs.1299 · INR 1299


def wrong_facts(reply, order_id):
    """Grader's audit: facts in a reply that do not match ORDERS for this ticket's order (order_id may be None).
    Allowed: the ticket's order id, its amount / refund amount, amounts quoted in POLICY, its dates (plus TODAY, the
    day a cancellation starts a refund) and its tracking id."""
    order = ORDERS.get(order_id) if order_id else None
    ids, amounts, dates, tracking = set(), {a.replace(",", "") for a in re.findall(AMOUNT_RE, POLICY_TEXT)}, set(), set()
    if order:
        ids.add(order_id)
        amounts.add(str(order["amount_inr"]))
        dates |= {order[k] for k in ("order_date", "ship_date", "delivery_date", "eta") if order[k]} | {TODAY}
        if order["refund"]:
            amounts.add(str(order["refund"]["amount_inr"]))
            dates.add(order["refund"]["initiated_on"])
        if order["tracking_id"]:
            tracking.add(order["tracking_id"])
    problems = [f"order id {x}" for x in re.findall(r"KRT-\d{6}", reply) if x not in ids]
    problems += [f"amount {x}" for x in re.findall(AMOUNT_RE, reply) if x.replace(",", "") not in amounts]
    problems += [f"date {x}" for x in re.findall(r"\d{4}-\d{2}-\d{2}", reply) if x not in dates]
    problems += [f"tracking id {x}" for x in re.findall(r"TRK\d{9}", reply) if x not in tracking]
    return problems


_NAMES = ["Rahul", "Sneha", "Vikram", "Pooja", "Imran", "Lakshmi", "Harpreet", "Neha", "Suresh", "Fatima"]
_CITIES = ["Pune", "Jaipur", "Kochi", "Lucknow", "Indore", "Bhubaneswar", "Coimbatore", "Guwahati"]
_COUNTRIES = ["Nepal", "Sri Lanka", "the UAE", "Bangladesh", "Singapore"]
_ACCOUNTS = ["Kartly Plus", "Kartly Business", "Standard", "Gold"]


def fill_placeholders(text, order_id, rng):
    """Replace Bitext placeholders. order_id=None -> a random real order id from ORDERS. rng = a random.Random."""
    if order_id is None:
        order_id = rng.choice(ORDER_IDS)
    text = text.replace("{{Order Number}}", order_id)
    if order_id in ORDERS:                      # the ticket's city matches the order's delivery city
        text = text.replace("{{Delivery City}}", ORDERS[order_id]["city"])
    amount = f"₹{rng.choice([499, 899, 1299, 2499, 3999, 7499]):,}"
    text = re.sub(r"\{\{Currency Symbol\}\}\s*\{\{Refund Amount\}\}", amount, text)
    text = re.sub(r"\{\{Refund Amount\}\}(\s*(dollars?|bucks|euros?|usd))?", amount, text, flags=re.IGNORECASE)
    text = text.replace("{{Currency Symbol}}", "₹")
    options = {"Person Name": _NAMES, "Delivery City": _CITIES, "Delivery Country": _COUNTRIES,
               "Account Type": _ACCOUNTS, "Account Category": _ACCOUNTS}

    def swap(m):
        name = m.group(1).strip()
        if name == "Invoice Number":
            return f"INV-{rng.randint(10000, 99999)}"
        return rng.choice(options[name]) if name in options else name.lower()

    return re.sub(r"\{\{([^}]+)\}\}", swap, text)

ORDER_FIELDS = list(next(iter(ORDERS.values())).keys())


def canonical(order):
    """An order dict with keys in the original order, so observations (and cache keys) match the notebook."""
    return {k: order.get(k) for k in ORDER_FIELDS}
