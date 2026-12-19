"""NoorMart catalogue: branches, suppliers and ~600 grocery SKUs.

Everything here is fictional. Brand names are invented so no real trademark is
used; product types and pack sizes follow what a Pakistani supermarket stocks.
"""
from __future__ import annotations

import numpy as np

BRANCHES = [
    # code, name, city, size factor (relative footfall), opened
    ("LHR-G", "NoorMart Gulberg", "Lahore", 1.35),
    ("LHR-J", "NoorMart Johar Town", "Lahore", 1.05),
    ("KHI-C", "NoorMart Clifton", "Karachi", 1.25),
    ("KHI-G", "NoorMart Gulshan", "Karachi", 1.10),
    ("ISB-F", "NoorMart F-10", "Islamabad", 0.90),
    ("FSD-D", "NoorMart D Ground", "Faisalabad", 0.75),
]

# Monthly mean temperature (°C, Jan..Dec) per city — used for weather-driven demand.
CITY_TEMP = {
    "Lahore":     [13, 16, 21, 27, 32, 34, 32, 31, 29, 25, 19, 14],
    "Karachi":    [19, 21, 25, 28, 31, 32, 31, 30, 29, 28, 24, 20],
    "Islamabad":  [10, 12, 17, 22, 28, 31, 30, 28, 26, 21, 15, 11],
    "Faisalabad": [13, 16, 21, 28, 33, 35, 33, 32, 30, 25, 19, 14],
}

SUPPLIERS = [
    # code, name, lead days, reliability (prob. an order arrives on time)
    ("SUP-DAIRY", "Fresh Valley Distributors", 1, 0.96),
    ("SUP-STAPLE", "Indus Staples Trading", 3, 0.92),
    ("SUP-BEV", "Coolstream Beverages", 2, 0.90),
    ("SUP-SNACK", "Crunchline Foods", 3, 0.88),
    ("SUP-HOME", "Spotless Home Products", 4, 0.93),
    ("SUP-CARE", "Glow Personal Care", 4, 0.91),
    ("SUP-FROZEN", "Polar Foods", 2, 0.89),
    ("SUP-BAKERY", "Golden Crust Bakers", 1, 0.95),
]

# category -> (supplier, aisle, shelf-life days, seasonality, ramadan, eid_fitr, eid_adha, elasticity)
# seasonality: +ve = sells more when hot, -ve = sells more when cold (per 10 °C above 22 °C)
CATEGORIES = {
    "Dairy":            ("SUP-DAIRY", 1, 5, 0.00, 1.10, 1.45, 1.10, 1.1),
    "Eggs & Bread":     ("SUP-BAKERY", 1, 4, -0.08, 1.05, 1.15, 1.00, 0.9),
    "Atta & Rice":      ("SUP-STAPLE", 2, 180, 0.00, 1.25, 1.20, 1.15, 0.7),
    "Cooking Oil & Ghee": ("SUP-STAPLE", 2, 365, 0.00, 1.45, 1.20, 1.35, 0.9),
    "Pulses & Besan":   ("SUP-STAPLE", 2, 365, -0.05, 1.70, 1.10, 1.05, 0.8),
    "Sugar & Salt":     ("SUP-STAPLE", 2, 365, 0.00, 1.35, 1.40, 1.10, 0.6),
    "Spices":           ("SUP-STAPLE", 3, 365, 0.00, 1.20, 1.15, 1.80, 0.9),
    "Tea & Coffee":     ("SUP-STAPLE", 3, 365, -0.25, 0.85, 1.20, 1.00, 1.0),
    "Soft Drinks":      ("SUP-BEV", 4, 180, 0.55, 1.35, 1.60, 1.40, 1.6),
    "Juices & Sharbat": ("SUP-BEV", 4, 120, 0.35, 2.20, 1.30, 1.10, 1.4),
    "Water":            ("SUP-BEV", 4, 365, 0.45, 1.15, 1.20, 1.15, 1.0),
    "Biscuits":         ("SUP-SNACK", 5, 180, -0.05, 1.10, 1.25, 1.00, 1.5),
    "Chips & Nimko":    ("SUP-SNACK", 5, 90, 0.05, 1.30, 1.30, 1.15, 1.7),
    "Chocolates & Sweets": ("SUP-SNACK", 5, 240, -0.20, 1.00, 1.70, 1.20, 1.8),
    "Dates & Dry Fruit": ("SUP-SNACK", 6, 240, -0.30, 3.20, 1.40, 1.10, 1.2),
    "Vermicelli & Desserts": ("SUP-STAPLE", 6, 365, -0.10, 1.40, 3.20, 1.30, 1.1),
    "Frozen Food":      ("SUP-FROZEN", 7, 120, 0.05, 1.55, 1.10, 1.05, 1.3),
    "Ice Cream":        ("SUP-FROZEN", 7, 180, 0.90, 0.80, 1.40, 1.20, 1.5),
    "Detergents":       ("SUP-HOME", 8, 720, 0.00, 1.00, 1.15, 1.10, 1.0),
    "Cleaning":         ("SUP-HOME", 8, 720, 0.00, 0.95, 1.35, 1.25, 1.0),
    "Tissues & Paper":  ("SUP-HOME", 8, 720, 0.00, 1.05, 1.25, 1.20, 1.1),
    "Shampoo & Soap":   ("SUP-CARE", 9, 720, 0.10, 0.95, 1.25, 1.05, 1.2),
    "Oral & Skin Care": ("SUP-CARE", 9, 720, 0.05, 0.95, 1.20, 1.05, 1.1),
    "Baby Care":        ("SUP-CARE", 10, 540, 0.00, 1.00, 1.05, 1.00, 0.7),
}

# category -> list of (product, [(size, base price Rs, popularity)])
PRODUCTS = {
    "Dairy": [("Fresh Milk", [("1 L", 260, 9.0), ("500 ml", 140, 4.0)]),
              ("UHT Milk", [("1 L", 290, 7.0), ("250 ml", 85, 3.0)]),
              ("Yogurt", [("1 kg", 300, 6.0), ("500 g", 165, 3.5)]),
              ("Butter", [("200 g", 520, 1.8)]), ("Cheddar Cheese", [("200 g", 690, 1.0)]),
              ("Cream", [("200 ml", 260, 1.4)]), ("Lassi", [("1 L", 240, 1.6)])],
    "Eggs & Bread": [("Eggs", [("Dozen", 420, 7.5), ("30 tray", 1020, 2.0)]),
                     ("Sandwich Bread", [("Large", 230, 6.0), ("Small", 130, 3.0)]),
                     ("Bran Bread", [("Large", 280, 1.4)]), ("Rusk", [("400 g", 330, 2.2)]),
                     ("Bun Pack", [("6 pcs", 180, 1.8)])],
    "Atta & Rice": [("Chakki Atta", [("10 kg", 1450, 5.0), ("5 kg", 760, 3.5)]),
                    ("Fine Atta", [("10 kg", 1500, 2.5)]),
                    ("Basmati Rice", [("5 kg", 2250, 2.6), ("1 kg", 470, 3.0)]),
                    ("Sella Rice", [("5 kg", 2050, 2.0)]), ("Maida", [("1 kg", 170, 1.6)]),
                    ("Suji", [("1 kg", 190, 1.2)])],
    "Cooking Oil & Ghee": [("Cooking Oil", [("5 L", 2800, 2.4), ("1 L", 580, 4.0)]),
                           ("Banaspati Ghee", [("5 kg", 2700, 1.8), ("1 kg", 560, 3.2)]),
                           ("Canola Oil", [("3 L", 1850, 1.2)]),
                           ("Olive Oil", [("500 ml", 1650, 0.4)]), ("Desi Ghee", [("1 kg", 2600, 0.6)])],
    "Pulses & Besan": [("Daal Chana", [("1 kg", 290, 2.4)]), ("Daal Masoor", [("1 kg", 330, 2.2)]),
                       ("Daal Moong", [("1 kg", 350, 1.9)]), ("Daal Mash", [("1 kg", 480, 1.4)]),
                       ("White Chickpeas", [("1 kg", 420, 1.6)]), ("Besan", [("1 kg", 310, 2.0)])],
    "Sugar & Salt": [("Sugar", [("5 kg", 760, 3.0), ("1 kg", 155, 5.0)]),
                     ("Iodised Salt", [("800 g", 60, 3.0)]), ("Brown Sugar", [("1 kg", 260, 0.6)])],
    "Spices": [("Red Chilli Powder", [("200 g", 310, 2.4)]), ("Turmeric", [("200 g", 220, 1.8)]),
               ("Garam Masala", [("100 g", 260, 1.5)]), ("Biryani Masala", [("50 g", 120, 3.2)]),
               ("Karahi Masala", [("50 g", 120, 2.4)]), ("Nihari Masala", [("60 g", 125, 1.6)]),
               ("Tikka Masala", [("50 g", 120, 1.8)]), ("Cumin Seeds", [("100 g", 270, 1.2)]),
               ("Ginger Garlic Paste", [("320 g", 290, 1.7)]), ("Ketchup", [("800 g", 450, 2.6)]),
               ("Mayonnaise", [("500 ml", 520, 1.8)]), ("Chilli Sauce", [("300 g", 260, 1.2)])],
    "Tea & Coffee": [("Black Tea", [("950 g", 1950, 3.4), ("475 g", 1000, 2.6), ("190 g", 420, 2.2)]),
                     ("Green Tea", [("30 bags", 330, 1.2)]), ("Instant Coffee", [("100 g", 1350, 0.8)]),
                     ("Tea Whitener", [("1 kg", 1100, 1.2)])],
    "Soft Drinks": [("Cola", [("1.5 L", 210, 6.0), ("2.25 L", 290, 4.5), ("345 ml", 100, 4.0)]),
                    ("Lemon Lime Soda", [("1.5 L", 210, 3.6), ("345 ml", 100, 2.4)]),
                    ("Orange Soda", [("1.5 L", 210, 2.4)]), ("Energy Drink", [("250 ml", 260, 1.6)]),
                    ("Malt Drink", [("250 ml", 110, 1.1)])],
    "Juices & Sharbat": [("Mango Nectar", [("1 L", 330, 2.4), ("200 ml", 70, 4.0)]),
                         ("Apple Juice", [("1 L", 340, 1.4)]), ("Rose Sharbat", [("800 ml", 470, 1.8)]),
                         ("Lemon Squash", [("800 ml", 420, 1.0)]), ("Tang-style Powder", [("750 g", 850, 1.5)])],
    "Water": [("Mineral Water", [("1.5 L", 110, 7.0), ("500 ml", 60, 5.0), ("19 L", 380, 1.4)])],
    "Biscuits": [("Butter Cookies", [("Family", 270, 3.0)]), ("Cream Biscuits", [("Ticky pack", 60, 5.0), ("Family", 250, 2.4)]),
                 ("Digestive", [("Family", 290, 1.8)]), ("Cake Rusk", [("Box", 420, 1.4)]),
                 ("Wafers", [("Pack", 140, 2.8)]), ("Salted Crackers", [("Family", 220, 1.8)])],
    "Chips & Nimko": [("Potato Chips", [("Large", 150, 5.2), ("Small", 50, 6.0)]),
                      ("Nimko Mix", [("400 g", 420, 2.8)]), ("Popcorn", [("Pack", 90, 2.0)]),
                      ("Corn Puffs", [("Large", 130, 2.6)]), ("Salted Peanuts", [("150 g", 220, 1.4)])],
    "Chocolates & Sweets": [("Milk Chocolate", [("Large", 450, 2.0), ("Small", 120, 3.4)]),
                            ("Chocolate Wafer Bar", [("Single", 80, 3.0)]), ("Toffees", [("Jar", 520, 1.2)]),
                            ("Gift Box Chocolates", [("Box", 2200, 0.5)]), ("Chewing Gum", [("Pack", 30, 2.4)])],
    "Dates & Dry Fruit": [("Dates", [("1 kg", 1300, 2.0), ("500 g", 700, 2.4)]),
                          ("Almonds", [("250 g", 1150, 1.2)]), ("Cashews", [("250 g", 1450, 0.8)]),
                          ("Raisins", [("250 g", 450, 1.0)]), ("Walnuts", [("250 g", 1250, 0.6)])],
    "Vermicelli & Desserts": [("Vermicelli", [("150 g", 120, 1.8)]), ("Custard Powder", [("300 g", 290, 1.6)]),
                              ("Kheer Mix", [("155 g", 230, 1.2)]), ("Jelly", [("80 g", 110, 1.4)]),
                              ("Falooda Mix", [("200 g", 260, 0.8)])],
    "Frozen Food": [("Chicken Nuggets", [("1 kg", 1650, 2.2), ("500 g", 900, 1.8)]),
                    ("Seekh Kabab", [("Pack", 1050, 1.6)]), ("Samosa", [("24 pcs", 950, 2.2)]),
                    ("Spring Rolls", [("12 pcs", 780, 1.6)]), ("Paratha", [("20 pcs", 920, 3.0)]),
                    ("Frozen Peas", [("1 kg", 520, 1.0)]), ("French Fries", [("1 kg", 780, 1.4)])],
    "Ice Cream": [("Vanilla Tub", [("1.4 L", 1150, 1.6)]), ("Chocolate Tub", [("1.4 L", 1150, 1.4)]),
                  ("Kulfa Cone", [("Single", 150, 3.0)]), ("Ice Lolly", [("Single", 60, 3.4)])],
    "Detergents": [("Washing Powder", [("1 kg", 620, 3.0), ("3 kg", 1750, 1.6)]),
                   ("Liquid Detergent", [("1 L", 780, 1.4)]), ("Dishwash Bar", [("Pack", 140, 3.0)]),
                   ("Dishwash Liquid", [("500 ml", 360, 2.0)]), ("Fabric Softener", [("1 L", 620, 0.8)])],
    "Cleaning": [("Floor Cleaner", [("1 L", 520, 1.8)]), ("Toilet Cleaner", [("500 ml", 380, 1.8)]),
                 ("Glass Cleaner", [("500 ml", 360, 0.8)]), ("Bleach", [("1 L", 280, 1.0)]),
                 ("Insect Spray", [("400 ml", 690, 1.4)]), ("Garbage Bags", [("Roll", 290, 1.6)])],
    "Tissues & Paper": [("Facial Tissue", [("Box", 220, 3.0)]), ("Toilet Roll", [("4 rolls", 420, 2.6)]),
                        ("Kitchen Roll", [("2 rolls", 360, 1.6)]), ("Wet Wipes", [("Pack", 280, 1.4)])],
    "Shampoo & Soap": [("Bath Soap", [("Single", 120, 5.0), ("3 pack", 340, 2.0)]),
                       ("Shampoo", [("360 ml", 780, 2.4), ("185 ml", 420, 2.0)]),
                       ("Hand Wash", [("250 ml", 330, 1.8)]), ("Body Wash", [("250 ml", 650, 0.8)])],
    "Oral & Skin Care": [("Toothpaste", [("Large", 340, 3.2)]), ("Toothbrush", [("Single", 180, 1.6)]),
                         ("Face Wash", [("100 ml", 520, 1.4)]), ("Moisturiser", [("100 ml", 620, 1.0)]),
                         ("Sunscreen", [("60 ml", 980, 0.6)]), ("Hair Oil", [("200 ml", 420, 1.4)])],
    "Baby Care": [("Diapers", [("Medium 40", 2900, 1.8), ("Large 36", 2950, 1.6)]),
                  ("Baby Formula", [("400 g", 2600, 1.0)]), ("Baby Wipes", [("Pack", 380, 1.4)]),
                  ("Baby Cereal", [("175 g", 650, 0.8)])],
}

# Invented brands; each product gets 1–3 of them with a price tier.
BRANDS = [("Noor Select", 0.88), ("Sunfield", 1.00), ("Royal Crest", 1.12), ("Pak Harvest", 0.96),
          ("Silver Leaf", 1.05), ("Kashmir Valley", 1.08), ("Desi Gold", 1.00), ("Zest", 1.02)]


def build_skus(seed: int = 7):
    """Return a list of SKU dicts (~600)."""
    rng = np.random.default_rng(seed)
    skus = []
    for cat, items in PRODUCTS.items():
        supplier, aisle, life, *_ = CATEGORIES[cat]
        for product, sizes in items:
            n_brands = 4 if sum(p for _, _, p in sizes) > 5 else int(rng.choice([2, 3, 4], p=[0.3, 0.45, 0.25]))
            brand_idx = rng.choice(len(BRANDS), size=n_brands, replace=False)
            shares = rng.dirichlet(np.full(n_brands, 2.0))
            for b, share in zip(brand_idx, shares):
                brand, tier = BRANDS[b]
                if brand == "Noor Select":  # house brand: cheaper, a bit less popular
                    share *= 0.8
                for size, price, pop in sizes:
                    code = f"NM{len(skus) + 1:05d}"
                    skus.append({
                        "sku": code,
                        "name": f"{brand} {product} {size}",
                        "brand": brand,
                        "product": product,
                        "size": size,
                        "category": cat,
                        "supplier": supplier,
                        "aisle": aisle,
                        "shelf_life_days": life,
                        "base_price": round(price * tier * rng.uniform(0.95, 1.05) / 5) * 5,
                        "unit_cost_ratio": round(rng.uniform(0.74, 0.86), 3),
                        "popularity": float(pop * share * rng.lognormal(0, 0.25)),
                        "house_brand": brand == "Noor Select",
                    })
    return skus


if __name__ == "__main__":
    s = build_skus()
    print(len(s), "SKUs;", len({x["category"] for x in s}), "categories")
