"""
Generates a synthetic labeled dataset for the Webvory product-attribute-extraction
assignment. Produces >=50 unique product descriptions with structured labels:
category, silhouette, fabric, neckline, sleeve, length, embellishment, color.
"""

import random
import itertools
import pandas as pd

random.seed(42)

CATEGORY = ["Kurti", "Dress", "Gown", "Tunic", "Top", "Saree Blouse"]
SILHOUETTE = ["A-line", "Straight", "Flared", "Anarkali", "Bodycon", "Empire"]
FABRIC = ["Cotton", "Silk", "Georgette", "Chiffon", "Rayon", "Linen", "Velvet"]
NECKLINE = ["Round Neck", "V-Neck", "Boat Neck", "Collar Neck", "Sweetheart Neck", "Halter Neck"]
SLEEVE = ["Sleeveless", "Half Sleeve", "Full Sleeve", "Three-Quarter Sleeve", "Puff Sleeve"]
LENGTH = ["Knee Length", "Ankle Length", "Calf Length", "Mini Length", "Maxi Length"]
EMBELLISHMENT = ["Embroidery", "Sequins", "Printed", "Plain", "Lace Detailing", "Mirror Work"]
COLOR = ["Red", "Blue", "Green", "Black", "White", "Yellow", "Pink", "Maroon", "Navy Blue", "Beige"]

TEMPLATES = [
    "Women's {color} {fabric} {neckline} {sleeve} {category} featuring {embellishment}, "
    "{silhouette} silhouette, {length}.",
    "{color} {category} in {fabric} fabric with a {neckline}, {sleeve}, {embellishment} work, "
    "cut in an {silhouette} silhouette, {length}.",
    "This {silhouette} {category} comes in {color} {fabric}, styled with {neckline}, "
    "{sleeve}, and {embellishment}. {length}.",
    "Elegant {color} {fabric} {category} with {embellishment}, {neckline}, {sleeve}, "
    "{silhouette} fit, {length}.",
]


def make_row(idx):
    category = random.choice(CATEGORY)
    silhouette = random.choice(SILHOUETTE)
    fabric = random.choice(FABRIC)
    neckline = random.choice(NECKLINE)
    sleeve = random.choice(SLEEVE)
    length = random.choice(LENGTH)
    embellishment = random.choice(EMBELLISHMENT)
    color = random.choice(COLOR)

    template = random.choice(TEMPLATES)
    description = template.format(
        color=color,
        fabric=fabric,
        neckline=neckline.lower(),
        sleeve=sleeve.lower(),
        category=category,
        embellishment=embellishment.lower(),
        silhouette=silhouette,
        length=length,
    )

    return {
        "id": idx,
        "description": description,
        "category": category,
        "silhouette": silhouette,
        "fabric": fabric,
        "neckline": neckline,
        "sleeve": sleeve,
        "length": length,
        "embellishment": embellishment,
        "color": color,
    }


def main(n=90, out_path="product_attributes_dataset.csv"):
    rows = []
    seen = set()
    idx = 1
    while len(rows) < n:
        row = make_row(idx)
        if row["description"] in seen:
            continue
        seen.add(row["description"])
        rows.append(row)
        idx += 1

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")
    return df


if __name__ == "__main__":
    main()
