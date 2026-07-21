# Evaluation Report

- Train / test split: 72 / 18 examples
- **Overall average accuracy:** 0.7014
- **Overall average macro-F1:** 0.6628

## Per-attribute metrics

| Attribute | Accuracy | Macro F1 |
|---|---|---|
| category | 0.6667 | 0.6764 |
| silhouette | 0.7222 | 0.5595 |
| fabric | 0.7778 | 0.7762 |
| neckline | 0.8333 | 0.7316 |
| sleeve | 1.0 | 1.0 |
| length | 0.6111 | 0.6076 |
| embellishment | 0.5 | 0.5489 |
| color | 0.5 | 0.4019 |

## Common failure cases

**category**
- `This Bodycon Tunic comes in Navy Blue Rayon, styled with round neck, sleeveless, and sequins. Maxi Length.` → predicted `Dress`, actual `Tunic`
- `Women's Yellow Georgette halter neck puff sleeve Tunic featuring mirror work, Anarkali silhouette, Ankle Length.` → predicted `Gown`, actual `Tunic`
- `Elegant Black Cotton Kurti with embroidery, v-neck, sleeveless, Bodycon fit, Maxi Length.` → predicted `Dress`, actual `Kurti`

**silhouette**
- `This Flared Dress comes in Maroon Cotton, styled with v-neck, full sleeve, and sequins. Calf Length.` → predicted `Anarkali`, actual `Flared`
- `Red Kurti in Chiffon fabric with a boat neck, puff sleeve, plain work, cut in an Anarkali silhouette, Mini Length.` → predicted `Empire`, actual `Anarkali`
- `Elegant Black Cotton Kurti with embroidery, v-neck, sleeveless, Bodycon fit, Maxi Length.` → predicted `Straight`, actual `Bodycon`

**fabric**
- `This Flared Dress comes in Maroon Cotton, styled with v-neck, full sleeve, and sequins. Calf Length.` → predicted `Rayon`, actual `Cotton`
- `This Bodycon Tunic comes in Navy Blue Rayon, styled with round neck, sleeveless, and sequins. Maxi Length.` → predicted `Georgette`, actual `Rayon`
- `This Empire Kurti comes in Green Chiffon, styled with boat neck, sleeveless, and printed. Knee Length.` → predicted `Silk`, actual `Chiffon`

**neckline**
- `This Flared Dress comes in Maroon Cotton, styled with v-neck, full sleeve, and sequins. Calf Length.` → predicted `Boat Neck`, actual `V-Neck`
- `Elegant Pink Rayon Gown with mirror work, round neck, full sleeve, A-line fit, Maxi Length.` → predicted `V-Neck`, actual `Round Neck`
- `Elegant Black Cotton Kurti with embroidery, v-neck, sleeveless, Bodycon fit, Maxi Length.` → predicted `Sweetheart Neck`, actual `V-Neck`

**length**
- `This Bodycon Gown comes in Black Velvet, styled with sweetheart neck, three-quarter sleeve, and lace detailing. Ankle Length.` → predicted `Calf Length`, actual `Ankle Length`
- `Elegant Green Silk Kurti with lace detailing, boat neck, three-quarter sleeve, Bodycon fit, Ankle Length.` → predicted `Knee Length`, actual `Ankle Length`
- `This Bodycon Tunic comes in Navy Blue Rayon, styled with round neck, sleeveless, and sequins. Maxi Length.` → predicted `Calf Length`, actual `Maxi Length`

**embellishment**
- `This Flared Dress comes in Maroon Cotton, styled with v-neck, full sleeve, and sequins. Calf Length.` → predicted `Printed`, actual `Sequins`
- `This Bodycon Gown comes in Black Velvet, styled with sweetheart neck, three-quarter sleeve, and lace detailing. Ankle Length.` → predicted `Embroidery`, actual `Lace Detailing`
- `Navy Blue Tunic in Silk fabric with a boat neck, sleeveless, embroidery work, cut in an Bodycon silhouette, Mini Length.` → predicted `Sequins`, actual `Embroidery`

**color**
- `This Flared Dress comes in Maroon Cotton, styled with v-neck, full sleeve, and sequins. Calf Length.` → predicted `Beige`, actual `Maroon`
- `Navy Blue Tunic in Silk fabric with a boat neck, sleeveless, embroidery work, cut in an Bodycon silhouette, Mini Length.` → predicted `Green`, actual `Navy Blue`
- `Red Kurti in Chiffon fabric with a boat neck, puff sleeve, plain work, cut in an Anarkali silhouette, Mini Length.` → predicted `Maroon`, actual `Red`


## Known limitations (small synthetic dataset)

- Descriptions are template-generated, so the model leans on a small set of surface phrasings rather than deep semantic understanding; free-form real-world copy (marketing language, typos, mixed attribute order) will be harder.
- Rare label values with few training examples get lower recall — the classic long-tail problem for any attribute with many possible values (e.g. `fabric`).
- Attributes not explicitly stated in a description (e.g. no color mentioned) cannot be inferred and will default to whatever the classifier's prior favors.
- Synonym drift (e.g. 'tea length' vs 'calf length', 'crew neck' vs 'round neck') will be misclassified unless normalized in preprocessing or added to training data.
