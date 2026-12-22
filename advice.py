"""General care information. Kept separate from the prediction code."""
import json
from pathlib import Path

GUIDES = {
    "oiliness": {
        "title": "Oily-looking scalp",
        "what": "A shiny, greasy look on the scalp, often with hair that gets limp soon after washing.",
        "may": "Oil production varies with genetics, hormones, heat and humidity. It can also build up if hair is washed rarely or rinsed poorly.",
        "care": ["Wash with a mild shampoo as often as your scalp needs, and rinse well.",
                 "Use lukewarm water. Very hot water can make the scalp feel worse.",
                 "Wash brushes, combs and pillowcases regularly."],
        "avoid": ["Heavy oils, balms or serums on the scalp.", "Scrubbing hard with nails or rough brushes."],
        "ingredients": "Shampoos labelled for oily scalp or gentle daily use are usually enough. Expensive products are not necessary.",
        "doctor": "Itching, redness, sores, oily patches with persistent flakes, or sudden hair loss.",
    },
    "flakes": {
        "title": "Flakes (dandruff-like)",
        "what": "Small white or grey flakes on the scalp or shoulders. Dry skin, product build-up and dandruff can all look similar.",
        "may": "Dandruff is common and often linked to a yeast that lives on the skin. Dry skin or reactions to hair products can look alike.",
        "care": ["Try an anti-dandruff shampoo and follow the label, including how long to leave it on.",
                 "Use it regularly for 2 to 4 weeks before judging whether it works.",
                 "Rinse well and avoid scratching."],
        "avoid": ["Picking or scratching flakes.", "Heavy oils if they seem to make flaking worse."],
        "ingredients": "Ingredients commonly used in anti-dandruff shampoos include zinc pyrithione, ketoconazole, selenium sulfide, salicylic acid and coal tar. Check the label and ask a pharmacist if unsure.",
        "doctor": "Flaking that continues after 4 weeks of regular use, or comes with redness, swelling, oozing or patchy hair loss.",
    },
    "scaling": {
        "title": "Scaling (dry, scaly skin)",
        "what": "Larger dry patches of skin that peel or flake, sometimes thick or silvery.",
        "may": "Several skin conditions can cause scaling, including eczema, psoriasis and fungal infections. They need a doctor to tell them apart.",
        "care": ["Use a gentle shampoo and avoid hot water.", "Keep a note of where the patches are and when they began."],
        "avoid": ["Picking at scales.", "Strong treatments without advice from a doctor or pharmacist."],
        "ingredients": "Do not start strong medicated products on your own for thick or painful patches.",
        "doctor": "See a dermatologist early for thick, painful, spreading or very itchy patches.",
    },
    "hairfall": {
        "title": "Hair fall",
        "what": "Losing some hair every day is normal. Concern is reasonable when shedding is heavy, sudden or patchy.",
        "may": "Common contributors include stress, illness, nutrition, hormonal changes, medicines and family history. A photo cannot show which applies to you.",
        "care": ["Handle wet hair gently and limit tight hairstyles and high heat.",
                 "Eat regular, balanced meals.", "Note when it started and what changed around then."],
        "avoid": ["Starting supplements or treatments without advice.", "Crash diets."],
        "ingredients": "No shampoo or oil is proven to fix hair fall caused by medical reasons.",
        "doctor": "Sudden or patchy loss, loss with pain, redness or sores, or hair thinning that keeps getting worse. A doctor can check for causes.",
    },
}

PRODUCTS = Path(__file__).parent / "products.json"


def guide(sign):
    return GUIDES.get(sign)


def products_for(sign):
    """Products the site owner has chosen to list. Empty unless products.json is filled."""
    try:
        items = json.loads(PRODUCTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [p for p in items if sign in p.get("for", [])]
