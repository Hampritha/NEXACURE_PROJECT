import os
import django
import pandas as pd

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "nexcura_backend.settings")
django.setup()

from prescriptions.models import Medicine


CSV_FILE = os.path.join(
    os.path.dirname(__file__),
    "medicines.csv",
    "Medicine_Details.csv"
)



def import_medicines():
    print("Reading medicine dataset...")

    df = pd.read_csv(CSV_FILE)

    print(f"Total records found: {len(df)}")

    imported = 0
    skipped = 0

    for _, row in df.iterrows():

        medicine_name = str(row["Medicine Name"]).strip()

        if not medicine_name or medicine_name.lower() == "nan":
            skipped += 1
            continue

        Medicine.objects.update_or_create(
            medicine_name=medicine_name,
            defaults={
                "composition": row["Composition"],
                "uses": row["Uses"],
                "side_effects": row["Side_effects"],
                "image_url": row["Image URL"],
            },
        )

        imported += 1

        if imported % 500 == 0:
            print(f"{imported} medicines processed...")

    print("\nImport completed!")
    print(f"Imported: {imported}")
    print(f"Skipped: {skipped}")


if __name__ == "__main__":
    import_medicines()
