import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind


def login_table(id_name_verified, id_password):
    """Replace Verified with Password, modifying the DataFrame in place."""
    password_frame = pd.DataFrame(id_password, columns=["Id", "Password"])
    password_by_id = password_frame.set_index("Id")["Password"]

    # Map by Id so the input row order is preserved even if the array is reordered.
    id_name_verified["Password"] = id_name_verified["Id"].map(password_by_id)
    id_name_verified.drop(columns=["Verified"], inplace=True)


def main():
    directory = Path(__file__).resolve().parent
    id_name_verified = pd.read_csv(directory / "data.csv")
    id_password = np.load(directory / "passwords.npy")

    # Keep the original verification labels for the descriptive analysis.
    verified = id_name_verified["Verified"].astype(bool).copy()
    original_ids = id_name_verified["Id"].copy()
    login_table(id_name_verified, id_password)
    id_name_verified.to_csv(directory / "output.csv", index=False)

    # Reconstruct the analysis view using IDs to retain correct group membership.
    password_frame = pd.DataFrame(id_password, columns=["Id", "Password"])
    analysis = pd.DataFrame({"Id": original_ids, "Verified": verified})
    analysis = analysis.merge(password_frame, on="Id", how="left", sort=False)
    verified_passwords = analysis.loc[analysis["Verified"], "Password"].astype(float)
    unverified_passwords = analysis.loc[~analysis["Verified"], "Password"].astype(float)

    mean_verified = float(verified_passwords.mean())
    mean_unverified = float(unverified_passwords.mean())
    median_verified = float(verified_passwords.median())
    median_unverified = float(unverified_passwords.median())
    max_verified = float(verified_passwords.max())
    max_unverified = float(unverified_passwords.max())
    p_value = float(ttest_ind(verified_passwords, unverified_passwords,
                              equal_var=False).pvalue)

    results = {
        "n_logins": int(len(analysis)),
        "n_verified": int(analysis["Verified"].sum()),
        "n_unverified": int((~analysis["Verified"]).sum()),
        "mean_password_value_verified": mean_verified,
        "mean_password_value_unverified": mean_unverified,
        "median_password_value_verified": median_verified,
        "median_password_value_unverified": median_unverified,
        "max_password_value_verified": max_verified,
        "max_password_value_unverified": max_unverified,
        "welch_password_value_p": p_value,
        "significance_alpha": 0.05,
        "highest_mean_password_group": str(
            "verified" if mean_verified > mean_unverified else "unverified"
        ),
        "n_password_matches": int(analysis["Password"].notna().sum()),
    }
    with (directory / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
