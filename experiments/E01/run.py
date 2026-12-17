from pipeline.shared import tables


def build(p):
    return tables(p, "E01", ("e01_primary_attributes.csv", "e01_primary_phrases.csv",
                            "e01.csv", "e01_species.csv", "e01_A_vs_Phi.csv"))
