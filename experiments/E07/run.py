from pipeline.shared import tables


def build(p):
    return tables(p, "E07", ("e07_primary_pairs.csv", "e07.csv", "e07_species.csv"))
