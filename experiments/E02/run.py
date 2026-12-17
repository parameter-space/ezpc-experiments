from pipeline.shared import tables


def build(p):
    return tables(p, "E02", ("e02_primary_phrases.csv", "e02.csv", "e02_species.csv"))
