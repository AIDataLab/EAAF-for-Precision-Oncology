"""Example plug-in for a method with signed, undirected edges."""

import numpy as np
import pandas as pd

from native_audit.protocol import Capabilities, NetworkScores, ReplayMode


class PearsonExample:
    capabilities = Capabilities(
        method="pearson_example",
        version="1.0.0",
        modes=(ReplayMode.REFIT,),
        score_type="pearson_r",
        candidate_universe="undirected_pairs_among_variable_expression_genes",
        signed=True,
    )

    def evaluate(self, expression, context, mode):
        correlations = expression.corr(method="pearson")
        left, right = np.triu_indices(len(correlations), k=1)
        genes = correlations.columns.to_numpy()
        values = correlations.to_numpy()[left, right]
        finite = np.isfinite(values)
        table = pd.DataFrame({
            "gene_a": genes[left[finite]],
            "gene_b": genes[right[finite]],
            "score": values[finite],
            "priority": np.abs(values[finite]),
        })
        return NetworkScores(table)


def make_adapter(options):
    if options:
        raise ValueError("The Pearson example accepts no adapter options.")
    return PearsonExample()
