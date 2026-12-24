"""Clip aggregation of chronologically ordered local anomaly scores."""
import numpy as np


def standard_aggregates(values):
    result = {'mean': values.mean(1)}
    if values.shape[1] > 1:
        k = max(1, int(np.ceil(values.shape[1] * .25)))
        result.update(max=values.max(1),
                      top25mean=np.sort(values, axis=1)[:, -k:].mean(1))
    return result


def sustained_aggregates(values):
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError('Expected multiple chronological scores per clip')
    adjacent_mean = (values[:, :-1] + values[:, 1:]) / 2
    return {'quantile75': np.quantile(values, .75, axis=1),
            'quantile90': np.quantile(values, .90, axis=1),
            'adjacentmax': adjacent_mean.max(1),
            'roughness': np.abs(np.diff(values, axis=1)).mean(1)}
