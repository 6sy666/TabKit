"""Observe native prediction work between TabArena's untimed lifecycle hooks."""

from ..diagnostics import prediction_counters
from ._tabarena_api import AGModelWrapper, AGSingleBagWrapper


class _MeasureTestPrediction:
    def pre_predict(self):
        super().pre_predict()
        self._before_test = prediction_counters()

    def post_predict(self):
        after = prediction_counters()
        self._test_work = {}
        if self._before_test is not None and after is not None:
            self._test_work = {
                f"test_{key}": value - self._before_test[key] for key, value in after.items()
            }
        super().post_predict()

    def fit_custom(self, *args, **kwargs):
        result = super().fit_custom(*args, **kwargs)
        result["test_prediction_work"] = self._test_work
        return result


class MeasuredBagWrapper(_MeasureTestPrediction, AGSingleBagWrapper):
    pass


class MeasuredOuterWrapper(_MeasureTestPrediction, AGModelWrapper):
    pass


def measured_method(method_cls):
    """Preserve the runner selected by TabArena, including custom runners."""
    return {AGSingleBagWrapper: MeasuredBagWrapper, AGModelWrapper: MeasuredOuterWrapper}.get(
        method_cls, method_cls
    )
