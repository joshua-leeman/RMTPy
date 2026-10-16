import attrs

from ...histograms import Histogram

WIDTH_LOG10_SUPPORT: tuple[float, float] = (-4.0, 4.0)
WIDTH_LOG_BASE: float = 10.0


@attrs.frozen(kw_only=True, eq=False, weakref_slot=False)
class WidthHistogram(Histogram):
    @classmethod
    def create_raw(cls) -> WidthHistogram:
        return cls(
            file_name="width_histogram",
            log_base=WIDTH_LOG_BASE,
            support=WIDTH_LOG10_SUPPORT,
        )

    @classmethod
    def create_unfolded(
        cls,
        *,
        file_name: str,
        unfolding: str,
        polynomial_degree: int | None = None,
    ) -> WidthHistogram:
        return cls(
            file_name=file_name,
            log_base=WIDTH_LOG_BASE,
            support=WIDTH_LOG10_SUPPORT,
            unfolding=unfolding,
            polynomial_degree=polynomial_degree,
        )
