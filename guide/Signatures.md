# Public signatures

[Working with results](API.md) · [README](../README.md)

Use these names through `rmtpy.api`. The registry and 25 callables comprise the public exports. The final entry, `EnsembleResult`, is a returned record. This is a lookup table of Python signatures. The leading star introduces keyword-only arguments. Leave internal preparation arguments at their defaults. Type annotations are abbreviated by the implementation in some places. For family dispatch see [temporary rows](Rows.md), [grid results](API.md#read-a-curve) and [evidence](Evidence.md).

## EXPERIMENTS

~~~text
EXPERIMENTS = ('spectra', 'states', 'delays', 'widths', 'resonances', 'transmission', 'correlations', 'enhancement')
~~~

## Sequence

~~~text
Sequence(master_seed: int, *, stream: int = 0, generation: rmtpy.draws.Generation | None = None) -> None
~~~

## plan

~~~text
plan(ensemble, experiment: str, *, sequence: rmtpy.draws.Sequence, measurements: collections.abc.Mapping, max_memory: int | None = None, _prepared_id: str | None = None) -> rmtpy.records.Plan
~~~

## capacity

~~~text
capacity(plan: rmtpy.records.Plan, *, workers: int, count: int) -> dict[str, int]
~~~

## draw

~~~text
draw(sequence: rmtpy.draws.Sequence, *, index: int, frame: bool = False, out: numpy.ndarray | None = None) -> rmtpy.draws.Draw
~~~

## sample

~~~text
sample(plan: rmtpy.records.Plan, *, indices, workers: int, store=None) -> rmtpy.records.StagedSample
~~~

## ensemble

~~~text
ensemble(plan, *, count, store, direction=None, groups=None, channel=None, contrast=None, observable=None, time=None, statistic=None, precision=None, workers=1, scratch=None, checkpoint_every=None, checkpoint_seconds=None, resume=False, retries=1, max_bytes=None, max_inodes=None, max_attempts=None, max_memory=None, reserve=0.5, adaptive=False, retention='automatic')
~~~

## plan_ensemble

~~~text
plan_ensemble(plan, *, store, scratch, count=None, precision=None, budget=None, workers=None, threads=None, objective='efficient', efficiency=0.7, reserve=0.5, measurements=(), regime='fresh', retries=1, checkpoint_every=None, checkpoint_seconds=None, adaptive=False, retention='automatic', **selection)
~~~

## execute_ensemble

~~~text
execute_ensemble(schedule, *, resume=False, max_attempts=None)
~~~

## cleanup_ensemble

~~~text
cleanup_ensemble(result, *, scratch)
~~~

## assess

~~~text
assess(result, *, precision)
~~~

## calibrate

~~~text
calibrate(prototype, *, precision: dict, trials, target, design)
~~~

## validate_intervals

~~~text
validate_intervals(trials, *, count, target, units, level=0.95, shortfall=0.01, confidence=0.95, scope='pointwise', conditional=None)
~~~

## test_performance

~~~text
test_performance(null_trials, effect_trials, *, null_count, effect_count, units, null, effect, false_positive=0.05, power=0.9, wrong_sign=0.01, confidence=0.95)
~~~

## continue_sequence

~~~text
continue_sequence(run: rmtpy.records.Run, *, sequence: rmtpy.draws.Sequence, count: int) -> rmtpy.records.StagedSample
~~~

## save

~~~text
save(data: rmtpy.records.StagedSample, *, store) -> rmtpy.records.Run
~~~

## load

~~~text
load(id: str, *, store)
~~~

## pool

~~~text
pool(runs)
~~~

## compare_transmission

~~~text
compare_transmission(*, store, resonance_id, opening, transmission_id, estimate_id, prediction_id, transmission_opening)
~~~

## estimate

~~~text
estimate(run: rmtpy.records.Run, *, statistic, uncertainty: str) -> rmtpy.records.Result
~~~

## predict

~~~text
predict(run: rmtpy.records.Run | rmtpy.ensemble_store.EnsembleResult, *, model, reference: rmtpy.records.Run | None) -> rmtpy.records.Result | rmtpy.ensemble_store.Comparison
~~~

## attach

~~~text
attach(run, result)
~~~

## plot

~~~text
plot(estimate, *, predictions, axes, quantity=None, **settings)
~~~

## histogram

~~~text
histogram(run: rmtpy.records.Run, **settings)
~~~

## coefficient_statistics

~~~text
coefficient_statistics(run: rmtpy.records.Run, **settings)
~~~

## export

~~~text
export(result, *, selection, destination, **settings)
~~~

## EnsembleResult

~~~text
EnsembleResult(id: str, store: pathlib.Path, metadata: dict, values: dict, publication_events: tuple = (), execution: dict = <factory>) -> None
~~~
