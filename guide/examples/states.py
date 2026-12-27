from workflow import demonstrate

from rmtpy import api
from rmtpy.ensembles import GUE


def request():
    model = GUE(num_majoranas=6, seed=7102)
    plan = api.plan(
        model,
        "states",
        sequence=model.sequence,
        measurements=dict(
            coordinate="raw",
            fields=("energies", "populations"),
            initial=1,
            times=(0.0, 0.25, 0.75, 1.0),
        ),
    )
    return plan, dict(kind="populations", law="measured", contrasts=[[2, 1], [1, 2]])


def compare(parent, root):
    from pathlib import Path
    from tempfile import mkdtemp

    from matplotlib.figure import Figure

    model = dict(law="analytical", quantity="survival")
    try:
        api.predict(parent, model=model, reference=parent)
    except ValueError as error:
        print("Rejected reference", error)
    else:
        raise RuntimeError("Expected compact reference refusal")

    saved = api.load(parent.id, store=parent.store)
    prediction = api.predict(saved, model=model, reference=None)
    key = api.attach(saved, prediction)
    linked = api.load(key, store=parent.store)
    if linked != prediction or linked.parent_id != parent.id:
        raise RuntimeError("Wrong comparison")
    print(linked.id, linked.model["source"])
    output = Path(mkdtemp(prefix="view-", dir=root))
    print(output.name)
    for name, result in (("states", saved), ("theory", linked)):
        path = output / (name + ".csv")
        api.export(result, selection="values_and_errors", destination=path)
    figure = Figure(figsize=(6, 4), layout="constrained")
    axes = figure.subplots()
    api.plot(saved, predictions=[linked], axes=axes, quantity="survival")
    axes.set_xlabel("Physical time t [1/E]")
    axes.set_ylabel("Survival probability")
    with (output / "survival.png").open("xb") as file:
        figure.savefig(file, format="png", dpi=140)


if __name__ == "__main__":
    demonstrate("states", request, "delta_survival", compare)
