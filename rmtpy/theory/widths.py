import numpy as np
from scipy.special import betainc, betaincc, gammainc, gammaincc


def parameters(plan, *, channel, strength, law):
    if law not in ("finite_frame", "porter_thomas"):
        raise ValueError("Specify finite_frame or porter_thomas")
    frame = plan.generation.frame or plan.generation.law
    contacts = plan.contacts
    if not contacts.orthogonal:
        return {"reason": "nonorthogonal_contacts"}
    finite = law == "finite_frame"
    if finite and frame not in ("GOE", "GUE"):
        return {"reason": "unsupported_eigenvector_law"}
    real = frame == "GOE" or (frame == "SYK" and plan.generation.model.dyson_index == 1)
    if real:
        symmetric = contacts.preserves_antiunitary
        if channel != "total" and not contacts.real:
            column = contacts.column(channel)
            scale = np.max(abs(column))
            if scale:
                phase = column[np.argmax(abs(column))] / scale
                symmetric = (
                    np.max(abs((column / scale * phase.conjugate()).imag))
                    <= 128 * np.finfo(plan.generation.precision).eps
                )
        elif channel != "total":
            symmetric = True
        if not symmetric:
            return {"reason": "requires_real_opening"}
    amplitudes = np.asarray(contacts.norms, dtype=float)
    if channel != "total":
        amplitudes = amplitudes[[channel]]
    k, dimension = len(amplitudes), plan.generation.dimension
    if k > dimension or np.any(amplitudes == 0) or plan.multipliers[strength] == 0:
        return {"reason": "requires_nonzero_contacts"}
    if np.ptp(amplitudes) > 16 * np.finfo(float).eps * max(amplitudes):
        return {"reason": "unequal_contact_strengths"}
    a = 0.5 if real else 1.0
    mean = float(np.sum((amplitudes * plan.multipliers[strength]) ** 2) / dimension)
    if not 0 < mean < np.inf:
        return {"reason": "unresolved_mean"}
    return dict(
        reason="ok",
        frame=frame,
        rank=k,
        dimension=dimension,
        shape=k * a,
        complement=(dimension - k) * a if finite else None,
        population_mean=mean,
        upper=mean * dimension / k if finite else None,
        relative_variance=(dimension - k) / (k * (dimension * a + 1))
        if finite
        else 1 / (k * a),
        assumptions="uniform real or complex unit vector and equal orthogonal contacts"
        if finite
        else "Gaussian component benchmark with equal orthogonal contacts",
    )


def density(edges, divisor, model):
    shape = model["shape"]
    complement = model["complement"]
    raw = edges * np.asarray(divisor)[..., None]
    if complement is None:
        x = shape * raw / model["population_mean"]
        lower, upper = gammainc(shape, x), gammaincc(shape, x)
    elif complement == 0:
        mass = np.diff((raw > model["population_mean"]).astype(float))
        return mass / np.diff(edges)
    else:
        x = np.minimum(raw / model["upper"], 1)
        lower, upper = betainc(shape, complement, x), betaincc(shape, complement, x)
    mass = np.where(lower[..., :-1] < 0.5, np.diff(lower), -np.diff(upper))
    return mass / np.diff(edges)
