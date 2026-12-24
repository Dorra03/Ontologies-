"""Give a local LLM control of wording for an already computed explanation."""

import json
from pathlib import Path

from .local_models import TextModel


SOLVER_NAMES = {"ga": "GA", "pso": "PSO", "sa": "simulated annealing"}
FEATURE_NAMES = {
    "log2_dimension": "number of variables",
    "linear_rank_fit": "linear fit to the sampled objective ranks",
    "quadratic_rank_gain": "additional rank variation explained by quadratic terms",
    "nearby_rank_change": "rank change between nearby points",
    "lower_tail_share": "share of the objective range in the lower tail",
    "log2_evaluations": "evaluation budget",
    "log2_jobs": "number of jobs",
    "log2_machines": "number of machines",
    "machine_load_cv": "variation in machine workload",
    "duration_cv": "variation in processing duration",
}
INSTRUCTION = (
    "Formulate a short explanation for a reader of an optimization study. The model prediction "
    "and feature effects are already computed. Choose one wording option for each JSON field. "
    "Favor plain, natural English. The listed solver score is the "
    "learned model's probability for the named class. Return only the JSON object."
)


def _wording(prediction):
    selected = SOLVER_NAMES[prediction["selection"]]
    positive_class = SOLVER_NAMES[prediction["positive_class"]]
    score = f"{prediction['positive_class_probability']:.1%}"
    term = prediction["feature_contributions"][0]
    name = FEATURE_NAMES.get(term["feature"], term["feature"].replace("_", " "))
    effect = term["log_odds_contribution"]
    toward = positive_class if effect > 0 else SOLVER_NAMES["ga"]
    change = prediction["strongest_feature_at_training_mean"]
    replacement_choice = SOLVER_NAMES[change["selection"]]
    new_score = f"{change['positive_class_probability']:.1%}"
    if effect == 0:
        drivers = [
            "The fitted intercept determines the score because all feature contributions are zero.",
            "The model's starting score accounts for the prediction here.",
        ]
    else:
        drivers = [
            f"The largest feature contribution came from the {name} and pushed the score toward {toward}.",
            f"The {name} contributed most to the prediction, favoring {toward}.",
            f"Among the measured inputs, the {name} had the largest effect on the score and favored {toward}.",
        ]
    return {
        "decision": [
            f"The learned model selects {selected} and gives {positive_class} a score of {score}.",
            f"The recommendation is {selected}, with a model probability of {score} for {positive_class}.",
            f"The fitted selector favors {selected}. Its probability for {positive_class} is {score}.",
        ],
        "driver": drivers,
        "replay": [
            f"Holding the other inputs fixed, using the training reference value for the {name} gives "
            f"{positive_class} a score of {new_score} and selects {replacement_choice}.",
            f"With the training reference value for the {name}, the model selects {replacement_choice} "
            f"and gives {positive_class} a score of {new_score}, with other inputs held fixed.",
        ],
    }


def _unique_object(pairs):
    values = dict(pairs)
    if len(pairs) != len(values):
        raise ValueError("Duplicate formulation field")
    return values


def formulate_prediction(prediction, model):
    """Return validated prose using a local model and the immutable prediction trace."""
    choices = _wording(prediction)
    metadata = model.metadata
    schema = {
        "type": "object",
        "properties": {name: {"type": "string", "enum": sentences} for name, sentences in choices.items()},
        "required": list(choices),
        "additionalProperties": False,
    }
    raw = model.generate(INSTRUCTION, {"wording_options": choices}, schema=schema)
    try:
        answer = json.loads(raw, object_pairs_hook=_unique_object)
        if not isinstance(answer, dict) or answer.keys() != choices.keys() or any(
            answer[name] not in sentences for name, sentences in choices.items()
        ):
            raise ValueError("The generated wording did not match the verified statements")
    except (ValueError, TypeError) as error:
        return {
            "text": " ".join(sentences[0] for sentences in choices.values()),
            "renderer": "verified_fallback", "reason": str(error), "model": metadata,
        }
    return {
        "text": " ".join(answer[name] for name in choices),
        "renderer": "local_llm_verified_wording", "model": metadata,
    }


def add_formulation_options(parser):
    parser.add_argument("--explain-with", type=Path, help="Local safetensors chat checkpoint for explanation wording")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")


def attach_formulation(prediction, checkpoint, device):
    if checkpoint is None:
        return prediction
    model = TextModel(checkpoint, device=device, max_new_tokens=240)
    return {**prediction, "formulation": formulate_prediction(prediction, model)}
