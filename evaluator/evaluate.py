from evaluator.description_match import DescriptionMatcher
from evaluator.consensus import ConsensusValidator
from evaluator.scorer import ScoreCombiner


def evaluate_images(prompt, images, matcher, validator, threshold=0.9):
    combiner = ScoreCombiner()
    description_scores = []
    for image in images:
        score = matcher.score(image, prompt)
        description_scores.append(score)

    consensus_scores = validator.consensus_score(images)
    results = {}

    for i in range(len(images)):
        desc_score = description_scores[i]
        cons_score = consensus_scores[f"image{i+1}"]
        final_score = combiner.combine(desc_score, cons_score)

        status = ("PASS" if final_score >= threshold else "FAIL")

        results[f"agent_{i+1}"] = {
            "description_score": desc_score,
            "consensus_score": cons_score,
            "final_score": final_score,
            "status": status
        }
    return results