class ScoreCombiner:
    def __init__(self, desc_weight=0.6, consensus_weight=0.4):
        self.desc_weight = desc_weight
        self.consensus_weight = consensus_weight

    def combine(self, desc_score, consensus_score):
        return (self.desc_weight * desc_score) + (self.consensus_weight * consensus_score)