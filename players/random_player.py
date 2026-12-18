from players.player import Player

class RandomPlayer(Player):
    def __init__(self, rng):
        self.rng = rng
        pass

    def run(self, board: list[list[int]], hand: list[int],
            prev_moves: list[int], scores: list[int]) -> int: 

        return hand[self.rng.integers(len(hand))]
