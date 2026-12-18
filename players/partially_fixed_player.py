from players.heuristics_player import HeuristicsPlayer
from collections import deque

class PartiallyFixedPlayer(HeuristicsPlayer):
    def __init__(self, rng, cardsToPlay: deque):
        self.rng = rng
        self.cardsToPlay = cardsToPlay
        pass

    def run(self, board: list[list[int]], hand: list[int],
            prev_moves: list[int], scores: list[int]) -> int:

        if self.cardsToPlay:
            return self.cardsToPlay.pop()

        return self.apply_heuristics(board, hand) 