from players.heuristics_player import HeuristicsPlayer
from collections import deque

class PartiallyFixedPlayer(HeuristicsPlayer):
    def __init__(self, cardsToPlay: deque):
        self.cardsToPlay = cardsToPlay
        pass

    def run(self, board: list[list[int]], hand: list[int],
            prevMoves: list[int], scores: list[int]) -> int:

        if self.cardsToPlay:
            return self.cardsToPlay.pop()

        return self.applyHeuristics(board, hand) 