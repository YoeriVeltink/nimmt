from players.heuristics_player import HeuristicsPlayer
from collections import deque
import numpy as np
from numba import njit

class PartiallyFixedPlayer(HeuristicsPlayer):
    def __init__(self, rng, cardsToPlay: deque):
        self.rng = rng
        self.cardsToPlay = cardsToPlay
        self.state = np.array(cardsToPlay)
        pass

    @staticmethod
    @njit
    def kernel(state: np.ndarray, board: np.ndarray, hand: np.ndarray,
            prev_moves: np.ndarray, scores: np.ndarray, rng: np.random.Generator):
        if np.all(state == -1):
            return super.apply_heuristics(board, hand, rng) 

        idx = len(state)
        while idx > 0:
            idx -= 1

            if state[idx] != -1:
                card = state[idx]
                state[idx] = -1
                return card

        raise IndexError("Somehow reached end") 

    def run(self, board: list[list[int]], hand: list[int],
            prev_moves: list[int], scores: list[int]) -> int:

        if self.cardsToPlay:
            return self.cardsToPlay.pop()

        return self.apply_heuristics(board, hand) 