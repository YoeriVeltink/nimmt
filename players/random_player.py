from players.player import Player
import numpy as np
from numba import njit

class RandomPlayer(Player):
    def __init__(self, rng):
        self.rng = rng
        self.state = np.array([])
        pass

    @staticmethod
    @njit
    def kernel(state: np.ndarray, board: np.ndarray, hand: np.ndarray,
            prev_moves: np.ndarray, scores: np.ndarray, rng: np.random.Generator):
        return hand[rng.integers(low=0, high=len(hand))]


    def run(self, board: list[list[int]], hand: list[int],
            prev_moves: list[int], scores: list[int]) -> int: 

        return hand[self.rng.integers(low=0, high=len(hand))]
