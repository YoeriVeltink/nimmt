from players.player import Player
import numpy as np
from heuristics import heuristic_safe, heuristic_closeness, heuristic_low_eat_cost

class HeuristicsPlayer(Player):
    def __init__(self):
        pass
    
    def apply_heuristics(self, board, hand):
        hand_as_array = np.asarray(hand)

        return hand[np.argmax(heuristic_closeness(board, hand_as_array)+
                              heuristic_low_eat_cost(board, hand_as_array)+
                        heuristic_safe(board, hand_as_array))]

    def run(self, board: list[list[int]], hand: list[int],
            prev_moves: list[int], scores: list[int]) -> int: 
        return self.apply_heuristics(board, hand)